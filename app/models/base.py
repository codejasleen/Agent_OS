"""Provider-agnostic LLM interface.

The agent never talks to a vendor SDK. It talks to `LLMClient`, which exposes
exactly three capabilities the agent architecture depends on:

    1. chat()       - multi-turn conversation with native tool calling
    2. structured() - a response validated against a Pydantic model
    3. usage        - token/cost accounting for observability

Every provider adapter converts these neutral types to and from its own wire
format. Swapping `LLM_PROVIDER` changes nothing above this boundary, which is
what makes the "same architecture, different model" claim actually true rather
than aspirational.
"""

from __future__ import annotations

import abc
import asyncio
import json
import random
import time
from enum import Enum
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

from app.models.json_utils import extract_json

TModel = TypeVar("TModel", bound=BaseModel)


# ---------------------------------------------------------------- errors


class LLMErrorKind(str, Enum):
    RATE_LIMIT = "rate_limit"
    #: A quota that will not clear on any useful timescale (a daily or
    #: per-project cap). Distinct from RATE_LIMIT because retrying is futile:
    #: backing off four times for a limit that resets tomorrow just turns a
    #: fast failure into a four-minute stall.
    QUOTA_EXHAUSTED = "quota_exhausted"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER = "server"
    BAD_REQUEST = "bad_request"
    AUTH = "auth"
    REFUSAL = "refusal"
    MALFORMED_RESPONSE = "malformed_response"
    UNKNOWN = "unknown"


_RETRYABLE = {
    LLMErrorKind.RATE_LIMIT,
    LLMErrorKind.TIMEOUT,
    LLMErrorKind.CONNECTION,
    LLMErrorKind.SERVER,
}


class LLMError(Exception):
    """Normalized provider failure.

    Adapters translate vendor exceptions into this so the retry policy and the
    agent's failure-recovery logic are written once, not once per provider.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: LLMErrorKind = LLMErrorKind.UNKNOWN,
        provider: str = "unknown",
        status_code: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind
        self.provider = provider
        self.status_code = status_code
        self.retry_after_s = retry_after_s

    @property
    def retryable(self) -> bool:
        return self.kind in _RETRYABLE

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"[{self.provider}/{self.kind.value}] {self.message}"


# ------------------------------------------------------------- messages


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ImagePart(BaseModel):
    """Base64-encoded image. Used to feed browser screenshots to vision models."""

    type: Literal["image"] = "image"
    media_type: str = "image/png"
    data: str = Field(repr=False)


ContentPart = TextPart | ImagePart


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: Role
    content: str | list[ContentPart] = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    # Set on role=TOOL messages to bind a result back to its call.
    tool_call_id: str | None = None
    is_error: bool = False

    # -- ergonomic constructors -------------------------------------------
    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role=Role.SYSTEM, content=text)

    @classmethod
    def user(cls, content: str | list[ContentPart]) -> Message:
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(
        cls, content: str | list[ContentPart] = "", tool_calls: list[ToolCall] | None = None
    ) -> Message:
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool_result(
        cls, tool_call_id: str, content: str | list[ContentPart], is_error: bool = False
    ) -> Message:
        return cls(
            role=Role.TOOL, content=content, tool_call_id=tool_call_id, is_error=is_error
        )

    def text(self) -> str:
        """Flatten content to plain text, dropping images."""
        if isinstance(self.content, str):
            return self.content
        return "\n".join(p.text for p in self.content if isinstance(p, TextPart))

    def parts(self) -> list[ContentPart]:
        if isinstance(self.content, str):
            return [TextPart(text=self.content)] if self.content else []
        return list(self.content)


# ---------------------------------------------------------------- tools


class ToolSpec(BaseModel):
    """A tool as the *model* sees it: name, description, JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]


ToolChoice = Literal["auto", "none", "required"] | dict[str, str]


# ---------------------------------------------------------------- usage


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 8),
            calls=self.calls + other.calls,
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str = "stop"
    model: str = ""
    provider: str = ""
    usage: Usage = Field(default_factory=Usage)
    latency_ms: int = 0

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


# --------------------------------------------------------------- client


class LLMClient(abc.ABC):
    """Base class for provider adapters.

    Subclasses implement `_chat` (one raw round-trip). This class owns the
    cross-cutting concerns: retry with exponential backoff and jitter,
    structured-output validation with a repair pass, and usage accounting.
    """

    provider: str = "unknown"
    #: Whether the provider can enforce a JSON Schema on the response natively.
    supports_native_json_schema: bool = False

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8000,
        timeout_s: float = 120.0,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    # -- provider hook -----------------------------------------------------
    @abc.abstractmethod
    async def _chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None,
        tool_choice: ToolChoice,
        json_schema: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """One raw provider round-trip. Must raise `LLMError` on failure."""

    async def close(self) -> None:  # pragma: no cover - adapters may override
        return None

    # -- public API --------------------------------------------------------
    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        tool_choice: ToolChoice = "auto",
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Chat completion with retry on transient provider failures."""
        attempt = 0
        last_error: LLMError | None = None
        started = time.perf_counter()

        while attempt <= self.max_retries:
            try:
                response = await self._chat(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    json_schema=json_schema,
                    temperature=self.temperature if temperature is None else temperature,
                    max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                )
                response.latency_ms = int((time.perf_counter() - started) * 1000)
                response.provider = self.provider
                response.usage.calls = max(response.usage.calls, 1)
                return response
            except LLMError as exc:
                last_error = exc
                if not exc.retryable or attempt == self.max_retries:
                    raise
                await asyncio.sleep(self._backoff_delay(attempt, exc.retry_after_s))
                attempt += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                raise LLMError(
                    f"unexpected provider error: {exc}",
                    kind=LLMErrorKind.UNKNOWN,
                    provider=self.provider,
                ) from exc

        assert last_error is not None
        raise last_error

    async def structured(
        self,
        messages: list[Message],
        schema_model: type[TModel],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        repair_attempts: int = 2,
    ) -> tuple[TModel, Usage]:
        """Get a response validated against `schema_model`.

        The schema is always stated in the prompt *and* passed to the provider's
        native JSON-Schema mode where one exists - belt and braces, because
        providers differ in how strictly they honour the constraint. When the
        model still returns something unparseable, we feed the validation error
        back and ask for a correction: malformed LLM output is a normal failure
        mode, not an exception to propagate on the first occurrence.
        """
        schema = _json_schema_for(schema_model)
        convo = [
            *messages,
            Message.user(
                "Reply with ONLY a JSON object conforming to this JSON Schema. "
                "No prose, no markdown fences.\n"
                f"{json.dumps(schema, ensure_ascii=False)}"
            ),
        ]
        total = Usage()

        for attempt in range(repair_attempts + 1):
            response = await self.chat(
                convo,
                json_schema=schema if self.supports_native_json_schema else None,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            total = total + response.usage

            raw = response.text
            try:
                payload = extract_json(raw)
                return schema_model.model_validate(payload), total
            except Exception as exc:
                if attempt == repair_attempts:
                    raise LLMError(
                        f"model did not return valid {schema_model.__name__}: {exc}",
                        kind=LLMErrorKind.MALFORMED_RESPONSE,
                        provider=self.provider,
                    ) from exc
                convo = [
                    *convo,
                    Message.assistant(raw[:4000]),
                    Message.user(
                        "That response could not be parsed into the required schema.\n"
                        f"Error: {exc}\n\n"
                        "Reply with ONLY a JSON object matching this schema, no prose "
                        "and no markdown fences:\n"
                        f"{schema}"
                    ),
                ]

        raise AssertionError("unreachable")

    # -- internals ---------------------------------------------------------
    def _backoff_delay(self, attempt: int, retry_after_s: float | None) -> float:
        if retry_after_s is not None:
            return min(retry_after_s, 60.0)
        # Exponential backoff with full jitter, capped.
        return min(0.75 * (2**attempt) + random.uniform(0, 0.75), 30.0)


def _json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON Schema, flattened for providers that reject `$defs`/`$ref`."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})
    if defs:
        schema = _inline_refs(schema, defs)
    schema.setdefault("additionalProperties", False)
    return schema


def _inline_refs(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            target = defs.get(ref.split("/")[-1], {})
            merged = {**_inline_refs(target, defs)}
            for key, value in node.items():
                if key != "$ref":
                    merged[key] = _inline_refs(value, defs)
            return merged
        return {k: _inline_refs(v, defs) for k, v in node.items()}
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    return node
