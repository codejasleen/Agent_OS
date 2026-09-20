"""Anthropic adapter (Claude Messages API).

Uses the official `anthropic` SDK. Conversion notes that matter:

* Anthropic has no `system` role inside `messages` for our purposes - system
  text is hoisted into the top-level `system` parameter.
* Tool results are `tool_result` blocks inside a *user* message, and adjacent
  results must be merged into one message. Splitting them across messages
  trains the model to stop issuing parallel calls.
* `stop_reason == "refusal"` is an HTTP 200 with no content, so it is checked
  explicitly rather than discovered by an IndexError downstream.
"""

from __future__ import annotations

from typing import Any

from app.models.base import (
    ImagePart,
    LLMClient,
    LLMError,
    LLMErrorKind,
    LLMResponse,
    Message,
    Role,
    TextPart,
    ToolCall,
    ToolChoice,
    ToolSpec,
    Usage,
)
from app.models.pricing import estimate_cost


class AnthropicProvider(LLMClient):
    provider = "anthropic"
    supports_native_json_schema = True

    def __init__(self, *, effort: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.effort = effort
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - install-time error
            raise LLMError(
                "anthropic SDK not installed (pip install anthropic)",
                kind=LLMErrorKind.BAD_REQUEST,
                provider=self.provider,
            ) from exc
        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(
            api_key=self.api_key or None,
            timeout=self.timeout_s,
            # Our own policy owns retries so the trace records every attempt.
            max_retries=0,
        )

    async def close(self) -> None:
        await self._client.close()

    # ------------------------------------------------------------------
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
        system_text, converted = _convert_messages(messages)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": converted,
        }
        if system_text:
            kwargs["system"] = system_text
        if tools:
            kwargs["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]
            choice = _convert_tool_choice(tool_choice)
            if choice:
                kwargs["tool_choice"] = choice

        output_config: dict[str, Any] = {}
        if self.effort:
            output_config["effort"] = self.effort
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if output_config:
            kwargs["output_config"] = output_config

        # Claude 4.6+ models reject sampling parameters alongside adaptive
        # thinking; only send temperature where the model family accepts it.
        if _accepts_temperature(self.model):
            kwargs["temperature"] = temperature

        try:
            response = await self._client.messages.create(**kwargs)
        except Exception as exc:
            raise self._translate(exc) from exc

        if getattr(response, "stop_reason", None) == "refusal":
            details = getattr(response, "stop_details", None)
            raise LLMError(
                f"model declined the request (category={getattr(details, 'category', None)})",
                kind=LLMErrorKind.REFUSAL,
                provider=self.provider,
            )

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {}))
                )

        usage_obj = response.usage
        input_tokens = getattr(usage_obj, "input_tokens", 0) or 0
        output_tokens = getattr(usage_obj, "output_tokens", 0) or 0
        cached = getattr(usage_obj, "cache_read_input_tokens", 0) or 0

        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            finish_reason=response.stop_reason or "end_turn",
            model=response.model or self.model,
            provider=self.provider,
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached,
                cost_usd=estimate_cost(self.model, input_tokens, output_tokens),
                calls=1,
            ),
        )

    # ------------------------------------------------------------------
    def _translate(self, exc: Exception) -> LLMError:
        a = self._anthropic
        if isinstance(exc, a.RateLimitError):
            retry_after = None
            try:
                retry_after = float(exc.response.headers.get("retry-after", "")) or None
            except (ValueError, AttributeError):
                pass
            return LLMError(
                str(exc), kind=LLMErrorKind.RATE_LIMIT, provider=self.provider,
                status_code=429, retry_after_s=retry_after,
            )
        if isinstance(exc, a.APITimeoutError):
            return LLMError(str(exc), kind=LLMErrorKind.TIMEOUT, provider=self.provider)
        if isinstance(exc, a.APIConnectionError):
            return LLMError(str(exc), kind=LLMErrorKind.CONNECTION, provider=self.provider)
        if isinstance(exc, a.AuthenticationError | a.PermissionDeniedError):
            return LLMError(str(exc), kind=LLMErrorKind.AUTH, provider=self.provider)
        if isinstance(exc, a.APIStatusError):
            kind = LLMErrorKind.SERVER if exc.status_code >= 500 else LLMErrorKind.BAD_REQUEST
            return LLMError(
                str(exc), kind=kind, provider=self.provider, status_code=exc.status_code
            )
        # The SDK raises a plain error when it cannot resolve any credential -
        # before a request is ever made. Classifying that as UNKNOWN buries the
        # single most common setup mistake, so name it.
        if _looks_like_missing_credentials(str(exc)):
            return LLMError(
                "no Anthropic credentials found - set ANTHROPIC_API_KEY in your .env "
                f"(underlying error: {exc})",
                kind=LLMErrorKind.AUTH,
                provider=self.provider,
            )
        return LLMError(str(exc), kind=LLMErrorKind.UNKNOWN, provider=self.provider)


# ---------------------------------------------------------------- helpers


_MISSING_CREDENTIAL_MARKERS = (
    "could not resolve authentication",
    "expected one of api_key",
    "api_key client option must be set",
    "no api key",
)


def _looks_like_missing_credentials(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _MISSING_CREDENTIAL_MARKERS)


_NO_TEMPERATURE_PREFIXES = (
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-sonnet-5",
    "claude-fable-5",
    "claude-mythos-5",
)


def _accepts_temperature(model: str) -> bool:
    return not model.startswith(_NO_TEMPERATURE_PREFIXES)


def _convert_tool_choice(choice: ToolChoice) -> dict[str, Any] | None:
    if choice == "auto":
        return {"type": "auto"}
    if choice == "required":
        return {"type": "any"}
    if choice == "none":
        return {"type": "none"}
    if isinstance(choice, dict) and "name" in choice:
        return {"type": "tool", "name": choice["name"]}
    return None


def _blocks(message: Message) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for part in message.parts():
        if isinstance(part, TextPart):
            if part.text:
                out.append({"type": "text", "text": part.text})
        elif isinstance(part, ImagePart):
            out.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": part.media_type,
                        "data": part.data,
                    },
                }
            )
    return out


def _convert_messages(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    system_chunks: list[str] = []
    converted: list[dict[str, Any]] = []

    for message in messages:
        if message.role is Role.SYSTEM:
            system_chunks.append(message.text())
            continue

        if message.role is Role.TOOL:
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id or "",
                "content": _blocks(message) or [{"type": "text", "text": ""}],
            }
            if message.is_error:
                block["is_error"] = True
            # Merge into the previous user turn when it is also tool results.
            if (
                converted
                and converted[-1]["role"] == "user"
                and all(b.get("type") == "tool_result" for b in converted[-1]["content"])
            ):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
            continue

        if message.role is Role.ASSISTANT:
            content = _blocks(message)
            for call in message.tool_calls:
                content.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                )
            if content:
                converted.append({"role": "assistant", "content": content})
            continue

        content = _blocks(message)
        if content:
            converted.append({"role": "user", "content": content})

    # The API requires the conversation to open with a user turn.
    if converted and converted[0]["role"] != "user":
        converted.insert(0, {"role": "user", "content": [{"type": "text", "text": "Begin."}]})

    return "\n\n".join(c for c in system_chunks if c), converted
