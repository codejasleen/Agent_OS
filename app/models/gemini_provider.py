"""Google Gemini adapter (`google-genai` SDK).

Conversion notes:

* Gemini binds a function *response* to a function *name*, not to a call id.
  We therefore keep an id -> name map built from earlier assistant turns so
  tool results reattach correctly on multi-step runs.
* Gemini's schema dialect is a strict subset of JSON Schema. Unsupported
  keywords (`additionalProperties`, `$defs`, `const`, ...) are stripped before
  the tool declaration is sent; leaving them in produces a 400.
* Gemini's JSON mode cannot be combined with tools, so `supports_native_json_schema`
  is False and the base class falls back to schema-in-prompt plus repair.
"""

from __future__ import annotations

import re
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

# Keywords Gemini's Schema type does not accept.
_UNSUPPORTED_SCHEMA_KEYS = {
    "additionalProperties",
    "$schema",
    "$defs",
    "$ref",
    "definitions",
    "const",
    "examples",
    "default",
    "title",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "allOf",
    "oneOf",
    "not",
    "patternProperties",
}


class GeminiProvider(LLMClient):
    provider = "gemini"
    supports_native_json_schema = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "google-genai SDK not installed (pip install google-genai)",
                kind=LLMErrorKind.BAD_REQUEST,
                provider=self.provider,
            ) from exc
        self._genai = genai
        self._types = types
        # Without an explicit timeout the SDK blocks indefinitely. A stalled
        # request then hangs the whole agent loop rather than surfacing as a
        # TIMEOUT the retry policy can absorb - which is exactly how a rate
        # limit stall turned into an 8-hour benchmark run. `HttpOptions.timeout`
        # is in MILLISECONDS.
        self._client = genai.Client(
            api_key=self.api_key or None,
            http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)),
        )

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
        types = self._types
        system_text, contents = self._convert_messages(messages)

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            # AgentOS owns tool selection and execution: every call goes through
            # the policy engine, the approval gate and the trace. The SDK's
            # automatic function calling would run tools itself, outside all of
            # that, so it is switched off explicitly rather than left to a
            # default. It also silences the "AFC is enabled with max remote
            # calls: 10" log line.
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(
                disable=True, maximum_remote_calls=None
            ),
        }
        if system_text:
            config_kwargs["system_instruction"] = system_text

        if tools:
            config_kwargs["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters=sanitize_schema(t.parameters),
                        )
                        for t in tools
                    ]
                )
            ]
            mode, allowed = _convert_tool_choice(tool_choice)
            fcc: dict[str, Any] = {"mode": mode}
            if allowed:
                fcc["allowed_function_names"] = allowed
            config_kwargs["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(**fcc)
            )
        elif json_schema is not None:
            # JSON mode is mutually exclusive with tools.
            config_kwargs["response_mime_type"] = "application/json"

        try:
            response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            raise self._translate(exc) from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            for index, part in enumerate(getattr(content, "parts", None) or []):
                if getattr(part, "text", None):
                    text_parts.append(part.text)
                fn = getattr(part, "function_call", None)
                if fn is not None and getattr(fn, "name", None):
                    tool_calls.append(
                        ToolCall(
                            id=getattr(fn, "id", None) or f"{fn.name}-{index}",
                            name=fn.name,
                            arguments=dict(fn.args or {}),
                        )
                    )

        meta = getattr(response, "usage_metadata", None)
        input_tokens = getattr(meta, "prompt_token_count", 0) or 0
        output_tokens = getattr(meta, "candidates_token_count", 0) or 0
        cached = getattr(meta, "cached_content_token_count", 0) or 0
        finish = "stop"
        if candidates:
            finish = str(getattr(candidates[0], "finish_reason", "stop") or "stop")

        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            finish_reason=finish,
            model=self.model,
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
    def _convert_messages(self, messages: list[Message]) -> tuple[str, list[Any]]:
        types = self._types
        system_chunks: list[str] = []
        contents: list[Any] = []
        # Gemini reattaches tool output by function name, not by call id.
        id_to_name: dict[str, str] = {}

        for message in messages:
            if message.role is Role.SYSTEM:
                system_chunks.append(message.text())
                continue

            if message.role is Role.TOOL:
                name = id_to_name.get(message.tool_call_id or "", "tool")
                payload: dict[str, Any] = {"result": message.text()}
                if message.is_error:
                    payload = {"error": message.text()}
                part = types.Part.from_function_response(name=name, response=payload)
                if contents and contents[-1].role == "user":
                    contents[-1].parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
                continue

            parts: list[Any] = []
            for item in message.parts():
                if isinstance(item, TextPart) and item.text:
                    parts.append(types.Part.from_text(text=item.text))
                elif isinstance(item, ImagePart):
                    import base64

                    parts.append(
                        types.Part.from_bytes(
                            data=base64.b64decode(item.data), mime_type=item.media_type
                        )
                    )

            if message.role is Role.ASSISTANT:
                for call in message.tool_calls:
                    id_to_name[call.id] = call.name
                    parts.append(
                        types.Part.from_function_call(name=call.name, args=call.arguments)
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            elif parts:
                contents.append(types.Content(role="user", parts=parts))

        return "\n\n".join(c for c in system_chunks if c), contents

    def _translate(self, exc: Exception) -> LLMError:
        text = str(exc)
        lowered = text.lower()
        status = getattr(exc, "code", None) or getattr(exc, "status_code", None)

        if "429" in text or "resource_exhausted" in lowered or "quota" in lowered:
            if _is_daily_quota(text):
                return LLMError(
                    f"Daily free-tier quota exhausted for {self.model}. "
                    "Switch model or enable billing. "
                    f"(provider detail: {text[:300]})",
                    kind=LLMErrorKind.QUOTA_EXHAUSTED,
                    provider=self.provider,
                    status_code=429,
                )
            return LLMError(
                text,
                kind=LLMErrorKind.RATE_LIMIT,
                provider=self.provider,
                status_code=429,
                retry_after_s=_parse_retry_delay(text),
            )
        if "deadline" in lowered or "timeout" in lowered:
            return LLMError(text, kind=LLMErrorKind.TIMEOUT, provider=self.provider)
        if "unavailable" in lowered or "503" in text or "500" in text:
            return LLMError(text, kind=LLMErrorKind.SERVER, provider=self.provider)
        if "permission" in lowered or "api key" in lowered or "unauthenticated" in lowered:
            return LLMError(text, kind=LLMErrorKind.AUTH, provider=self.provider)
        if "invalid" in lowered or "400" in text:
            return LLMError(
                text, kind=LLMErrorKind.BAD_REQUEST, provider=self.provider, status_code=400
            )
        return LLMError(
            text, kind=LLMErrorKind.UNKNOWN, provider=self.provider,
            status_code=status if isinstance(status, int) else None,
        )


# ---------------------------------------------------------------- helpers


#: Gemini reports how long to wait, either as `retryDelay: '31s'` in the error
#: details or as "Please retry in 377.08ms" in the message. Honouring it beats
#: blind exponential backoff against a per-minute quota.
_RETRY_DELAY_RE = re.compile(
    r"retry(?:Delay)?[\"'\s:]+(?:in\s+)?([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?", re.IGNORECASE
)


def _is_daily_quota(text: str) -> bool:
    """Is this a per-day / per-project cap rather than a transient rate limit?

    The decisive signal is the `quotaId`, which spells the window out:
    `GenerateRequestsPerDayPerProjectPerModel-FreeTier`. Punctuation is
    stripped before matching so `PerDay`, `per-day` and `per day` all hit.

    Deliberately *not* keyed on the metric name alone
    (`generate_content_free_tier_requests`): that same metric appears on
    genuinely transient free-tier limits, and misclassifying one as fatal
    would stop the agent retrying something that would have succeeded. The
    window, not the tier, is what decides whether retrying is pointless.
    """
    compact = re.sub(r"[^a-z]", "", text.lower())
    return "perday" in compact or "requestsperday" in compact


def _parse_retry_delay(text: str) -> float | None:
    match = _RETRY_DELAY_RE.search(text)
    if not match:
        return None
    value = float(match.group(1))
    if (match.group(2) or "s").lower() == "ms":
        value /= 1000.0
    # Never sleep unboundedly on a provider's say-so.
    return min(max(value, 0.1), 60.0)


def _convert_tool_choice(choice: ToolChoice) -> tuple[str, list[str]]:
    if choice == "none":
        return "NONE", []
    if choice == "required":
        return "ANY", []
    if isinstance(choice, dict) and "name" in choice:
        return "ANY", [choice["name"]]
    return "AUTO", []


def sanitize_schema(schema: Any) -> Any:
    """Strip JSON Schema keywords Gemini's `Schema` type rejects.

    This has to walk the schema *structurally*, not as a plain nested dict.
    The keys inside `properties` are property **names** chosen by the tool
    author, and the keys inside `required`/`enum` are names and values - none
    of them are schema keywords. Filtering them as if they were silently
    deletes real fields: a tool with a property called `title` (create_report
    has one) loses it, while `required` still names it, and Gemini rejects the
    whole request with `property is not defined`.
    """
    return _sanitize_node(schema)


def _sanitize_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_sanitize_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS:
            continue

        if key == "properties" and isinstance(value, dict):
            # Keys are property names: never filtered, values are schemas.
            cleaned[key] = {name: _sanitize_node(sub) for name, sub in value.items()}

        elif key == "anyOf" and isinstance(value, list):
            # Gemini has no union type; keep the first non-null branch without
            # clobbering sibling keys such as `description`.
            branches = [
                b for b in value if isinstance(b, dict) and b.get("type") != "null"
            ]
            if branches:
                merged = _sanitize_node(branches[0])
                if isinstance(merged, dict):
                    for sub_key, sub_value in merged.items():
                        cleaned.setdefault(sub_key, sub_value)

        elif key in ("required", "enum") and isinstance(value, list):
            # Names and literal values, not schemas.
            cleaned[key] = list(value)

        else:
            cleaned[key] = _sanitize_node(value)

    if "properties" in cleaned:
        cleaned.setdefault("type", "object")
        # Defence in depth: never emit a `required` entry with no property, no
        # matter what upstream sanitisation did.
        present = set(cleaned["properties"])
        required = [name for name in cleaned.get("required", []) if name in present]
        if required:
            cleaned["required"] = required
        else:
            cleaned.pop("required", None)

    return cleaned
