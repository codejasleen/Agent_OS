"""OpenAI adapter (Chat Completions).

Conversion notes:

* Tool call arguments travel as a JSON *string* and must be parsed; a model can
  emit malformed JSON here, so parse failures become an empty-argument call
  that the tool layer will reject with a clear validation error rather than
  crashing the agent loop.
* Images are data URLs.
* `json_schema` response format is sent with `strict: false` - our own repair
  loop is more forgiving than OpenAI's strict-mode schema restrictions, which
  reject optional fields and nested unions we legitimately use.
"""

from __future__ import annotations

import json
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

_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")


class OpenAIProvider(LLMClient):
    provider = "openai"
    supports_native_json_schema = True

    def __init__(self, *, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        try:
            import openai
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "openai SDK not installed (pip install openai)",
                kind=LLMErrorKind.BAD_REQUEST,
                provider=self.provider,
            ) from exc
        self._openai = openai
        self._client = openai.AsyncOpenAI(
            api_key=self.api_key or None,
            base_url=base_url,
            timeout=self.timeout_s,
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
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": _convert_messages(messages),
        }

        is_reasoning = self.model.startswith(_REASONING_PREFIXES)
        if is_reasoning:
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
            kwargs["temperature"] = temperature

        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
            kwargs["tool_choice"] = _convert_tool_choice(tool_choice)

        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_response",
                    "schema": json_schema,
                    "strict": False,
                },
            }

        try:
            response = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise self._translate(exc) from exc

        choice = response.choices[0]
        msg = choice.message

        tool_calls: list[ToolCall] = []
        for call in msg.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=_parse_arguments(call.function.arguments),
                )
            )

        usage = response.usage
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        cached = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached = getattr(details, "cached_tokens", 0) or 0

        return LLMResponse(
            text=(msg.content or "").strip(),
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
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
        o = self._openai
        if isinstance(exc, o.RateLimitError):
            return LLMError(
                str(exc), kind=LLMErrorKind.RATE_LIMIT, provider=self.provider, status_code=429
            )
        if isinstance(exc, o.APITimeoutError):
            return LLMError(str(exc), kind=LLMErrorKind.TIMEOUT, provider=self.provider)
        if isinstance(exc, o.APIConnectionError):
            return LLMError(str(exc), kind=LLMErrorKind.CONNECTION, provider=self.provider)
        if isinstance(exc, o.AuthenticationError | o.PermissionDeniedError):
            return LLMError(str(exc), kind=LLMErrorKind.AUTH, provider=self.provider)
        if isinstance(exc, o.APIStatusError):
            kind = LLMErrorKind.SERVER if exc.status_code >= 500 else LLMErrorKind.BAD_REQUEST
            return LLMError(
                str(exc), kind=kind, provider=self.provider, status_code=exc.status_code
            )
        lowered = str(exc).lower()
        if "api_key" in lowered or "api key" in lowered:
            return LLMError(
                "no OpenAI credentials found - set OPENAI_API_KEY in your .env "
                f"(underlying error: {exc})",
                kind=LLMErrorKind.AUTH,
                provider=self.provider,
            )
        return LLMError(str(exc), kind=LLMErrorKind.UNKNOWN, provider=self.provider)


# ---------------------------------------------------------------- helpers


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _convert_tool_choice(choice: ToolChoice) -> Any:
    if isinstance(choice, dict) and "name" in choice:
        return {"type": "function", "function": {"name": choice["name"]}}
    return choice  # "auto" | "none" | "required" map 1:1


def _content(message: Message) -> Any:
    parts = message.parts()
    if len(parts) == 1 and isinstance(parts[0], TextPart):
        return parts[0].text
    out: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, TextPart):
            out.append({"type": "text", "text": part.text})
        elif isinstance(part, ImagePart):
            out.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{part.media_type};base64,{part.data}"},
                }
            )
    return out or ""


def _convert_messages(messages: list[Message]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        if message.role is Role.SYSTEM:
            converted.append({"role": "system", "content": message.text()})
        elif message.role is Role.USER:
            converted.append({"role": "user", "content": _content(message)})
        elif message.role is Role.TOOL:
            # Tool results must be plain text on this API.
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id or "",
                    "content": message.text(),
                }
            )
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": message.text() or None}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in message.tool_calls
                ]
            converted.append(entry)
    return converted
