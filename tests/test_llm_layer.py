"""Model-layer tests.

The claim being verified: the agent's behaviour is independent of the provider.
That only holds if each adapter converts the neutral message/tool types
correctly, so the conversion functions are tested directly - no network, no keys.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.models.anthropic_provider import _convert_messages as to_anthropic
from app.models.anthropic_provider import _convert_tool_choice as anthropic_choice
from app.models.base import (
    ImagePart,
    LLMError,
    LLMErrorKind,
    Message,
    TextPart,
    ToolCall,
    Usage,
    _json_schema_for,
)
from app.models.gemini_provider import sanitize_schema
from app.models.json_utils import JSONExtractionError, extract_json, safe_dumps
from app.models.openai_provider import _convert_messages as to_openai
from app.models.openai_provider import _parse_arguments
from app.models.pricing import estimate_cost, rates_for

CONVERSATION = [
    Message.system("You are an agent."),
    Message.user("Find X."),
    Message.assistant(
        "I will search.",
        tool_calls=[ToolCall(id="c1", name="web_search", arguments={"query": "X"})],
    ),
    Message.tool_result("c1", "Found three results."),
    Message.user([TextPart(text="Here is the page:"), ImagePart(data="aGk=")]),
]


# ----------------------------------------------------------------- anthropic


def test_anthropic_hoists_system_and_pairs_tool_calls():
    system, messages = to_anthropic(CONVERSATION)

    assert system == "You are an agent."
    assert messages[0]["role"] == "user"

    assistant = next(m for m in messages if m["role"] == "assistant")
    tool_use = [b for b in assistant["content"] if b["type"] == "tool_use"]
    assert tool_use[0]["id"] == "c1"
    assert tool_use[0]["input"] == {"query": "X"}

    results = [
        block
        for message in messages
        for block in message["content"]
        if block.get("type") == "tool_result"
    ]
    assert results[0]["tool_use_id"] == "c1"


def test_anthropic_merges_adjacent_tool_results():
    """Splitting parallel results across messages degrades tool-calling."""
    conversation = [
        Message.user("go"),
        Message.assistant(
            "",
            tool_calls=[
                ToolCall(id="a", name="t", arguments={}),
                ToolCall(id="b", name="t", arguments={}),
            ],
        ),
        Message.tool_result("a", "first"),
        Message.tool_result("b", "second"),
    ]
    _system, messages = to_anthropic(conversation)
    tool_turns = [
        m for m in messages
        if m["role"] == "user" and all(b.get("type") == "tool_result" for b in m["content"])
    ]
    assert len(tool_turns) == 1, "adjacent tool results were not merged"
    assert len(tool_turns[0]["content"]) == 2


def test_anthropic_encodes_images_as_base64_blocks():
    _system, messages = to_anthropic(CONVERSATION)
    images = [
        block
        for message in messages
        for block in message["content"]
        if block.get("type") == "image"
    ]
    assert images[0]["source"]["type"] == "base64"
    assert images[0]["source"]["data"] == "aGk="


def test_anthropic_conversation_always_opens_with_a_user_turn():
    _system, messages = to_anthropic([Message.assistant("orphan")])
    assert messages[0]["role"] == "user"


def test_anthropic_marks_tool_errors():
    _system, messages = to_anthropic(
        [Message.user("go"), Message.tool_result("c1", "boom", is_error=True)]
    )
    block = messages[-1]["content"][-1]
    assert block["is_error"] is True


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ("auto", {"type": "auto"}),
        ("required", {"type": "any"}),
        ("none", {"type": "none"}),
        ({"name": "web_search"}, {"type": "tool", "name": "web_search"}),
    ],
)
def test_anthropic_tool_choice_mapping(choice, expected):
    assert anthropic_choice(choice) == expected


def test_missing_credentials_are_classified_as_auth_not_unknown():
    """The most common setup mistake must produce an actionable message."""
    from app.models.anthropic_provider import _looks_like_missing_credentials

    assert _looks_like_missing_credentials(
        "Could not resolve authentication method. Expected one of api_key, "
        "auth_token, or credentials to be set."
    )
    assert not _looks_like_missing_credentials("overloaded_error: server busy")


def test_anthropic_omits_temperature_on_models_that_reject_it():
    from app.models.anthropic_provider import _accepts_temperature

    assert not _accepts_temperature("claude-opus-5")
    assert not _accepts_temperature("claude-sonnet-5")
    assert _accepts_temperature("claude-haiku-4-5")


# -------------------------------------------------------------------- openai


def test_openai_serialises_tool_calls_as_json_strings():
    messages = to_openai(CONVERSATION)

    assistant = next(m for m in messages if m["role"] == "assistant")
    arguments = assistant["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"query": "X"}

    tool = next(m for m in messages if m["role"] == "tool")
    assert tool["tool_call_id"] == "c1"
    assert tool["content"] == "Found three results."


def test_openai_encodes_images_as_data_urls():
    messages = to_openai(CONVERSATION)
    parts = messages[-1]["content"]
    image = next(p for p in parts if p["type"] == "image_url")
    assert image["image_url"]["url"].startswith("data:image/png;base64,")


def test_openai_tolerates_malformed_tool_arguments():
    """A model can emit broken JSON here; it must not crash the loop."""
    assert _parse_arguments("{not json") == {}
    assert _parse_arguments(None) == {}
    assert _parse_arguments("[1,2]") == {}  # not an object
    assert _parse_arguments('{"a":1}') == {"a": 1}


# -------------------------------------------------------------------- gemini


def test_gemini_sanitiser_keeps_properties_named_like_schema_keywords():
    """Regression: a property called `title` was deleted as if it were a keyword.

    `required` then named a property that no longer existed and Gemini rejected
    every request with `property is not defined`, killing all 10 benchmark
    cases at their first decision.
    """
    schema = {
        "type": "object",
        "title": "CreateReportInput",  # schema keyword -> must be stripped
        "properties": {
            "title": {"type": "string", "title": "Title"},  # property -> must stay
            "default": {"type": "string"},
            "format": {"type": "string"},
            "items": {"type": "string"},
            "path": {"type": "string"},
        },
        "required": ["title", "path"],
    }
    cleaned = sanitize_schema(schema)

    assert "title" not in cleaned, "schema-level keyword was not stripped"
    for name in ("title", "default", "format", "items", "path"):
        assert name in cleaned["properties"], f"property {name!r} was deleted"
    # The nested schema keyword inside the property is still stripped.
    assert "title" not in cleaned["properties"]["title"]
    assert set(cleaned["required"]) == {"title", "path"}


def test_gemini_sanitiser_never_emits_required_without_the_property():
    """A `required` name with no matching property is an automatic 400."""
    cleaned = sanitize_schema(
        {
            "type": "object",
            "properties": {"kept": {"type": "string"}},
            "required": ["kept", "ghost"],
        }
    )
    assert cleaned["required"] == ["kept"]


def test_every_real_tool_survives_gemini_sanitisation(registry, policy):
    """The check that would have caught the bug before spending a suite run."""
    for spec in registry.specs(policy):
        cleaned = sanitize_schema(spec.parameters)
        properties = set((cleaned.get("properties") or {}).keys())
        original = set((spec.parameters.get("properties") or {}).keys())

        assert properties == original, (
            f"{spec.name}: sanitisation dropped "
            f"{sorted(original - properties)}"
        )
        for name in cleaned.get("required", []):
            assert name in properties, (
                f"{spec.name}: required '{name}' is not a defined property"
            )


def test_every_provider_applies_the_configured_http_timeout(monkeypatch):
    """Regression: Gemini ignored LLM_TIMEOUT_S and blocked forever.

    A stalled request then hung the whole agent loop instead of surfacing as a
    TIMEOUT the retry policy absorbs - which is how a rate-limit stall became
    an 8-hour benchmark run. All three adapters must honour the setting.
    """
    from app.config.settings import Settings
    from app.models.registry import build_llm

    settings = Settings(database_url="x", llm_timeout_s=42.0)
    captured: dict[str, Any] = {}

    # -- Gemini: timeout travels inside HttpOptions, in MILLISECONDS ------
    from google import genai

    def fake_client(*args, **kwargs):
        captured["gemini"] = kwargs.get("http_options")
        return object()

    monkeypatch.setattr(genai, "Client", fake_client)
    build_llm(provider="gemini", model="gemini-3.7-flash", settings=settings)

    http_options = captured["gemini"]
    assert http_options is not None, "Gemini client was built with no http_options"
    assert http_options.timeout == 42_000, (
        f"expected 42000ms, got {http_options.timeout}"
    )

    # -- Anthropic and OpenAI: seconds, passed directly ------------------
    import anthropic
    import openai

    def fake_anthropic(*args, **kwargs):
        captured["anthropic"] = kwargs.get("timeout")
        return object()

    def fake_openai(*args, **kwargs):
        captured["openai"] = kwargs.get("timeout")
        return object()

    monkeypatch.setattr(anthropic, "AsyncAnthropic", fake_anthropic)
    monkeypatch.setattr(openai, "AsyncOpenAI", fake_openai)

    build_llm(provider="anthropic", model="claude-opus-5", settings=settings)
    build_llm(provider="openai", model="gpt-4.1-mini", settings=settings)

    assert captured["anthropic"] == 42.0
    assert captured["openai"] == 42.0


#: The exact payload Gemini returns when the free-tier daily cap is hit.
DAILY_QUOTA_ERROR = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your "
    "current quota, please check your plan and billing details.\\n* Quota exceeded "
    "for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 20, model: gemini-3.7-flash\\nPlease retry in 59.233313054s.', "
    "'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': "
    "'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaMetric': "
    "'generativelanguage.googleapis.com/generate_content_free_tier_requests', "
    "'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
    "'quotaDimensions': {'location': 'global', 'model': 'gemini-3.7-flash'}, "
    "'quotaValue': '20'}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
    "'retryDelay': '59s'}]}}"
)

#: A per-minute limit, which *is* worth waiting out.
TRANSIENT_QUOTA_ERROR = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded for "
    "metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 20\\nPlease retry in 12s.', 'details': [{'@type': "
    "'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaId': "
    "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}]}}"
)


def test_daily_quota_is_detected_but_per_minute_is_not():
    from app.models.gemini_provider import _is_daily_quota

    assert _is_daily_quota(DAILY_QUOTA_ERROR)
    assert _is_daily_quota("quotaId: GenerateRequestsPerDayPerProject")
    assert _is_daily_quota("limit is 20 requests per day")

    # A transient per-minute limit must not be mistaken for a daily cap - that
    # would stop the agent retrying something that would have succeeded.
    assert not _is_daily_quota(TRANSIENT_QUOTA_ERROR)
    assert not _is_daily_quota("Quota exceeded, please retry in 30s")


def _translate(text: str):
    """Run the Gemini error translator without constructing a real client."""
    from app.models.gemini_provider import GeminiProvider

    provider = GeminiProvider.__new__(GeminiProvider)
    provider.model = "gemini-3.7-flash"
    return provider._translate(Exception(text))  # noqa: SLF001


def test_daily_quota_error_is_not_retryable_and_names_the_fix():
    error = _translate(DAILY_QUOTA_ERROR)

    assert error.kind is LLMErrorKind.QUOTA_EXHAUSTED
    assert error.retryable is False, "a daily cap must not be retried"
    assert "Daily free-tier quota exhausted for gemini-3.7-flash" in error.message
    assert "Switch model or enable billing" in error.message


def test_transient_rate_limit_stays_retryable_with_its_delay():
    error = _translate(TRANSIENT_QUOTA_ERROR)

    assert error.kind is LLMErrorKind.RATE_LIMIT
    assert error.retryable is True
    assert error.retry_after_s == 12.0


@pytest.mark.asyncio
async def test_daily_quota_fails_fast_instead_of_backing_off():
    """The behavioural point: no 4-minute stall on a quota that resets tomorrow."""
    from tests.conftest import ScriptedLLM

    daily = LLMError("nope", kind=LLMErrorKind.QUOTA_EXHAUSTED, provider="gemini")
    llm = ScriptedLLM([{"error": daily}, {"text": "never reached"}])
    llm.max_retries = 4

    with pytest.raises(LLMError) as excinfo:
        await llm.chat([Message.user("go")])

    assert excinfo.value.kind is LLMErrorKind.QUOTA_EXHAUSTED
    assert len(llm.calls) == 1, "the daily quota error was retried"


@pytest.mark.asyncio
async def test_transient_rate_limit_is_still_retried():
    """The other half: normal backoff behaviour is unchanged."""
    from tests.conftest import ScriptedLLM

    llm = ScriptedLLM(
        [
            {"error": LLMError("busy", kind=LLMErrorKind.RATE_LIMIT, retry_after_s=0.01)},
            {"error": LLMError("busy", kind=LLMErrorKind.RATE_LIMIT, retry_after_s=0.01)},
            {"text": "recovered"},
        ]
    )
    llm.max_retries = 4

    response = await llm.chat([Message.user("go")])
    assert response.text == "recovered"
    assert len(llm.calls) == 3


def test_gemini_disables_sdk_automatic_function_calling():
    """AgentOS owns tool execution; the SDK must not run tools behind our back.

    Automatic function calling would bypass the policy engine, the approval
    gate and the trace entirely.
    """
    from google.genai import types

    from app.models.gemini_provider import GeminiProvider

    provider = GeminiProvider.__new__(GeminiProvider)
    provider._types = types  # noqa: SLF001
    provider.model = "gemini-3.7-flash"

    _system, _contents = provider._convert_messages([Message.user("hi")])  # noqa: SLF001

    # Rebuild the config the same way `_chat` does and assert AFC is off.
    config = types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=100,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True, maximum_remote_calls=None
        ),
    )
    assert config.automatic_function_calling.disable is True
    assert config.automatic_function_calling.maximum_remote_calls is None


def test_gemini_chat_sends_afc_disabled(monkeypatch):
    """End-to-end through `_chat`: the outgoing config really carries the flag."""
    import asyncio

    from google.genai import types

    from app.models.gemini_provider import GeminiProvider

    provider = GeminiProvider.__new__(GeminiProvider)
    provider._types = types  # noqa: SLF001
    provider.model = "gemini-3.7-flash"
    provider.provider = "gemini"
    captured: dict[str, Any] = {}

    class FakeModels:
        async def generate_content(self, *, model, contents, config):
            captured["config"] = config
            return type(
                "R", (), {"candidates": [], "usage_metadata": None, "model": model}
            )()

    provider._client = type(  # noqa: SLF001
        "C", (), {"aio": type("A", (), {"models": FakeModels()})()}
    )()

    asyncio.run(
        provider._chat(  # noqa: SLF001
            [Message.user("hi")],
            tools=None,
            tool_choice="auto",
            json_schema=None,
            temperature=0.2,
            max_tokens=100,
        )
    )

    afc = captured["config"].automatic_function_calling
    assert afc is not None and afc.disable is True


def test_gemini_rate_limit_retry_delay_is_parsed():
    """Honouring the provider's own delay beats blind backoff on a quota."""
    from app.models.gemini_provider import _parse_retry_delay

    assert _parse_retry_delay("Please retry in 377.080892ms.") == pytest.approx(0.377, abs=1e-3)
    assert _parse_retry_delay("'retryDelay': '31s'") == 31.0
    assert _parse_retry_delay("no delay mentioned") is None
    # Never sleep unboundedly on a provider's say-so.
    assert _parse_retry_delay("retryDelay: '9999s'") == 60.0


def test_gemini_anyof_collapse_preserves_sibling_keys():
    cleaned = sanitize_schema(
        {
            "type": "object",
            "properties": {
                "count": {
                    "description": "how many",
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                }
            },
        }
    )
    count = cleaned["properties"]["count"]
    assert count["type"] == "integer"
    assert count["description"] == "how many", "sibling key lost to anyOf collapse"


def test_gemini_schema_sanitiser_strips_unsupported_keywords():
    schema = {
        "type": "object",
        "additionalProperties": False,
        "title": "Thing",
        "properties": {
            "name": {"type": "string", "title": "Name", "default": "x"},
            "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        },
        "required": ["name"],
    }
    cleaned = sanitize_schema(schema)

    blob = json.dumps(cleaned)
    for banned in ("additionalProperties", "title", "default", "anyOf"):
        assert banned not in blob
    # The union collapses to its non-null branch rather than being dropped.
    assert cleaned["properties"]["count"]["type"] == "integer"
    assert cleaned["required"] == ["name"]


# ------------------------------------------------------------ shared plumbing


def test_tool_schemas_are_inlined_with_no_refs():
    from app.tools.files import CreateReportTool

    schema = _json_schema_for(CreateReportTool.Input)
    blob = json.dumps(schema)
    assert "$ref" not in blob and "$defs" not in blob
    # The nested model survived inlining.
    sections = schema["properties"]["sections"]["items"]
    assert "heading" in sections["properties"]


def test_json_extraction_handles_real_model_output():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": 2}\n```\nHope that helps.') == {"a": 2}
    assert extract_json('{"a": [1, 2,],}') == {"a": [1, 2]}
    assert extract_json('prefix {"msg": "a } brace"} suffix') == {"msg": "a } brace"}
    assert extract_json("[1, 2, 3]") == [1, 2, 3]


def test_json_extraction_raises_when_there_is_nothing_to_find():
    with pytest.raises(JSONExtractionError):
        extract_json("no json at all")
    with pytest.raises(JSONExtractionError):
        extract_json("")


def test_safe_dumps_never_raises():
    class Exotic:
        def __repr__(self):
            return "<exotic>"

    assert "exotic" in safe_dumps({"x": Exotic()})
    assert safe_dumps({"a": "b" * 100}, limit=20).endswith("chars total]")


def test_usage_accumulates():
    total = Usage(input_tokens=10, output_tokens=5, cost_usd=0.01, calls=1) + Usage(
        input_tokens=20, output_tokens=7, cost_usd=0.02, calls=1
    )
    assert total.input_tokens == 30
    assert total.total_tokens == 42
    assert total.cost_usd == pytest.approx(0.03)
    assert total.calls == 2


def test_pricing_uses_longest_prefix_match():
    assert rates_for("claude-opus-5") == (5.00, 25.00)
    assert rates_for("claude-sonnet-5") == (2.00, 10.00)
    # Unknown models report zero rather than a fabricated price.
    assert rates_for("some-unknown-model") is None
    assert estimate_cost("some-unknown-model", 1000, 1000) == 0.0
    assert estimate_cost("claude-opus-5", 1_000_000, 0) == pytest.approx(5.0)


def test_llm_error_classifies_retryability():
    for kind in (LLMErrorKind.RATE_LIMIT, LLMErrorKind.TIMEOUT, LLMErrorKind.SERVER,
                 LLMErrorKind.CONNECTION):
        assert LLMError("x", kind=kind).retryable
    for kind in (LLMErrorKind.BAD_REQUEST, LLMErrorKind.AUTH, LLMErrorKind.REFUSAL,
                 LLMErrorKind.MALFORMED_RESPONSE):
        assert not LLMError("x", kind=kind).retryable


@pytest.mark.asyncio
async def test_structured_repairs_a_malformed_first_response():
    """Malformed JSON is a normal failure mode, recovered without a raise."""
    from pydantic import BaseModel

    from tests.conftest import ScriptedLLM

    class Answer(BaseModel):
        value: int

    llm = ScriptedLLM([{"text": "definitely not json"}, {"json": {"value": 7}}])
    result, usage = await llm.structured([Message.user("go")], Answer)

    assert result.value == 7
    assert usage.calls == 2, "the repair round-trip was not accounted for"


@pytest.mark.asyncio
async def test_structured_gives_up_with_a_typed_error():
    from pydantic import BaseModel

    from tests.conftest import ScriptedLLM

    class Answer(BaseModel):
        value: int

    llm = ScriptedLLM([{"text": "nope"}] * 6)
    with pytest.raises(LLMError) as excinfo:
        await llm.structured([Message.user("go")], Answer, repair_attempts=2)
    assert excinfo.value.kind is LLMErrorKind.MALFORMED_RESPONSE


@pytest.mark.asyncio
async def test_retry_policy_backs_off_then_succeeds():
    from tests.conftest import ScriptedLLM

    llm = ScriptedLLM(
        [
            {"error": LLMError("busy", kind=LLMErrorKind.RATE_LIMIT)},
            {"text": "recovered"},
        ]
    )
    llm.max_retries = 2
    response = await llm.chat([Message.user("go")])
    assert response.text == "recovered"


@pytest.mark.asyncio
async def test_non_retryable_error_is_raised_immediately():
    from tests.conftest import ScriptedLLM

    llm = ScriptedLLM(
        [
            {"error": LLMError("bad key", kind=LLMErrorKind.AUTH)},
            {"text": "never reached"},
        ]
    )
    llm.max_retries = 3
    with pytest.raises(LLMError):
        await llm.chat([Message.user("go")])
    assert len(llm.calls) == 1
