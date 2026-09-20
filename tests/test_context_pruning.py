"""Context-cost regressions: screenshot pruning and lightweight observations.

Both target the same measured problem. On a five-step browser task the input
grew 4,755 -> 8,396 -> 11,970 -> 15,559 -> 19,128 tokens, a consistent ~3,590
per step, and because history is resent the Nth observation was charged N
times. Roughly 54% of the task's input was re-reading observations the agent
had already acted on.
"""

from __future__ import annotations

import pytest

from app.agent.graph import _prune_screenshots, _trim
from app.models.base import ImagePart, Message, Role, TextPart

SHOT = "iVBORw0KGgo="  # stand-in base64 payload


def screenshot_message(label: str, data: str = SHOT) -> Message:
    return Message.user([TextPart(text=label), ImagePart(data=data)])


def image_count(messages: list[Message]) -> int:
    return sum(
        1 for m in messages for p in m.parts() if isinstance(p, ImagePart)
    )


# ------------------------------------------------------- screenshot pruning


def test_only_the_most_recent_screenshot_survives():
    messages = [
        Message.system("identity"),
        Message.user("goal"),
        screenshot_message("shot 1"),
        screenshot_message("shot 2"),
        screenshot_message("shot 3"),
    ]
    pruned = _prune_screenshots(messages)

    assert image_count(messages) == 3, "fixture changed"
    assert image_count(pruned) == 1, "more than one screenshot retained"

    # ...and it is the newest one, so current visual state is preserved.
    last = pruned[-1]
    assert any(isinstance(p, ImagePart) for p in last.parts())
    assert "shot 3" in last.text()


def test_pruned_messages_keep_their_text_and_gain_a_note():
    messages = [screenshot_message("page A"), screenshot_message("page B")]
    pruned = _prune_screenshots(messages)

    first = pruned[0].text()
    assert "page A" in first, "original text was discarded"
    assert "omitted to save context" in first
    assert "browser_observe" in first, "no recovery path offered to the agent"


def test_message_structure_is_preserved():
    """Roles and tool pairing must survive pruning untouched."""
    messages = [
        Message.system("identity"),
        Message.user("goal"),
        Message.assistant("thinking"),
        Message.tool_result("call-1", "result text"),
        screenshot_message("old"),
        Message.tool_result("call-2", "later result", is_error=True),
        screenshot_message("new"),
    ]
    pruned = _prune_screenshots(messages)

    assert len(pruned) == len(messages)
    assert [m.role for m in pruned] == [m.role for m in messages]
    assert pruned[3].tool_call_id == "call-1"
    assert pruned[5].tool_call_id == "call-2"
    assert pruned[5].is_error is True


def test_no_screenshots_is_a_no_op():
    messages = [Message.system("s"), Message.user("u"), Message.assistant("a")]
    assert _prune_screenshots(messages) == messages


def test_single_screenshot_is_untouched():
    messages = [Message.user("goal"), screenshot_message("only")]
    pruned = _prune_screenshots(messages)
    assert image_count(pruned) == 1
    assert "omitted" not in pruned[-1].text()


def test_pruning_shrinks_the_payload_substantially():
    """The point of the exercise, measured on serialized size."""
    big = "A" * 20_000
    messages = [Message.user("goal")] + [screenshot_message(f"s{i}", big) for i in range(6)]

    before = sum(len(m.model_dump_json()) for m in messages)
    after = sum(len(m.model_dump_json()) for m in _prune_screenshots(messages))

    assert after < before / 4, f"expected a large reduction, got {before} -> {after}"


def test_trim_prunes_screenshots_even_when_short():
    """Pruning must not wait for the window to overflow."""
    messages = [
        Message.system("identity"),
        Message.user("goal"),
        screenshot_message("one"),
        screenshot_message("two"),
    ]
    assert len(messages) <= 26  # below the trim window
    assert image_count(_trim(messages)) == 1


def test_trim_still_bounds_a_long_conversation():
    messages = [Message.system("identity"), Message.user("goal")]
    for i in range(40):
        messages.append(Message.assistant(f"step {i}"))
    trimmed = _trim(messages)

    assert len(trimmed) < len(messages)
    assert trimmed[0].role is Role.SYSTEM
    assert any("earlier turns omitted" in m.text() for m in trimmed)


def test_trim_combines_both_reductions():
    messages = [Message.system("identity"), Message.user("goal")]
    for i in range(30):
        messages.append(Message.assistant(f"step {i}"))
        if i % 5 == 0:
            messages.append(screenshot_message(f"shot {i}"))

    trimmed = _trim(messages)
    assert image_count(trimmed) <= 1, "screenshots survived trimming"
    assert len(trimmed) < len(messages)


def test_trim_never_starts_the_tail_with_an_orphan_tool_result():
    messages = [Message.system("s"), Message.user("u")]
    for i in range(30):
        messages.append(Message.assistant(f"a{i}"))
        messages.append(Message.tool_result(f"c{i}", f"r{i}"))

    trimmed = _trim(messages)
    body = trimmed[2:]  # after head + notice
    assert body[0].role is not Role.TOOL


# ------------------------------------------------- lightweight observations


@pytest.mark.asyncio
async def test_browser_type_returns_a_full_observation(registry, tool_context):
    """browser_type must return a fresh, complete observation.

    Guards a reverted experiment. A lightweight result (no screenshot, no
    structured element list) was trialled and measured on the same Gmail task:
    the agent re-used stale element indices on a page that reassigns them, then
    called browser_observe to recover. Result: +5 tool calls, +11 model calls,
    +3 replans, +218% tokens. Do not reintroduce without new evidence.
    """
    from app.services.browser import Observation, PageElement

    observation = Observation(
        url="https://example.com/form",
        title="Form",
        elements=[PageElement(index=i, tag="input", text=f"field {i}") for i in range(40)],
        screenshot_b64=SHOT,
        scroll_y=0,
        page_height=800,
        viewport_height=800,
    )

    captured: dict = {}

    class FakeSession:
        async def fill_index(self, index, value, clear=True):
            captured["fill"] = (index, value, clear)

        async def observe(self, *, screenshot=True, annotate=True):
            captured["screenshot_requested"] = screenshot
            return observation

    class FakeManager:
        async def get(self, task_id, *, create=True):
            return FakeSession()

    tool_context.browser = FakeManager()

    result = await registry.require("browser_type").run(
        tool_context, {"index": 3, "text": "hello"}
    )

    assert result.ok
    assert captured["fill"] == (3, "hello", True)
    assert captured["screenshot_requested"] is True, "screenshot was not requested"
    assert result.images, "no screenshot returned to the model"
    # Perception still happens after every action; only its representation is
    # compact. The structured `elements` array is deliberately not sent.
    assert "element_menu" in result.output, "element details missing"
    assert "elements" not in result.output, "bulky structured array came back"
    assert result.output["element_count"] == 40


@pytest.mark.asyncio
async def test_browser_observe_remains_full_perception(
    registry, tool_context, monkeypatch
):
    """The explicit perception tool must keep its screenshot and elements."""
    from app.services.browser import Observation, PageElement

    observation = Observation(
        url="https://example.com",
        title="Example",
        elements=[PageElement(index=0, tag="a", text="link")],
        screenshot_b64=SHOT,
        scroll_y=0,
        page_height=600,
        viewport_height=600,
    )

    class FakeSession:
        # `mark_limit` mirrors BrowserSession.observe: browser_observe passes it
        # so the screenshot marks stay aligned with the element menu.
        async def observe(self, *, screenshot=True, annotate=True, mark_limit=60):
            return observation

    class FakeManager:
        async def get(self, task_id, *, create=True):
            return FakeSession()

    tool_context.browser = FakeManager()

    result = await registry.require("browser_observe").run(tool_context, {})

    assert result.ok
    assert result.images, "browser_observe lost its screenshot"
    assert "element_menu" in result.output, "browser_observe lost its element list"
    assert "elements" not in result.output


@pytest.mark.asyncio
async def test_send_keys_keeps_full_element_details(registry, tool_context):
    """send_keys omits only the image, as it always did - not the elements."""
    from app.services.browser import Observation, PageElement

    observation = Observation(
        url="https://example.com",
        title="Page",
        elements=[PageElement(index=0, tag="input", text="field")],
        screenshot_b64=None,
        scroll_y=0,
        page_height=600,
        viewport_height=600,
    )

    class FakeSession:
        async def send_keys(self, text):
            return None

        async def observe(self, *, screenshot=True, annotate=True):
            return observation

    class FakeManager:
        async def get(self, task_id, *, create=True):
            return FakeSession()

    tool_context.browser = FakeManager()

    result = await registry.require("send_keys").run(tool_context, {"text": "hi"})

    assert result.ok
    assert result.images == [], "send_keys should not ship a screenshot"
    assert "element_menu" in result.output, "element details were dropped"


def test_light_result_helper_is_gone():
    """The reverted helper must not linger as dead code."""
    import app.tools.browser as browser_tools

    assert not hasattr(browser_tools, "_light_result")
