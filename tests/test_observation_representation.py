"""The LLM-facing browser observation representation.

Measured problem this addresses: a browser observation serialized to ~18,400
characters, of which the structured `elements` array was ~77%. No runtime code
ever read that array - index resolution goes through the live DOM via
`data-agentos-idx` - and because it was serialized *before* `element_menu`, it
consumed the entire truncation budget, so the compact menu it duplicated never
reached the model at all.

These tests pin the split: the in-process Observation keeps everything, the
model sees the compact form, and the compact form survives truncation whole.
"""

from __future__ import annotations

import json

import pytest

from app.services.browser import Observation, PageElement
from app.tools.base import Tool
from app.tools.browser import _observation_result


def page(n: int, *, links: bool = False) -> Observation:
    """A realistically verbose page, like the Gmail ones we measured."""
    return Observation(
        url="https://mail.google.com/mail/u/0/#inbox?compose=new",
        title="Inbox (2,744) - jsleeno7@gmail.com - Gmail",
        elements=[
            PageElement(
                index=i,
                tag="a" if links and i % 3 == 0 else ("input" if i % 2 else "div"),
                # Index 7 is a checkbox so the checked/unchecked flag is
                # exercised; describe() only emits it for checkbox/radio inputs.
                type=("checkbox" if i == 7 else "text") if i % 2 else "",
                role="button" if i % 4 == 0 else "",
                name=f"field_name_{i}",
                text=f"Some reasonably descriptive Gmail control label number {i}",
                placeholder=f"Placeholder text {i}",
                value="typed value" if i == 3 else "",
                href=f"https://mail.google.com/mail/u/0/#inbox/thread/{i}" if links else "",
                required=(i == 5),
                checked=(i == 7),
                box={"x": i * 3, "y": i * 7, "width": 120, "height": 24},
            )
            for i in range(n)
        ],
        screenshot_b64="A" * 16_000,
        scroll_y=0,
        page_height=2400,
        viewport_height=800,
    )


# ---------------------------------------------- 1. runtime object unchanged


def test_in_process_observation_keeps_every_element_and_field():
    """The runtime object is untouched; only serialization changed."""
    observation = page(120, links=True)

    assert len(observation.elements) == 120, "elements were dropped from the object"

    element = observation.elements[3]
    for field in (
        "index", "tag", "type", "role", "name", "text",
        "placeholder", "value", "href", "required", "checked", "box",
    ):
        assert hasattr(element, field), f"PageElement lost {field}"

    # `to_dict()` still carries the full structure for any future consumer.
    full = element.to_dict()
    assert full["box"] == {"x": 9, "y": 21, "width": 120, "height": 24}
    assert full["href"].endswith("/thread/3")


# --------------------------------------- 2/4. compact representation content


def test_model_receives_the_compact_menu_not_the_structured_array():
    result = _observation_result(page(40), "did a thing")

    assert "element_menu" in result.output
    assert "elements" not in result.output, "structured array is still being sent"
    assert result.output["element_count"] == 40
    assert result.output["url"].startswith("https://mail.google.com")
    assert result.output["title"].startswith("Inbox")
    assert result.output["scroll_y"] == 0
    assert result.output["page_height"] == 2400
    assert result.output["at_bottom"] is False


def test_compact_menu_preserves_every_field_the_agent_acts_on():
    """index, tag, type, role, label, value, required and checked state."""
    menu = _observation_result(page(10), "s").output["element_menu"]
    lines = menu.splitlines()

    assert lines[0].startswith("[0]"), "index missing"
    assert any("input" in line for line in lines), "tag missing"
    assert any("type=text" in line for line in lines), "type missing"
    assert any("role=button" in line for line in lines), "role missing"
    assert any("Gmail control label number 3" in line for line in lines), "label missing"
    assert any("value='typed value'" in line for line in lines), "value missing"
    assert any("required" in line for line in lines), "required flag missing"
    assert any("checked" in line or "unchecked" in line for line in lines), "checked missing"


def test_link_targets_survive_on_anchor_lines():
    """href was the one fact unique to the structured array; keep it compactly."""
    menu = _observation_result(page(12, links=True), "s").output["element_menu"]
    anchor_lines = [line for line in menu.splitlines() if line.split()[1] == "a"]

    assert anchor_lines, "no anchors rendered"
    assert all("href=" in line for line in anchor_lines), "link targets lost"
    # Non-anchors must not carry href, or a link-heavy page undoes the saving.
    other = [line for line in menu.splitlines() if line.split()[1] != "a"]
    assert not any("href=" in line for line in other)


def test_long_hrefs_are_truncated():
    observation = page(3, links=True)
    observation.elements[0].tag = "a"
    observation.elements[0].href = "https://example.com/" + "x" * 500

    menu = _observation_result(observation, "s").output["element_menu"]
    href_part = next(p for p in menu.splitlines()[0].split() if p.startswith("href="))
    assert len(href_part) <= len("href=") + 80


# ------------------------------------------- 3. survives the truncation limit


@pytest.mark.parametrize("limit", [Tool.observation_limit, 14_000])
def test_compact_menu_survives_serialization_intact(limit):
    """The old representation was severed mid-record before the menu appeared."""
    result = _observation_result(page(60), "did a thing")
    text = result.observation_text(limit=limit)

    assert "element_menu" in text, "menu did not survive truncation"
    assert "truncated" not in text, f"payload still truncated at limit={limit}"

    # Every rendered element line is present and complete.
    for index in range(60):
        assert f"[{index}]" in text, f"element [{index}] missing from the sent text"


def test_serialized_payload_is_far_smaller_than_before():
    """Quantifies the reduction against the previous representation."""
    observation = page(100)
    result = _observation_result(observation, "did a thing")

    after = len(json.dumps(result.output, ensure_ascii=False))
    before = after + len(
        json.dumps([e.to_dict() for e in observation.elements[:60]], ensure_ascii=False)
    )

    assert after < before / 3, f"expected a large reduction, got {before} -> {after}"


# ------------------------------------------ 5. index resolution is unaffected


@pytest.mark.asyncio
async def test_actions_still_resolve_indices_through_the_live_dom(
    registry, tool_context
):
    """Clicking uses `data-agentos-idx`, never the serialized array."""
    observation = page(20)
    resolved: dict = {}

    class FakeSession:
        async def click_index(self, index, *, double=False):
            resolved["index"] = index
            resolved["double"] = double
            return observation.url

        async def observe(self, *, screenshot=True, annotate=True):
            return observation

        @property
        def current_url(self):
            return observation.url

        async def get_url(self):
            return observation.url

    class FakeManager:
        async def get(self, task_id, *, create=True):
            return FakeSession()

    tool_context.browser = FakeManager()

    result = await registry.require("browser_click").run(tool_context, {"index": 7})

    assert result.ok
    assert resolved == {"index": 7, "double": False}
    assert "elements" not in result.output


@pytest.mark.asyncio
async def test_find_element_still_uses_the_full_in_process_elements(
    registry, tool_context
):
    """find_element ranks on fields absent from the menu (placeholder/name)."""
    observation = page(30)

    class FakeSession:
        async def observe(self, *, screenshot=True, annotate=True):
            return observation

    class FakeManager:
        async def get(self, task_id, *, create=True):
            return FakeSession()

    tool_context.browser = FakeManager()

    result = await registry.require("find_element").run(
        tool_context, {"description": "control label number 12"}
    )

    assert result.ok
    assert result.output["index"] == 12
    # It returns the full element dict from the in-process object.
    assert result.output["element"]["placeholder"] == "Placeholder text 12"


# ------------------------------------------------------ 6. overflow reporting


def test_large_pages_still_report_the_overflow():
    result = _observation_result(page(150), "did a thing", element_limit=60)
    menu = result.output["element_menu"]

    assert result.output["element_count"] == 150, "true count must not be capped"
    assert "and 90 more" in menu, "overflow not reported"
    assert "[59]" in menu and "[60]" not in menu.split("and 90 more")[0]


def test_element_limit_is_respected():
    menu = _observation_result(page(50), "s", element_limit=10).output["element_menu"]
    assert "and 40 more" in menu
    assert len([line for line in menu.splitlines() if line.startswith("[")]) == 10
