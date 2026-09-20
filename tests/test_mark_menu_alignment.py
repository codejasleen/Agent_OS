"""The screenshot's marks and the element menu must expose the same indices.

Measured problem this addresses (Gmail run c6750071): the element menu is
capped at 60 lines, but the set-of-marks overlay was drawn over *every*
stamped element. On a 119-element compose page the model saw numbered boxes
0-118 and text for 0-59 only. It then picked indices it could see but not
identify - [79] on an 80-element page (stale by the time it clicked) and [100]
on a 119-element page (a `<span role="link">`, which cannot be typed into).
Both failed. Every index that was in the menu resolved correctly.

So the invariant is: an index is marked if and only if it is described.
"""

from __future__ import annotations

import re

import pytest

from app.services.browser import (
    DEFAULT_ELEMENT_LIMIT,
    DRAW_MARKS_JS,
    BrowserSession,
    Observation,
    PageElement,
)
from app.tools.browser import _observation_result


def menu_indices(menu: str) -> list[int]:
    return [int(m) for m in re.findall(r"^\[(\d+)\]", menu, re.M)]


def observation(n: int) -> Observation:
    return Observation(
        url="https://mail.google.com/mail/u/0/#inbox?compose=new",
        title="Inbox - Gmail",
        elements=[
            PageElement(index=i, tag="div", role="button", text=f"control {i}")
            for i in range(n)
        ],
        screenshot_b64="A" * 128,
        scroll_y=0,
        page_height=2400,
        viewport_height=800,
    )


class FakePage:
    """Records every `evaluate` call so we can see what the marks were told."""

    url = "https://mail.google.com/mail/u/0/#inbox?compose=new"

    def __init__(self, n_elements: int) -> None:
        self.n = n_elements
        self.calls: list[tuple[str, tuple]] = []

    async def evaluate(self, script: str, *args):
        self.calls.append((script, args))
        if "data-agentos-idx" in script and "out.push" in script:
            return [
                {"index": i, "tag": "div", "role": "button", "text": f"control {i}"}
                for i in range(self.n)
            ]
        if "scrollY" in script:
            return {"scrollY": 0, "pageHeight": 2400, "viewportHeight": 800}
        return None

    async def screenshot(self, **_kwargs):
        return b"\x89PNG\r\n\x1a\n"

    async def title(self):
        return "Inbox - Gmail"

    def marked_indices(self) -> list[int]:
        """The exact index set the overlay was told to draw."""
        for script, args in self.calls:
            if script is DRAW_MARKS_JS:
                return list(args[0]) if args else []
        raise AssertionError("DRAW_MARKS_JS was never evaluated")


def session_with(page: FakePage, settings) -> BrowserSession:
    session = BrowserSession("alignment", settings)
    session._page = page
    return session


# ------------------------------------------------- the invariant, end to end


@pytest.mark.asyncio
@pytest.mark.parametrize("n_elements", [1, 59, 60, 61, 119, 200])
async def test_marked_indices_equal_menu_indices(settings, n_elements):
    """Whatever the page size, the two channels agree exactly.

    Set equality, not a shared range: the menu is now a ranked selection and
    may be sparse, so "the first N" is no longer a meaningful description of
    either channel. What must hold is that they are the same elements.
    """
    page = FakePage(n_elements)
    observed = await session_with(page, settings).observe()

    marked = sorted(page.marked_indices())
    described = menu_indices(
        _observation_result(observed, "s").output["element_menu"]
    )

    assert marked == described, "screenshot marks and element menu disagree"
    assert marked == sorted(observed.menu_indices), "menu_indices is not the source of truth"
    assert len(described) == min(n_elements, DEFAULT_ELEMENT_LIMIT)


@pytest.mark.asyncio
async def test_marks_are_bounded_by_the_default_limit(settings):
    page = FakePage(119)
    await session_with(page, settings).observe()
    assert len(page.marked_indices()) == DEFAULT_ELEMENT_LIMIT


@pytest.mark.asyncio
async def test_no_index_is_marked_without_a_description(settings):
    """The exact failure mode: [100] visible as a box, absent from the text."""
    page = FakePage(119)
    observed = await session_with(page, settings).observe()

    described = set(menu_indices(_observation_result(observed, "s").output["element_menu"]))
    marked = set(page.marked_indices())

    assert marked == described, "a mark exists that the menu never describes"
    for orphan in range(119):
        if orphan not in described:
            assert orphan not in marked, f"[{orphan}] is marked but not described"


# ------------------------------------------------------- raising the limit


@pytest.mark.asyncio
async def test_browser_observe_widens_both_channels_together(registry, tool_context):
    """`max_elements` is the one knob that widens the menu; marks must follow."""
    observed = observation(150)
    seen: dict = {}

    class FakeSession:
        async def observe(self, *, screenshot=True, annotate=True, mark_limit=None):
            seen["mark_limit"] = mark_limit
            return observed

    class FakeManager:
        async def get(self, task_id, *, create=True):
            return FakeSession()

    tool_context.browser = FakeManager()

    result = await registry.require("browser_observe").run(
        tool_context, {"max_elements": 120}
    )

    assert result.ok
    assert seen["mark_limit"] == 120, "marks did not widen with max_elements"
    assert len(menu_indices(result.output["element_menu"])) == 120


@pytest.mark.asyncio
async def test_browser_observe_default_keeps_both_at_the_shared_limit(
    registry, tool_context
):
    observed = observation(150)
    seen: dict = {}

    class FakeSession:
        async def observe(self, *, screenshot=True, annotate=True, mark_limit=None):
            seen["mark_limit"] = mark_limit
            return observed

    class FakeManager:
        async def get(self, task_id, *, create=True):
            return FakeSession()

    tool_context.browser = FakeManager()

    result = await registry.require("browser_observe").run(tool_context, {})

    assert seen["mark_limit"] == DEFAULT_ELEMENT_LIMIT
    assert len(menu_indices(result.output["element_menu"])) == DEFAULT_ELEMENT_LIMIT


# ----------------------------------------------------- the overlay script


def test_draw_marks_script_takes_an_explicit_index_set():
    """Guards the script itself against losing the guard in a future edit.

    A count would be wrong now: the selection is sparse, so `idx < limit` would
    mark elements the menu never lists.
    """
    assert DRAW_MARKS_JS.strip().startswith("(indices) =>"), "marks no longer take a set"
    assert "shown.has(idx)" in DRAW_MARKS_JS, "the membership check is gone"
    assert "parseInt(idx, 10) >= limit" not in DRAW_MARKS_JS, "the count rule came back"


@pytest.mark.asyncio
async def test_unannotated_observation_draws_nothing(settings):
    """`annotate=False` (click_on_screen) must still skip marks entirely."""
    page = FakePage(119)
    await session_with(page, settings).observe(annotate=False)
    assert all(script is not DRAW_MARKS_JS for script, _ in page.calls)


# ------------------------------------------------------------ real browser


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return False
    try:
        with sync_playwright() as pw:
            return bool(pw.chromium.executable_path)
    except Exception:  # pragma: no cover
        return False


@pytest.mark.skipif(
    not _chromium_available(), reason="Chromium not installed for this Playwright"
)
def test_real_overlay_marks_only_the_described_elements():
    """Runs the real JS on a real DOM, then counts the boxes actually drawn.

    The unit tests above prove the limit is *passed*; this proves the script
    *honours* it, which is what the model ends up looking at.
    """
    from playwright.sync_api import sync_playwright

    from app.services.browser import COLLECT_ELEMENTS_JS, INTERACTIVE_SELECTOR

    buttons = "".join(f"<button>control {i}</button>" for i in range(119))

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 5000})
            page.set_content(f"<body>{buttons}</body>")

            raw = page.evaluate(COLLECT_ELEMENTS_JS, INTERACTIVE_SELECTOR)
            assert len(raw) == 119, f"fixture did not stamp 119 elements: {len(raw)}"

            page.evaluate(DRAW_MARKS_JS, list(range(DEFAULT_ELEMENT_LIMIT)))
            drawn = page.evaluate(
                "() => Array.from("
                "  document.querySelectorAll('#agentos-marks div')"
                ").map((d) => d.textContent).filter((t) => t !== '')"
            )
        finally:
            browser.close()

    marked = sorted(int(t) for t in drawn)
    described = menu_indices(
        Observation(
            url="about:blank",
            title="t",
            elements=[PageElement(**{k: v for k, v in e.items() if k != "id"}) for e in raw],
            screenshot_b64=None,
        ).element_menu()
    )

    assert marked == described == list(range(DEFAULT_ELEMENT_LIMIT))
    assert 100 not in marked, "an index with no description is still marked"
