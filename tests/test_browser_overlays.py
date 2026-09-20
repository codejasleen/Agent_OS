"""Clicks blocked by an overlay, and page height on app-shell sites.

Both come from one measured YouTube run. Its navigation drawer was open, and
an open `tp-yt-app-drawer` lays a full-viewport scrim over the page:

    <div id="scrim" class="style-scope tp-yt-app-drawer visible"></div>
    from <tp-yt-app-drawer opened="" id="guide"> subtree intercepts pointer events

Playwright refuses to click through it - correctly, since a real user's click
would hit the scrim. Because the message reads "Timeout 30000ms exceeded" the
failure was classified retryable, so the agent spent a measured 60.7s (30s, two
attempts) rediscovering a deterministic block, and burned its daily quota.

The same run reported `page_height: 0, at_bottom: true` on youtube.com, because
`document.body.scrollHeight` is 0 when the body is not the scrolling box.
"""

from __future__ import annotations

import uuid

import pytest

from app.services.browser import (
    OVERLAY_PROBE_TIMEOUT_MS,
    BrowserError,
    BrowserSession,
    is_pointer_interception,
)
from app.tools.base import RETRYABLE_CODES, ToolErrorCode
from app.tools.browser import _BrowserTool

#: Verbatim from the failing run, call log and all.
SCRIM_ERROR = (
    "Locator.click: Timeout 30000ms exceeded.\n"
    'Call log:\n  - waiting for locator("[data-agentos-idx=\\"70\\"]").first\n'
    "    - attempting click action\n"
    "      - element is visible, enabled and stable\n"
    "      - scrolling into view if needed\n"
    '      - <div id="scrim" class="style-scope tp-yt-app-drawer visible"></div> '
    'from <tp-yt-app-drawer opened="" id="guide" align="start" role="navigation">'
    "</tp-yt-app-drawer> subtree intercepts pointer events\n"
    "    - retrying click action\n"
)


class FakeKeyboard:
    def __init__(self, log):
        self.log = log

    async def press(self, key):
        self.log.append(("press", key))

    async def type(self, text, delay=0):
        self.log.append(("type", text))


class FakeLocator:
    """A click target that can be covered by an overlay.

    `covered` is a list so a test can make Escape actually work: each probe
    pops one entry, mimicking a drawer that closes when dismissed.
    """

    def __init__(self, log, covered: list[bool], count: int = 1):
        self.log = log
        self.covered = covered
        self._count = count
        self.trials = 0

    @property
    def first(self):
        return self

    async def count(self):
        return self._count

    async def scroll_into_view_if_needed(self, timeout=None):
        self.log.append(("scroll_into_view", timeout))

    def _is_covered(self) -> bool:
        return self.covered[0] if self.covered else False

    async def click(self, *, trial=False, timeout=None, **kw):
        if trial:
            self.trials += 1
            self.log.append(("probe", timeout))
            if self._is_covered():
                raise RuntimeError(SCRIM_ERROR)
            return None
        self.log.append(("click", timeout))
        if self._is_covered():
            raise RuntimeError(SCRIM_ERROR)

    async def dblclick(self, **kw):
        self.log.append(("dblclick",))
        if self._is_covered():
            raise RuntimeError(SCRIM_ERROR)


class FakePage:
    def __init__(self, locator: FakeLocator, log):
        self.log = log
        self._locator = locator
        self.keyboard = FakeKeyboard(log)
        self.url = "https://www.youtube.com/results?search_query=lofi+hip+hop"
        self.page_height = 9217
        self.body_height = 0

    def locator(self, selector):
        return self._locator

    async def evaluate(self, script, *args):
        if "pageHeight" in script:
            # Mimic the real expression: documentElement, then body.
            return {
                "scrollY": 0,
                "pageHeight": self.page_height or self.body_height or 0,
                "viewportHeight": 800,
            }
        return []

    async def wait_for_load_state(self, *a, **kw):
        return None

    async def screenshot(self, **kw):
        return b"\x89PNG\r\n\x1a\n"

    async def title(self):
        return "lofi hip hop - YouTube"


def build(settings, *, covered):
    log: list = []
    locator = FakeLocator(log, covered)
    session = BrowserSession(str(uuid.uuid4()), settings)
    session._page = FakePage(locator, log)
    return session, locator, log


def kinds(log) -> list[str]:
    return [entry[0] for entry in log]


# ----------------------------------------------------- detecting the overlay


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (SCRIM_ERROR, True),
        ("<div id='cookie-banner'> subtree intercepts pointer events", True),
        ("INTERCEPTS POINTER EVENTS", True),
        ("Timeout 30000ms exceeded.", False),
        ("element is not visible", False),
        ("", False),
    ],
)
def test_interception_is_recognised_generically(message, expected):
    """Not YouTube-specific: any overlay fails with this same wording."""
    assert is_pointer_interception(message) is expected
    assert is_pointer_interception(RuntimeError(message)) is expected


# ------------------------------------------------------- Escape, then retry


@pytest.mark.asyncio
async def test_escape_dismisses_the_overlay_and_the_click_succeeds(settings):
    """The recovery: one Escape, one retry, no error surfaced to the agent."""
    covered = [True]
    session, locator, log = build(settings, covered=covered)

    async def press(key):
        log.append(("press", key))
        if key == "Escape":
            covered[0] = False  # the drawer closes

    session._page.keyboard.press = press

    url = await session.click_index(70)

    assert kinds(log) == ["scroll_into_view", "probe", "press", "probe", "click"]
    assert ("press", "Escape") in log
    assert url.startswith("https://www.youtube.com")


@pytest.mark.asyncio
async def test_escape_is_not_pressed_when_nothing_is_in_the_way(settings):
    """Speculative Escape would close a dropdown the agent just opened."""
    session, locator, log = build(settings, covered=[False])

    await session.click_index(12)

    assert ("press", "Escape") not in log
    assert kinds(log) == ["scroll_into_view", "probe", "click"]


@pytest.mark.asyncio
async def test_the_probe_is_cheap_not_a_full_click_timeout(settings):
    """Detection must cost seconds, not the 30s the real click is allowed."""
    session, locator, log = build(settings, covered=[False])
    await session.click_index(1)

    probe_timeout = next(t for kind, t in log if kind == "probe")
    assert probe_timeout == OVERLAY_PROBE_TIMEOUT_MS
    assert probe_timeout <= 5000, "the probe is too slow to be worth doing"


@pytest.mark.asyncio
async def test_a_surviving_overlay_fails_fast_with_a_clear_error(settings):
    """Escape did not help: fail now rather than burn the click timeout."""
    session, locator, log = build(settings, covered=[True])

    with pytest.raises(BrowserError) as excinfo:
        await session.click_index(70)

    message = str(excinfo.value)
    assert "[70]" in message
    assert "intercepts pointer events" in message
    assert "Escape did not dismiss it" in message
    # Never reached the real click, so no 30s timeout was spent on it.
    assert "click" not in kinds(log), "the doomed click ran anyway"
    assert kinds(log).count("probe") == 2, "expected a probe either side of Escape"


@pytest.mark.asyncio
async def test_double_click_gets_the_same_protection(settings):
    covered = [True]
    session, locator, log = build(settings, covered=covered)

    async def press(key):
        log.append(("press", key))
        covered[0] = False

    session._page.keyboard.press = press
    await session.click_index(70, double=True)

    assert ("press", "Escape") in log
    assert "dblclick" in kinds(log)


@pytest.mark.asyncio
async def test_a_non_interception_probe_failure_is_ignored(settings):
    """The real click has the proper timeout; let it report the true error."""
    session, locator, log = build(settings, covered=[False])

    async def flaky_click(*, trial=False, timeout=None, **kw):
        log.append(("probe" if trial else "click", timeout))
        if trial:
            raise RuntimeError("element is not stable")

    locator.click = flaky_click

    await session.click_index(5)

    assert ("press", "Escape") not in log, "Escape pressed for a non-overlay failure"
    assert "click" in kinds(log), "the real click was skipped"


@pytest.mark.asyncio
async def test_a_missing_element_still_reports_not_found(settings):
    """The pre-existing guard must fire before any overlay handling."""
    session, locator, log = build(settings, covered=[True])
    locator._count = 0

    with pytest.raises(BrowserError, match="no longer on the page"):
        await session.click_index(99)
    assert log == [], "a missing element was probed anyway"


# -------------------------------------------------- classification (no retry)


def test_interception_is_not_retryable():
    """The measured regression: 60.7s spent retrying a deterministic block."""
    failure = _BrowserTool.translate(BrowserError(SCRIM_ERROR))

    assert failure.error.retryable is False, "an intercepted click is being retried"
    assert failure.error.code not in RETRYABLE_CODES


def test_interception_beats_the_timeout_branch():
    """Playwright words it as a timeout; the overlay is the real cause."""
    assert "timeout" in SCRIM_ERROR.lower(), "fixture no longer exercises this"

    failure = _BrowserTool.translate(BrowserError(SCRIM_ERROR))
    assert failure.error.code is ToolErrorCode.EXECUTION_ERROR
    assert failure.error.code is not ToolErrorCode.TIMEOUT


def test_interception_hint_tells_the_agent_not_to_retry():
    failure = _BrowserTool.translate(BrowserError(SCRIM_ERROR))
    hint = failure.error.recovery_hint or ""

    assert "Do not retry" in hint
    assert "browser_observe" in hint
    assert "navigate_to_url" in hint
    assert "Retry once" not in hint, "still offering the generic timeout advice"


def test_an_ordinary_timeout_is_still_retryable():
    """Only interception changed; a slow page is still worth another go."""
    failure = _BrowserTool.translate(BrowserError("Timeout 30000ms exceeded."))

    assert failure.error.code is ToolErrorCode.TIMEOUT
    assert failure.error.retryable is True


def test_the_session_level_message_classifies_too():
    """The fail-fast error raised after Escape must classify as interception."""
    raised = BrowserError(
        "element [70] is covered by an overlay that intercepts pointer events, "
        "and Escape did not dismiss it"
    )
    failure = _BrowserTool.translate(raised)

    assert failure.error.retryable is False
    assert "Do not retry" in (failure.error.recovery_hint or "")


# ------------------------------------------------------------- page height


@pytest.mark.asyncio
async def test_page_height_uses_document_element(settings):
    """The app-shell case: body reports 0, documentElement has the truth."""
    session, locator, log = build(settings, covered=[False])
    session._page.page_height = 9217
    session._page.body_height = 0

    observation = await session.observe(screenshot=False)

    assert observation.page_height == 9217
    assert observation.at_bottom is False, "a scrollable page looked exhausted"


@pytest.mark.asyncio
async def test_page_height_falls_back_to_body(settings):
    """Quirks-mode documents where documentElement reports nothing."""
    session, locator, log = build(settings, covered=[False])
    session._page.page_height = 0
    session._page.body_height = 3200

    observation = await session.observe(screenshot=False)
    assert observation.page_height == 3200


@pytest.mark.asyncio
async def test_a_genuinely_short_page_is_still_at_the_bottom(settings):
    session, locator, log = build(settings, covered=[False])
    session._page.page_height = 600
    session._page.body_height = 600

    observation = await session.observe(screenshot=False)
    assert observation.at_bottom is True


@pytest.mark.asyncio
async def test_scroll_to_bottom_uses_the_corrected_height(settings):
    """Scrolling to the bottom had the same `document.body` bug as observe().

    With body reporting 0, `scrollTo(0, 0)` scrolled to the *top* - the exact
    opposite of what the agent asked for.
    """
    session, locator, log = build(settings, covered=[False])
    scripts: list[str] = []

    async def record(script, *args):
        scripts.append(script)
        return 4200  # the resulting window.scrollY

    session._page.evaluate = record

    assert await session.scroll("bottom") == 4200

    scroll_script = scripts[0]
    assert "document.documentElement.scrollHeight ||" in scroll_script
    assert "document.body.scrollHeight" in scroll_script, "no quirks-mode fallback"
    assert "window.scrollTo(0, document.body.scrollHeight)" not in scroll_script


def test_the_metrics_script_prefers_document_element():
    """Pins the expression itself, since only a real browser proves behaviour."""
    import inspect

    source = inspect.getsource(BrowserSession.observe)
    assert "document.documentElement.scrollHeight ||" in source
    assert "document.body.scrollHeight" in source, "no quirks-mode fallback"
