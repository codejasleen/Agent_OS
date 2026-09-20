"""Shared human + agent control of one browser page.

The contract these pin down:

* human input reaches the *same* Playwright page the agent drives - no second
  browser, no second page, and nothing simulated against the screenshot;
* it is serialized against observation through the session lock, so a click
  cannot land midway through the agent stamping element indices;
* whatever the human did is visible to the agent's next `observe()`.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

from app.services.browser import HUMAN_INPUT_KINDS, BrowserError, BrowserSession


class FakeMouse:
    def __init__(self, log: list) -> None:
        self.log = log

    async def click(self, x, y, *, button="left", click_count=1):
        self.log.append(("mouse.click", x, y, button, click_count))

    async def move(self, x, y):
        self.log.append(("mouse.move", x, y))

    async def wheel(self, dx, dy):
        self.log.append(("mouse.wheel", dx, dy))


class FakeKeyboard:
    def __init__(self, log: list) -> None:
        self.log = log

    async def type(self, text, delay=0):
        self.log.append(("keyboard.type", text))

    async def press(self, key):
        self.log.append(("keyboard.press", key))


class FakePage:
    """One page, shared by the agent and the human - as in production."""

    def __init__(self) -> None:
        self.log: list = []
        self.mouse = FakeMouse(self.log)
        self.keyboard = FakeKeyboard(self.log)
        self.url = "https://example.com/app"
        self.scroll_y = 0
        self.settles = 0

    async def evaluate(self, script, *args):
        self.log.append(("evaluate", script[:40]))
        # `observe()`'s metrics script mentions scrollY too, so match the
        # richer one first or it is misread as the scroll-position probe.
        if "pageHeight" in script:
            return {"scrollY": self.scroll_y, "pageHeight": 2400, "viewportHeight": 800}
        if "scrollY" in script:
            return self.scroll_y
        return []

    async def wait_for_load_state(self, *_a, **_kw):
        self.settles += 1
        return None

    async def screenshot(self, **_kw):
        return b"\x89PNG\r\n\x1a\n"

    async def title(self):
        return "Example"


@pytest.fixture
def page() -> FakePage:
    return FakePage()


@pytest.fixture
def session(settings, page) -> BrowserSession:
    session = BrowserSession(str(uuid.uuid4()), settings)
    session._page = page
    return session


def actions(page: FakePage) -> list:
    """Input calls only - `evaluate` noise from settling is not interesting."""
    return [entry for entry in page.log if not entry[0].startswith("evaluate")]


# ------------------------------------------------------------------ clicks


@pytest.mark.asyncio
async def test_click_reaches_the_page_at_page_coordinates(session, page):
    result = await session.apply_input("click", x=412, y=233)

    assert actions(page) == [("mouse.click", 412.0, 233.0, "left", 1)]
    assert result["applied"] == "click"
    assert result["url"] == "https://example.com/app"


@pytest.mark.asyncio
async def test_double_click_sends_click_count_two(session, page):
    await session.apply_input("dblclick", x=10, y=20)
    assert actions(page) == [("mouse.click", 10.0, 20.0, "left", 2)]


@pytest.mark.asyncio
async def test_right_click_preserves_the_button(session, page):
    await session.apply_input("click", x=5, y=5, button="right")
    assert actions(page)[0][3] == "right"


@pytest.mark.asyncio
async def test_pointer_move_does_not_settle(session, page):
    """Settling after every hover would make pointer tracking unusable."""
    await session.apply_input("move", x=100, y=100)
    assert ("mouse.move", 100.0, 100.0) in page.log
    assert page.settles == 0, "move waited for the page to settle"


@pytest.mark.asyncio
async def test_a_click_does_settle(session, page):
    """A click may navigate, so it waits before reporting the new URL."""
    await session.apply_input("click", x=100, y=100)
    assert page.settles == 1


# ------------------------------------------------------------- coordinates


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (-40, -10, (0.0, 0.0)),      # letterbox margin, top-left
        (99_999, 99_999, None),      # past the far corner -> viewport edge
        (640, 400, (640.0, 400.0)),  # inside: untouched
    ],
)
@pytest.mark.asyncio
async def test_coordinates_are_clamped_to_the_viewport(
    session, page, settings, x, y, expected
):
    """Playwright raises on out-of-viewport points; pin them to the edge."""
    # Derived, not hardcoded: the configured viewport is what defines the edge.
    expected = expected or (
        float(settings.browser_viewport_width - 1),
        float(settings.browser_viewport_height - 1),
    )
    await session.apply_input("click", x=x, y=y)
    entry = actions(page)[0]
    assert (entry[1], entry[2]) == expected


@pytest.mark.asyncio
async def test_clamp_uses_the_configured_viewport(settings, page):
    settings.browser_viewport_width = 1024
    settings.browser_viewport_height = 640
    session = BrowserSession("vp", settings)
    session._page = page

    await session.apply_input("click", x=5000, y=5000)

    assert (actions(page)[0][1], actions(page)[0][2]) == (1023.0, 639.0)


# ----------------------------------------------------------------- keyboard


@pytest.mark.asyncio
async def test_typing_goes_through_the_real_keyboard(session, page):
    await session.apply_input("type", text="hello world")
    assert actions(page) == [("keyboard.type", "hello world")]


@pytest.mark.asyncio
async def test_key_press_is_forwarded(session, page):
    await session.apply_input("key", key="Enter")
    assert actions(page) == [("keyboard.press", "Enter")]


@pytest.mark.asyncio
async def test_modifiers_compose_in_playwright_form(session, page):
    await session.apply_input("key", key="a", modifiers=["Control"])
    assert actions(page) == [("keyboard.press", "Control+a")]


@pytest.mark.asyncio
async def test_multiple_modifiers_compose(session, page):
    await session.apply_input("key", key="ArrowLeft", modifiers=["Control", "Shift"])
    assert actions(page) == [("keyboard.press", "Control+Shift+ArrowLeft")]


# ------------------------------------------------------------------- scroll


@pytest.mark.asyncio
async def test_wheel_scrolls_at_the_pointer(session, page):
    """The pointer moves first so the wheel hits the element under it."""
    await session.apply_input("wheel", x=300, y=400, delta_y=240)

    assert actions(page) == [
        ("mouse.move", 300.0, 400.0),
        ("mouse.wheel", 0.0, 240.0),
    ]


@pytest.mark.asyncio
async def test_wheel_reports_the_new_scroll_position(session, page):
    page.scroll_y = 880
    result = await session.apply_input("wheel", x=1, y=1, delta_y=200)
    assert result["scroll_y"] == 880


@pytest.mark.asyncio
async def test_horizontal_wheel_is_supported(session, page):
    await session.apply_input("wheel", x=1, y=1, delta_x=-120, delta_y=0)
    assert ("mouse.wheel", -120.0, 0.0) in page.log


# -------------------------------------------------------------- safety net


@pytest.mark.asyncio
async def test_unknown_input_is_refused(session, page):
    with pytest.raises(BrowserError, match="unsupported input"):
        await session.apply_input("evaluate", text="fetch('/admin')")
    assert actions(page) == [], "a refused event still touched the page"


@pytest.mark.asyncio
async def test_every_declared_kind_is_actually_handled(session, page):
    """`HUMAN_INPUT_KINDS` is the API's allowlist; none of it may be a no-op."""
    for kind in sorted(HUMAN_INPUT_KINDS):
        page.log.clear()
        await session.apply_input(kind, x=10, y=10, text="t", key="Enter")
        assert actions(page), f"{kind} was accepted but did nothing"


@pytest.mark.asyncio
async def test_input_on_a_closed_session_raises(settings):
    session = BrowserSession("closed", settings)
    with pytest.raises(BrowserError):
        await session.apply_input("click", x=1, y=1)


# ------------------------------------------------------------ serialization


@pytest.mark.asyncio
async def test_input_is_serialized_against_observation(settings, page):
    """A human click must not land inside an observation.

    `observe()` stamps every element with `data-agentos-idx` and then captures
    the frame. A click arriving between those two steps would be acting on a
    page the agent is midway through reading.
    """
    session = BrowserSession("race", settings)
    session._page = page
    order: list[str] = []

    async def slow_evaluate(script, *args):
        if "out.push" in script:  # the element-collection pass
            order.append("observe:start")
            await asyncio.sleep(0.05)
            order.append("observe:end")
            return []
        if "pageHeight" in script:
            return {"scrollY": 0, "pageHeight": 800, "viewportHeight": 800}
        return 0

    page.evaluate = slow_evaluate

    # Record when the click actually reaches the page, not when the caller
    # asked for it - the lock defers the former, which is the point.
    original_click = page.mouse.click

    async def recording_click(*args, **kwargs):
        order.append("click:applied")
        return await original_click(*args, **kwargs)

    page.mouse.click = recording_click

    async def clicking():
        await asyncio.sleep(0.01)  # ask midway through the observation
        await session.apply_input("click", x=1, y=1)

    await asyncio.gather(session.observe(screenshot=False), clicking())

    assert order == ["observe:start", "observe:end", "click:applied"], (
        f"the click interleaved with the observation: {order}"
    )


@pytest.mark.asyncio
async def test_the_agent_sees_what_the_human_did(settings, page):
    """One page, one state: the next observation reflects the human's input."""
    session = BrowserSession("shared", settings)
    session._page = page

    await session.apply_input("type", text="typed by the user")

    page.url = "https://example.com/after-human-input"
    observation = await session.observe(screenshot=False)

    assert ("keyboard.type", "typed by the user") in page.log
    assert observation.url == "https://example.com/after-human-input"


@pytest.mark.asyncio
async def test_input_is_dispatched_onto_the_browser_loop(settings):
    """The proxy must marshal `apply_input` like every other session coroutine.

    If it did not, Playwright would be touched from the API's event loop
    instead of the one that created it.
    """
    from app.services.browser_loop import BrowserLoopThread, BrowserSessionProxy

    session = BrowserSession("dispatch", settings)
    session._page = FakePage()
    thread = BrowserLoopThread(name="input-dispatch-test")
    proxy = BrowserSessionProxy(session, thread)

    try:
        result = await proxy.apply_input("click", x=7, y=9)
    finally:
        thread.shutdown()

    assert result["applied"] == "click"
    assert ("mouse.click", 7.0, 9.0, "left", 1) in session._page.log


# ------------------------------------------------------------------- the API


class StubSession:
    is_open = True

    def __init__(self) -> None:
        self.calls: list = []

    async def apply_input(self, kind, **kwargs):
        self.calls.append((kind, kwargs))
        return {"applied": kind, "url": "https://example.com", "scroll_y": 12}


class StubBrowser:
    def __init__(self, session) -> None:
        self.session = session

    async def get(self, task_id, *, create=True):
        return self.session


class StubContainer:
    def __init__(self, settings, browser) -> None:
        self.settings = settings
        self.browser = browser
        self.runner = type("R", (), {"keeps_browser_open": True})()
        # The endpoint traces human input; without a real factory the recorder
        # degrades quietly, which is the behaviour we want it to have.
        self.session_factory = None


@pytest.mark.asyncio
async def test_endpoint_forwards_the_event(settings):
    from app.api.schemas import BrowserInputEvent
    from app.api.tasks import browser_input

    stub = StubSession()
    event = BrowserInputEvent(type="click", x=100, y=200, button="left")

    result = await browser_input(
        uuid.uuid4(), event, StubContainer(settings, StubBrowser(stub))
    )

    kind, kwargs = stub.calls[0]
    assert kind == "click"
    assert (kwargs["x"], kwargs["y"]) == (100, 200)
    assert result.scroll_y == 12


@pytest.mark.asyncio
async def test_endpoint_404s_without_a_session(settings):
    from fastapi import HTTPException

    from app.api.schemas import BrowserInputEvent
    from app.api.tasks import browser_input

    container = StubContainer(settings, StubBrowser(None))
    with pytest.raises(HTTPException) as excinfo:
        await browser_input(uuid.uuid4(), BrowserInputEvent(type="click"), container)
    assert excinfo.value.status_code == 404


def test_event_schema_rejects_unknown_kinds():
    from pydantic import ValidationError

    from app.api.schemas import BrowserInputEvent

    with pytest.raises(ValidationError):
        BrowserInputEvent(type="evaluate")


def test_event_schema_strips_control_characters():
    from app.api.schemas import BrowserInputEvent

    event = BrowserInputEvent(type="type", text="a\x00b\nc\td")
    assert event.text == "abc\td", "control characters reached the page"
