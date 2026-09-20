"""The interactive remote browser: CDP screencast out, real input back in.

What these pin down is that the panel is not a picture of a browser but a
handle on the one the agent is using:

* frames come from `Page.startScreencast` on the *existing* page target, so
  nothing is launched to serve the view;
* input goes to that same page, and the agent observes the result;
* the stream costs the agent nothing while nobody is watching, and is torn
  down on close.
"""

from __future__ import annotations

import asyncio
import time
import uuid

import pytest

from app.services.browser import BrowserError, BrowserSession


class FakeCDP:
    """A CDP session that records commands and can emit screencast frames."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict]] = []
        self.handlers: dict[str, list] = {}
        self.detached = False

    def on(self, event, handler):
        self.handlers.setdefault(event, []).append(handler)

    async def send(self, method, params=None):
        self.sent.append((method, params or {}))
        return {}

    async def detach(self):
        self.detached = True

    def methods(self) -> list[str]:
        return [method for method, _ in self.sent]

    def emit_frame(self, data="ZnJhbWU=", session_id=7, **metadata):
        payload = {
            "data": data,
            "sessionId": session_id,
            "metadata": {"deviceWidth": 1280, "deviceHeight": 800, **metadata},
        }
        for handler in self.handlers.get("Page.screencastFrame", []):
            handler(payload)


class FakeMouse:
    def __init__(self, log):
        self.log = log

    async def click(self, x, y, *, button="left", click_count=1):
        self.log.append(("click", x, y, button, click_count))

    async def move(self, x, y):
        self.log.append(("move", x, y))

    async def wheel(self, dx, dy):
        self.log.append(("wheel", dx, dy))


class FakeKeyboard:
    def __init__(self, log):
        self.log = log

    async def type(self, text, delay=0):
        self.log.append(("type", text))

    async def press(self, key):
        self.log.append(("press", key))


class FakePage:
    def __init__(self):
        self.log = []
        self.mouse = FakeMouse(self.log)
        self.keyboard = FakeKeyboard(self.log)
        self.url = "https://www.youtube.com/"
        self.scroll_y = 0

    async def evaluate(self, script, *args):
        if "pageHeight" in script:
            return {"scrollY": self.scroll_y, "pageHeight": 4000, "viewportHeight": 800}
        if "scrollY" in script:
            return self.scroll_y
        return []

    async def wait_for_load_state(self, *a, **kw):
        return None

    async def screenshot(self, **kw):
        return b"\x89PNG\r\n\x1a\n"

    async def title(self):
        return "YouTube"


class FakeContext:
    """Counts CDP attachments so a second browser would be visible."""

    def __init__(self):
        self.cdp_sessions: list[FakeCDP] = []
        self.new_pages = 0
        self.closed = False

    async def new_cdp_session(self, page):
        cdp = FakeCDP()
        self.cdp_sessions.append(cdp)
        return cdp

    async def new_page(self):
        self.new_pages += 1
        return FakePage()

    async def close(self):
        self.closed = True


@pytest.fixture
def page():
    return FakePage()


@pytest.fixture
def session(settings, page):
    session = BrowserSession(str(uuid.uuid4()), settings)
    session._page = page
    session._context = FakeContext()
    return session


def collect(session):
    """A sink that records the frames it is handed."""
    received: list[tuple[str, dict]] = []
    return received, lambda data, metadata: received.append((data, metadata))


# ------------------------------------------------- no second browser, ever


@pytest.mark.asyncio
async def test_streaming_attaches_to_the_existing_page(session, page):
    """The stream is a CDP attachment, not a new browser or a new page."""
    _, sink = collect(session)
    await session.start_screencast(sink)

    assert session._context.new_pages == 0, "a second page was created"
    assert session._page is page, "the session's page was replaced"
    assert len(session._context.cdp_sessions) == 1
    assert "Page.startScreencast" in session._context.cdp_sessions[0].methods()


@pytest.mark.asyncio
async def test_several_viewers_share_one_screencast(session):
    """Expanding the panel must not open a second stream."""
    first, sink_a = collect(session)
    second, sink_b = collect(session)

    await session.start_screencast(sink_a)
    await session.start_screencast(sink_b)

    assert len(session._context.cdp_sessions) == 1, "a second screencast was started"
    assert session.viewer_count == 2

    session._context.cdp_sessions[0].emit_frame(data="shared")
    assert [d for d, _ in first] == ["shared"]
    assert [d for d, _ in second] == ["shared"]


@pytest.mark.asyncio
async def test_the_stream_costs_nothing_until_someone_watches(session):
    assert session.is_streaming is False
    assert session.viewer_count == 0
    assert session._context.cdp_sessions == []


# ------------------------------------------------------------------ frames


@pytest.mark.asyncio
async def test_frames_reach_the_sink_with_their_metadata(session):
    received, sink = collect(session)
    await session.start_screencast(sink)

    session._context.cdp_sessions[0].emit_frame(data="aGVsbG8=", deviceWidth=1280)

    assert received[0][0] == "aGVsbG8="
    assert received[0][1]["deviceWidth"] == 1280


@pytest.mark.asyncio
async def test_each_frame_is_acked_so_the_next_one_follows(session):
    """Chromium withholds the next frame until the current one is acked."""
    _, sink = collect(session)
    await session.start_screencast(sink)
    cdp = session._context.cdp_sessions[0]

    cdp.emit_frame(session_id=42)
    await asyncio.sleep(0)  # let the ack task run

    assert ("Page.screencastFrameAck", {"sessionId": 42}) in cdp.sent


@pytest.mark.asyncio
async def test_frames_are_requested_at_the_viewport_size(session, settings):
    """A frame pixel should be a page pixel, so clicks map without rescaling."""
    _, sink = collect(session)
    await session.start_screencast(sink)

    _, params = next(
        entry for entry in session._context.cdp_sessions[0].sent
        if entry[0] == "Page.startScreencast"
    )
    assert params["maxWidth"] == settings.browser_viewport_width
    assert params["maxHeight"] == settings.browser_viewport_height
    assert params["format"] == "jpeg"


@pytest.mark.asyncio
async def test_a_failing_sink_does_not_break_the_others(session):
    received, good = collect(session)

    def bad(data, metadata):
        raise RuntimeError("this viewer went away")

    await session.start_screencast(bad)
    await session.start_screencast(good)
    session._context.cdp_sessions[0].emit_frame(data="still-delivered")

    assert [d for d, _ in received] == ["still-delivered"]


# ----------------------------------------------------------------- teardown


@pytest.mark.asyncio
async def test_last_viewer_leaving_stops_the_screencast(session):
    _, sink_a = collect(session)
    _, sink_b = collect(session)
    await session.start_screencast(sink_a)
    await session.start_screencast(sink_b)
    cdp = session._context.cdp_sessions[0]

    await session.stop_screencast(sink_a)
    assert session.is_streaming is True, "stopped while a viewer was still watching"
    assert "Page.stopScreencast" not in cdp.methods()

    await session.stop_screencast(sink_b)
    assert session.is_streaming is False
    assert "Page.stopScreencast" in cdp.methods()
    assert cdp.detached is True


@pytest.mark.asyncio
async def test_closing_the_session_tears_the_stream_down(session):
    """Closing the context under a live CDP session strands its viewers."""
    _, sink = collect(session)
    await session.start_screencast(sink)
    cdp = session._context.cdp_sessions[0]

    await session.close()

    assert "Page.stopScreencast" in cdp.methods()
    assert session.is_streaming is False
    assert session.viewer_count == 0


@pytest.mark.asyncio
async def test_stop_without_a_stream_is_harmless(session):
    await session.stop_screencast()
    await session.stop_screencast(lambda d, m: None)


@pytest.mark.asyncio
async def test_streaming_a_closed_session_raises(settings):
    session = BrowserSession("closed", settings)
    with pytest.raises(BrowserError):
        await session.start_screencast(lambda d, m: None)


@pytest.mark.asyncio
async def test_a_failed_attach_leaves_no_viewer_registered(settings, page):
    class Refusing(FakeContext):
        async def new_cdp_session(self, page):
            raise RuntimeError("target detached")

    session = BrowserSession("refusing", settings)
    session._page = page
    session._context = Refusing()

    with pytest.raises(BrowserError, match="could not attach"):
        await session.start_screencast(lambda d, m: None)
    assert session.viewer_count == 0, "a failed viewer stayed registered"


# ------------------------------------------- human and agent, same page


@pytest.mark.asyncio
async def test_human_click_reaches_the_same_page_while_streaming(session, page):
    _, sink = collect(session)
    await session.start_screencast(sink)

    await session.apply_input("click", x=640, y=360)

    assert ("click", 640.0, 360.0, "left", 1) in page.log


@pytest.mark.asyncio
async def test_human_keyboard_reaches_the_page(session, page):
    await session.apply_input("type", text="lofi hip hop")
    await session.apply_input("key", key="Enter")

    assert ("type", "lofi hip hop") in page.log
    assert ("press", "Enter") in page.log


@pytest.mark.asyncio
async def test_human_scroll_reaches_the_page(session, page):
    await session.apply_input("wheel", x=400, y=300, delta_y=320)

    assert ("move", 400.0, 300.0) in page.log
    assert ("wheel", 0.0, 320.0) in page.log


@pytest.mark.asyncio
async def test_agent_observes_the_page_after_human_input(session, page):
    """The whole point: one page, so the agent sees the human's changes."""
    _, sink = collect(session)
    await session.start_screencast(sink)

    await session.apply_input("type", text="typed by the human")
    page.url = "https://www.youtube.com/results?search_query=lofi"
    page.scroll_y = 240

    observation = await session.observe(screenshot=False)

    assert ("type", "typed by the human") in page.log
    assert observation.url.endswith("search_query=lofi")
    assert observation.scroll_y == 240
    assert session.is_streaming is True, "observing killed the stream"


@pytest.mark.asyncio
async def test_input_stays_serialized_against_observation_while_streaming(
    settings, page
):
    """Streaming must not weaken the lock that keeps the two from racing."""
    session = BrowserSession("race", settings)
    session._page = page
    session._context = FakeContext()
    await session.start_screencast(lambda d, m: None)

    order: list[str] = []

    async def slow_evaluate(script, *args):
        if "out.push" in script:
            order.append("observe:start")
            await asyncio.sleep(0.05)
            order.append("observe:end")
            return []
        if "pageHeight" in script:
            return {"scrollY": 0, "pageHeight": 800, "viewportHeight": 800}
        return 0

    page.evaluate = slow_evaluate
    original_click = page.mouse.click

    async def recording_click(*args, **kwargs):
        order.append("click:applied")
        return await original_click(*args, **kwargs)

    page.mouse.click = recording_click

    async def clicking():
        await asyncio.sleep(0.01)
        await session.apply_input("click", x=1, y=1)

    await asyncio.gather(session.observe(screenshot=False), clicking())

    assert order == ["observe:start", "observe:end", "click:applied"]


# ------------------------------------------------ the socket, end to end


def stream_app(session, settings):
    """A minimal app exposing the real WS route over a stub container."""
    from fastapi import FastAPI

    from app.api.tasks import router

    app = FastAPI()
    app.include_router(router)
    app.state.container = type(
        "C", (), {
            "browser": type("B", (), {
                "get": staticmethod(lambda task_id, *, create=True: _ready(session)),
            })(),
            "settings": settings,
            "runner": type("R", (), {"keeps_browser_open": True})(),
            # The route builds a TraceRecorder for human input; it degrades
            # quietly without a real factory, which is what we want here.
            "session_factory": None,
        },
    )()
    return app


async def _ready(session):
    return session


def wait_until(predicate, timeout: float = 3.0) -> None:
    """Wait for the server loop to catch up with what we sent."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("the server never applied the input")


def test_socket_streams_frames_and_applies_input(session, page, settings):
    """One socket: frames out of the real page, input back into it."""
    from fastapi.testclient import TestClient

    client = TestClient(stream_app(session, settings))
    with client.websocket_connect(f"/tasks/{uuid.uuid4()}/browser/stream") as socket:
        assert socket.receive_json()["type"] == "ready"

        # A frame pushed by Chromium arrives without anyone asking for one.
        session._context.cdp_sessions[0].emit_frame(data="bGl2ZQ==")
        frame = socket.receive_json()
        assert frame["type"] == "frame"
        assert frame["data"] == "bGl2ZQ=="
        assert frame["metadata"]["deviceWidth"] == 1280

        socket.send_json({"type": "click", "x": 120, "y": 240})
        socket.send_json({"type": "type", "text": "lofi"})
        socket.send_json({"type": "key", "key": "Enter"})
        socket.send_json({"type": "wheel", "x": 10, "y": 20, "delta_y": 300})
        # Input is applied on the server's loop; wait for it rather than
        # assuming it lands before the socket closes.
        wait_until(lambda: len(page.log) >= 5)

    assert ("click", 120.0, 240.0, "left", 1) in page.log
    assert ("type", "lofi") in page.log
    assert ("press", "Enter") in page.log
    assert ("wheel", 0.0, 300.0) in page.log


def test_socket_rejects_a_bad_event_without_dropping_the_stream(session, page, settings):
    from fastapi.testclient import TestClient

    client = TestClient(stream_app(session, settings))
    with client.websocket_connect(f"/tasks/{uuid.uuid4()}/browser/stream") as socket:
        socket.receive_json()  # ready
        socket.send_json({"type": "evaluate", "text": "fetch('/admin')"})

        message = socket.receive_json()
        assert message["type"] == "error"

        # Still usable afterwards.
        socket.send_json({"type": "key", "key": "Escape"})
        session._context.cdp_sessions[0].emit_frame()
        assert socket.receive_json()["type"] == "frame"
        wait_until(lambda: ("press", "Escape") in page.log)

    assert ("press", "Escape") in page.log
    assert not any(entry[0] == "evaluate" for entry in page.log)


def test_socket_closes_cleanly_when_there_is_no_session(settings):
    from fastapi.testclient import TestClient

    app = stream_app(None, settings)
    app.state.container.browser.get = staticmethod(lambda task_id, *, create=True: _ready(None))
    client = TestClient(app)

    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect) as excinfo,
        client.websocket_connect(f"/tasks/{uuid.uuid4()}/browser/stream") as socket,
    ):
        socket.receive_json()
    assert excinfo.value.code == 4404


def test_disconnecting_releases_the_viewer(session, settings):
    """A closed panel must not leave the screencast running forever."""
    from fastapi.testclient import TestClient

    client = TestClient(stream_app(session, settings))
    with client.websocket_connect(f"/tasks/{uuid.uuid4()}/browser/stream") as socket:
        socket.receive_json()
        assert session.viewer_count == 1

    assert session.viewer_count == 0, "the viewer outlived its socket"
    assert session.is_streaming is False


@pytest.mark.asyncio
async def test_streaming_never_touches_the_observation_lock(session):
    """Frames must not contend with the agent: they are pushed, not captured."""
    _, sink = collect(session)
    await session.start_screencast(sink)

    async with session._lock:  # hold it as `observe()` would
        received, watching = collect(session)
        await session.start_screencast(watching)
        session._context.cdp_sessions[0].emit_frame(data="during-observation")

    assert [d for d, _ in received] == ["during-observation"]
