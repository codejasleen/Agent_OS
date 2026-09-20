"""`BROWSER_KEEP_OPEN`: keeping the final page on screen after a run.

The browser runs headless on the backend and the dashboard's browser panel is
the only visible surface, so "keep open" means holding the *session* alive for
the panel to render - not leaving a desktop window lying around.

The rule is narrow on purpose. Exactly one exit path may skip the teardown: a
run that completed successfully with the flag on. Cancellation, crashes, failed
runs and shutdown all release exactly as they did before, because an agent that
quietly leaks Chromium processes is worse than one that tears down too eagerly.
"""

from __future__ import annotations

import uuid

import pytest

from app.agent.runner import TaskRunner
from app.agent.state import TaskStatus


class FakeBrowserManager:
    """Records releases instead of driving Playwright."""

    def __init__(self) -> None:
        self.released: list[str] = []
        self.shutdown_calls = 0

    async def release(self, task_id: str) -> None:
        self.released.append(task_id)

    async def shutdown(self) -> None:
        self.shutdown_calls += 1


def runner_with(settings, manager, *, keep_open: bool, headless: bool) -> TaskRunner:
    settings.browser_keep_open = keep_open
    settings.browser_headless = headless
    return TaskRunner(
        settings=settings,
        session_factory=None,
        registry=registry_stub(),
        policy=None,
        browser_manager=manager,
    )


def registry_stub():
    from app.tools.registry import build_default_registry

    return build_default_registry()


@pytest.fixture
def manager() -> FakeBrowserManager:
    return FakeBrowserManager()


# --------------------------------------------------------- the flag itself


@pytest.mark.parametrize(
    ("keep_open", "headless", "expected"),
    [
        # Headless is the product default: the dashboard panel renders the
        # session, so there is no desktop window and none is needed.
        (True, True, True),
        (True, False, True),
        (False, True, False),   # flag off: unchanged behaviour
        (False, False, False),
    ],
)
def test_keep_open_is_independent_of_headless(
    settings, manager, keep_open, headless, expected
):
    runner = runner_with(settings, manager, keep_open=keep_open, headless=headless)
    assert runner.keeps_browser_open is expected


def test_flag_defaults_to_off(settings):
    """An unconfigured install must behave exactly as before."""
    assert settings.browser_keep_open is False


# ------------------------------------------------------------ release paths


@pytest.mark.asyncio
async def test_successful_completion_keeps_the_browser(settings, manager):
    runner = runner_with(settings, manager, keep_open=True, headless=False)
    task_id = uuid.uuid4()

    await runner._release_browser(task_id, completed=True)

    assert manager.released == [], "the browser was closed despite BROWSER_KEEP_OPEN"


@pytest.mark.asyncio
async def test_cancellation_always_releases(settings, manager):
    """The user ending a task is an explicit close."""
    runner = runner_with(settings, manager, keep_open=True, headless=False)
    task_id = uuid.uuid4()

    await runner._release_browser(task_id)  # the cancel path passes no `completed`

    assert manager.released == [str(task_id)]


@pytest.mark.asyncio
async def test_crash_always_releases(settings, manager):
    runner = runner_with(settings, manager, keep_open=True, headless=False)
    task_id = uuid.uuid4()

    await runner._release_browser(task_id, completed=False)

    assert manager.released == [str(task_id)]


@pytest.mark.asyncio
async def test_failed_run_releases_even_when_completed_path_is_used(settings, manager):
    """`_execute` passes `completed=status is COMPLETED`; a FAILED run releases."""
    runner = runner_with(settings, manager, keep_open=True, headless=False)
    task_id = uuid.uuid4()

    await runner._release_browser(
        task_id, completed=TaskStatus.FAILED is TaskStatus.COMPLETED
    )

    assert manager.released == [str(task_id)]


@pytest.mark.asyncio
async def test_headless_completion_keeps_the_session_for_the_panel(settings, manager):
    """The product default: no desktop window, but the panel keeps showing it."""
    runner = runner_with(settings, manager, keep_open=True, headless=True)
    task_id = uuid.uuid4()

    await runner._release_browser(task_id, completed=True)

    assert manager.released == [], "the final page was discarded before the user saw it"


@pytest.mark.asyncio
async def test_completion_releases_when_the_flag_is_off(settings, manager):
    runner = runner_with(settings, manager, keep_open=False, headless=False)
    task_id = uuid.uuid4()

    await runner._release_browser(task_id, completed=True)

    assert manager.released == [str(task_id)]


@pytest.mark.asyncio
async def test_no_browser_manager_is_harmless(settings):
    runner = TaskRunner(
        settings=settings,
        session_factory=None,
        registry=registry_stub(),
        policy=None,
        browser_manager=None,
    )
    await runner._release_browser(uuid.uuid4(), completed=True)  # must not raise


@pytest.mark.asyncio
async def test_a_failing_release_never_propagates(settings):
    """A dead browser must not turn a finished task into a crashed one."""

    class Exploding(FakeBrowserManager):
        async def release(self, task_id: str) -> None:
            raise RuntimeError("browser already gone")

    runner = runner_with(settings, Exploding(), keep_open=False, headless=False)
    await runner._release_browser(uuid.uuid4(), completed=True)


# ------------------------------------------------- the escape hatches remain


@pytest.mark.asyncio
async def test_manager_shutdown_closes_kept_open_sessions(settings):
    """Whatever is held open, process shutdown still reclaims it."""
    from app.services.browser import BrowserSessionManager

    settings.browser_keep_open = True
    settings.browser_headless = False
    manager = BrowserSessionManager(settings)

    await manager.get("kept-open-task")
    assert manager.active_count == 1

    await manager.shutdown()
    assert manager.active_count == 0
    assert manager.loop_thread.is_running is False


@pytest.mark.asyncio
async def test_explicit_release_closes_a_kept_open_session(settings):
    """What the UI's close button does."""
    from app.services.browser import BrowserSessionManager

    settings.browser_keep_open = True
    settings.browser_headless = False
    manager = BrowserSessionManager(settings)

    await manager.get("kept-open-task")
    await manager.release("kept-open-task")

    assert manager.active_count == 0


# ------------------------------------------------------------ the endpoints


class StubSession:
    is_open = True

    async def get_url(self):
        return "https://www.youtube.com/watch?v=lofi"

    async def page_title(self):
        return "lofi hip hop radio"

    async def live_screenshot(self):
        # base64 of the PNG magic bytes, so the endpoint's decode is checked.
        return "iVBORw0KGgo="


class StubBrowser:
    def __init__(self, session=None) -> None:
        self.session = session
        self.released: list[str] = []

    async def get(self, task_id, *, create=True):
        return self.session

    async def release(self, task_id):
        self.released.append(task_id)
        self.session = None


class StubContainer:
    def __init__(self, settings, browser, runner) -> None:
        self.settings = settings
        self.browser = browser
        self.runner = runner


@pytest.mark.asyncio
async def test_status_reports_a_kept_open_browser(settings, manager):
    from app.api.tasks import browser_status

    runner = runner_with(settings, manager, keep_open=True, headless=False)
    container = StubContainer(settings, StubBrowser(StubSession()), runner)

    result = await browser_status(uuid.uuid4(), container)

    assert result.open is True
    assert result.keep_open is True
    assert result.headless is False
    assert "youtube" in result.url


@pytest.mark.asyncio
async def test_status_when_nothing_is_open(settings, manager):
    from app.api.tasks import browser_status

    runner = runner_with(settings, manager, keep_open=False, headless=True)
    container = StubContainer(settings, StubBrowser(None), runner)

    result = await browser_status(uuid.uuid4(), container)

    assert result.open is False
    assert result.keep_open is False
    assert result.url == ""


@pytest.mark.asyncio
async def test_close_endpoint_releases_then_reports_closed(settings, manager):
    """The explicit close the user triggers from the browser panel."""
    from app.api.tasks import close_browser

    runner = runner_with(settings, manager, keep_open=True, headless=False)
    browser = StubBrowser(StubSession())
    task_id = uuid.uuid4()

    result = await close_browser(task_id, StubContainer(settings, browser, runner))

    assert browser.released == [str(task_id)]
    assert result.open is False


@pytest.mark.asyncio
async def test_screenshot_returns_png_bytes(settings, manager):
    from app.api.tasks import browser_screenshot

    runner = runner_with(settings, manager, keep_open=True, headless=False)
    container = StubContainer(settings, StubBrowser(StubSession()), runner)

    response = await browser_screenshot(uuid.uuid4(), container)

    assert response.media_type == "image/png"
    assert response.body == b"\x89PNG\r\n\x1a\n", "base64 was not decoded to raw PNG"
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_screenshot_404s_without_a_session(settings, manager):
    from fastapi import HTTPException

    from app.api.tasks import browser_screenshot

    runner = runner_with(settings, manager, keep_open=True, headless=False)
    container = StubContainer(settings, StubBrowser(None), runner)

    with pytest.raises(HTTPException) as excinfo:
        await browser_screenshot(uuid.uuid4(), container)
    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_live_screenshot_never_observes_the_page(settings):
    """Polling the live view must not re-stamp indices or draw marks."""
    from app.services.browser import DRAW_MARKS_JS, BrowserSession

    evaluated: list[str] = []

    class FakePage:
        async def evaluate(self, script, *args):
            evaluated.append(script)
            return []

        async def screenshot(self, **_kwargs):
            return b"\x89PNG\r\n\x1a\n"

    session = BrowserSession("live", settings)
    session._page = FakePage()

    encoded = await session.live_screenshot()

    assert encoded, "no image returned"
    assert evaluated == [], "the live view mutated the page"
    assert DRAW_MARKS_JS not in evaluated


@pytest.mark.asyncio
async def test_a_kept_open_session_still_yields_its_slot(settings):
    """Held-open sessions must not starve a new task of a browser."""
    from app.services.browser import BrowserSessionManager

    settings.browser_keep_open = True
    settings.browser_headless = False
    settings.browser_max_sessions = 1
    manager = BrowserSessionManager(settings)

    await manager.get("finished-task")
    await manager.get("new-task")  # evicts the oldest rather than refusing

    assert manager.active_count == 1
    await manager.shutdown()
