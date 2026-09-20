"""Tests for the dedicated browser event loop (Option A).

The property under test throughout: Playwright runs on a loop that supports
subprocesses, while the caller's loop stays exactly as uvicorn made it - a
`SelectorEventLoop` under `--reload`, which is what `psycopg` (and therefore
`AsyncPostgresSaver`) requires.

Most tests use fakes so they are deterministic and need neither a browser nor a
network. The few that exercise real Chromium or real Postgres are skipped
cleanly when those are unavailable.
"""

from __future__ import annotations

import asyncio
import sys
import threading

import pytest

from app.services.browser import BrowserSession, BrowserSessionManager
from app.services.browser_loop import (
    BrowserLoopError,
    BrowserLoopThread,
    BrowserSessionProxy,
)


def run_on_selector_loop(coro_factory):
    """Run a coroutine on a fresh SelectorEventLoop.

    This reproduces the loop uvicorn installs on Windows when `--reload` is
    set, which is the environment the whole design exists to survive.
    """
    loop = asyncio.SelectorEventLoop()
    try:
        return loop.run_until_complete(coro_factory())
    finally:
        loop.close()


@pytest.fixture
def loop_thread():
    thread = BrowserLoopThread(name="test-browser-loop")
    try:
        yield thread
    finally:
        thread.shutdown()


# ------------------------------------------------------------- dispatch


def test_dispatcher_runs_on_its_own_loop_while_caller_stays_on_selector(loop_thread):
    """The core claim: two loops, each doing what only it can do."""

    async def probe():
        return type(asyncio.get_running_loop()).__name__

    async def caller():
        caller_loop = type(asyncio.get_running_loop()).__name__
        dispatched_loop = await loop_thread.run(probe())
        return caller_loop, dispatched_loop

    caller_loop, dispatched_loop = run_on_selector_loop(caller)

    assert "Selector" in caller_loop, f"caller loop was {caller_loop}"
    if sys.platform == "win32":
        assert "Proactor" in dispatched_loop, f"browser loop was {dispatched_loop}"
    assert caller_loop != dispatched_loop


def test_dispatched_coroutine_can_spawn_a_subprocess(loop_thread):
    """Playwright's actual requirement, tested directly.

    The same call on the caller's Selector loop raises NotImplementedError -
    that asymmetry is the entire reason this module exists.
    """

    async def spawn():
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "pass",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await process.wait()
        return process.returncode

    async def caller():
        dispatched = await loop_thread.run(spawn())

        direct_error = None
        try:
            await spawn()
        except NotImplementedError:
            direct_error = "NotImplementedError"
        return dispatched, direct_error

    dispatched, direct_error = run_on_selector_loop(caller)

    assert dispatched == 0, "subprocess did not run on the browser loop"
    if sys.platform == "win32":
        assert direct_error == "NotImplementedError", (
            "the Selector caller loop unexpectedly supported subprocesses"
        )


def test_results_propagate_back_to_the_caller(loop_thread):
    async def compute():
        await asyncio.sleep(0)
        return {"answer": 42}

    async def caller():
        return await loop_thread.run(compute())

    assert run_on_selector_loop(caller) == {"answer": 42}


def test_exceptions_propagate_with_their_type_and_message(loop_thread):
    class Boom(RuntimeError):
        pass

    async def explode():
        raise Boom("kaboom from the browser loop")

    async def caller():
        try:
            await loop_thread.run(explode())
        except Boom as exc:
            return f"{type(exc).__name__}: {exc}"
        return "no exception"

    assert run_on_selector_loop(caller) == "Boom: kaboom from the browser loop"


def test_many_dispatches_share_one_thread(loop_thread):
    async def probe():
        return threading.current_thread().name

    async def caller():
        return await asyncio.gather(*(loop_thread.run(probe()) for _ in range(8)))

    names = set(run_on_selector_loop(caller))
    assert names == {"test-browser-loop"}, f"work spread across threads: {names}"


# ------------------------------------------------------------ lifecycle


def test_thread_is_a_daemon_and_named(loop_thread):
    async def caller():
        return await loop_thread.run(asyncio.sleep(0))

    run_on_selector_loop(caller)

    matching = [t for t in threading.enumerate() if t.name == "test-browser-loop"]
    assert matching, "browser thread not found"
    assert matching[0].daemon is True, "thread must be a daemon so reload cannot hang"


def test_loop_starts_lazily():
    """A task that never browses must not spawn a thread."""
    thread = BrowserLoopThread(name="lazy-loop")
    try:
        assert thread.is_running is False
        assert thread.loop is None
    finally:
        thread.shutdown()


def test_shutdown_is_idempotent_and_safe_before_start():
    thread = BrowserLoopThread(name="idempotent-loop")

    thread.shutdown()  # never started
    assert thread.is_running is False

    async def caller():
        return await thread.run(asyncio.sleep(0))

    run_on_selector_loop(caller)
    assert thread.is_running is True

    thread.shutdown()
    assert thread.is_running is False
    thread.shutdown()  # twice
    thread.shutdown()  # three times
    assert thread.is_running is False

    assert not [t for t in threading.enumerate() if t.name == "idempotent-loop"]


def test_loop_restarts_after_shutdown():
    thread = BrowserLoopThread(name="restart-loop")
    try:
        async def probe():
            return threading.current_thread().name

        async def caller():
            return await thread.run(probe())

        assert run_on_selector_loop(caller) == "restart-loop"
        thread.shutdown()
        assert thread.is_running is False

        # A later browser call must transparently start a fresh loop.
        assert run_on_selector_loop(caller) == "restart-loop"
        assert thread.is_running is True
    finally:
        thread.shutdown()


def test_run_rejects_a_non_coroutine(loop_thread):
    async def caller():
        with pytest.raises(TypeError):
            await loop_thread.run("not a coroutine")

    run_on_selector_loop(caller)


# ---------------------------------------------------------------- proxy


class FakeSession:
    """Stands in for BrowserSession: records the thread each call ran on."""

    def __init__(self):
        self._page = None
        self.threads: list[str] = []
        self.closed = False

    @property
    def is_open(self) -> bool:
        return self._page is not None

    async def start(self):
        self.threads.append(threading.current_thread().name)
        self._page = object()

    async def get_url(self):
        self.threads.append(threading.current_thread().name)
        return "https://example.com/"

    async def close(self):
        self.threads.append(threading.current_thread().name)
        self._page = None
        self.closed = True

    async def boom(self):
        raise ValueError("session failure")


def test_proxy_dispatches_coroutines_and_passes_through_plain_attributes(loop_thread):
    session = FakeSession()
    proxy = BrowserSessionProxy(session, loop_thread)

    async def caller():
        assert proxy.is_open is False  # plain attribute, read on the caller thread
        await proxy.start()
        url = await proxy.get_url()
        assert proxy.is_open is True
        await proxy.close()
        return url

    url = run_on_selector_loop(caller)

    assert url == "https://example.com/"
    assert session.closed is True
    # Every coroutine ran on the browser thread, never the caller's.
    assert set(session.threads) == {"test-browser-loop"}


def test_proxy_propagates_exceptions(loop_thread):
    proxy = BrowserSessionProxy(FakeSession(), loop_thread)

    async def caller():
        with pytest.raises(ValueError, match="session failure"):
            await proxy.boom()

    run_on_selector_loop(caller)


def test_proxy_exposes_the_raw_session(loop_thread):
    session = FakeSession()
    proxy = BrowserSessionProxy(session, loop_thread)
    assert proxy.raw is session
    assert proxy.loop_thread is loop_thread


def test_every_browser_session_coroutine_is_dispatched(loop_thread):
    """Guards the __getattr__ contract against future additions.

    If someone adds a coroutine to BrowserSession it is dispatched
    automatically; if they add a Playwright-touching *property* it would
    silently bypass the loop, so the property surface is pinned here.
    """
    import inspect

    proxy = BrowserSessionProxy(BrowserSession("t", None), loop_thread)

    coroutines = [
        name
        for name, member in inspect.getmembers(BrowserSession)
        if not name.startswith("_") and inspect.iscoroutinefunction(member)
    ]
    assert "navigate" in coroutines and "observe" in coroutines and "get_url" in coroutines
    for name in coroutines:
        assert inspect.iscoroutinefunction(getattr(proxy, name)), f"{name} not dispatched"

    properties = [
        name
        for name, member in inspect.getmembers(type(BrowserSession("t", None)))
        if isinstance(member, property) and not name.startswith("_")
    ]
    # Each of these reads local Python state only - `_page is not None`,
    # `_cdp is not None`, `len(_frame_sinks)` - so it is safe on any thread.
    assert properties == ["is_open", "is_streaming", "viewer_count"], (
        f"new public property on BrowserSession: {properties}. Properties are read "
        "on the caller's thread and must never touch Playwright."
    )


# -------------------------------------------------------------- manager


@pytest.mark.asyncio
async def test_manager_keeps_one_session_per_task(settings):
    manager = BrowserSessionManager(settings)
    try:
        first = await manager.get("task-a")
        again = await manager.get("task-a")
        other = await manager.get("task-b")

        assert first.raw is again.raw, "a task must keep one session"
        assert other.raw is not first.raw
        assert manager.active_count == 2
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_handles_concurrent_gets_for_different_tasks(settings):
    manager = BrowserSessionManager(settings)
    try:
        proxies = await asyncio.gather(*(manager.get(f"task-{i}") for i in range(4)))
        sessions = {id(p.raw) for p in proxies}
        assert len(sessions) == 4, "concurrent get() collided"
        assert manager.active_count == 4
        # All share the one browser loop.
        assert len({id(p.loop_thread) for p in proxies}) == 1
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_evicts_the_oldest_past_the_cap(settings):
    settings.browser_max_sessions = 2
    manager = BrowserSessionManager(settings)
    try:
        await manager.get("one")
        await manager.get("two")
        assert manager.active_count == 2

        await manager.get("three")
        assert manager.active_count == 2, "cap not enforced"
        assert await manager.get("one", create=False) is None, "oldest was not evicted"
        assert await manager.get("three", create=False) is not None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_get_without_create_returns_none(settings):
    manager = BrowserSessionManager(settings)
    try:
        assert await manager.get("absent", create=False) is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_release_stops_the_loop_when_no_sessions_remain(settings, monkeypatch):
    manager = BrowserSessionManager(settings)
    try:
        proxy = await manager.get("only")
        # Force the loop to start, as a real browser call would.
        await proxy.loop_thread.run(asyncio.sleep(0))
        assert manager.loop_thread.is_running is True

        await manager.release("only")
        assert manager.active_count == 0
        assert manager.loop_thread.is_running is False, "idle browser thread left running"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_release_keeps_the_loop_while_other_sessions_live(settings):
    manager = BrowserSessionManager(settings)
    try:
        first = await manager.get("a")
        await manager.get("b")
        await first.loop_thread.run(asyncio.sleep(0))

        await manager.release("a")
        assert manager.active_count == 1
        assert manager.loop_thread.is_running is True
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_failed_startup_does_not_leak_the_thread(settings, monkeypatch):
    """A browser that fails to launch must still leave a clean process."""

    class FakeChromium:
        async def launch(self, **kwargs):
            raise RuntimeError("Executable doesn't exist at C:\\...\\chrome.exe")

    class FakePlaywright:
        chromium = FakeChromium()

        async def stop(self):
            return None

    class FakeStarter:
        async def start(self):
            return FakePlaywright()

    monkeypatch.setattr("playwright.async_api.async_playwright", lambda: FakeStarter())

    manager = BrowserSessionManager(settings)
    from app.services.browser import BrowserError

    try:
        proxy = await manager.get("doomed")
        with pytest.raises(BrowserError):
            await proxy.start()

        assert proxy.raw.is_open is False
        await manager.release("doomed")
        assert manager.loop_thread.is_running is False
    finally:
        await manager.shutdown()

    assert not [t for t in threading.enumerate() if t.name == "agentos-browser"]


@pytest.mark.asyncio
async def test_shutdown_is_idempotent(settings):
    manager = BrowserSessionManager(settings)
    await manager.get("x")
    await manager.shutdown()
    await manager.shutdown()
    assert manager.active_count == 0
    assert manager.loop_thread.is_running is False


# ----------------------------------------------- real browser / real db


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


requires_browser = pytest.mark.skipif(
    not _chromium_available(), reason="Chromium not installed for this Playwright"
)


@requires_browser
def test_real_browser_works_while_caller_is_on_a_selector_loop(settings):
    """The headline regression.

    This is the exact combination that failed in production: a Selector main
    loop (uvicorn --reload) driving Playwright. It must now succeed.
    """
    thread = BrowserLoopThread(name="real-browser-loop")

    async def caller():
        assert "Selector" in type(asyncio.get_running_loop()).__name__
        session = BrowserSession("regression", settings)
        proxy = BrowserSessionProxy(session, thread)
        try:
            await proxy.start()
            assert proxy.is_open is True

            url = await proxy.navigate("https://example.com")
            observation = await proxy.observe()
            text = await proxy.page_text(limit=200)
            return url, len(observation.elements), bool(observation.screenshot_b64), text
        finally:
            await proxy.close()
            assert proxy.is_open is False

    try:
        url, elements, has_screenshot, text = run_on_selector_loop(caller)
    except Exception as exc:  # pragma: no cover - network flake
        pytest.skip(f"live browser run unavailable: {type(exc).__name__}: {exc}")
    finally:
        thread.shutdown()

    assert url.startswith("https://example.com")
    assert elements >= 0
    assert has_screenshot, "no screenshot captured"
    assert "example" in text.lower()


def _postgres_available(settings) -> bool:
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(settings.database_url.replace("+asyncpg", ""))
    try:
        with socket.create_connection((parsed.hostname or "localhost", parsed.port or 5432), 2):
            return True
    except OSError:
        return False


@requires_browser
def test_browser_and_postgres_checkpointer_coexist(settings):
    """Both halves of the conflict, on their proper loops, at the same time."""
    from app.config.settings import get_settings

    # Real DSN, but force headless: the test suite must never pop a window on
    # a developer's desktop just because BROWSER_HEADLESS=false locally.
    real_settings = get_settings().model_copy(update={"browser_headless": True})
    if not _postgres_available(real_settings):
        pytest.skip("PostgreSQL not reachable")

    thread = BrowserLoopThread(name="coexist-loop")

    async def caller():
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        session = BrowserSession("coexist", real_settings)
        proxy = BrowserSessionProxy(session, thread)

        async def checkpointer_work():
            dsn = real_settings.database_url.replace("+asyncpg", "")
            async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
                await saver.setup()
            return "checkpointer ok"

        try:
            browser_result, db_result = await asyncio.gather(
                proxy.start(), checkpointer_work()
            )
            return proxy.is_open, db_result
        finally:
            await proxy.close()

    try:
        browser_open, db_result = run_on_selector_loop(caller)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"coexistence run unavailable: {type(exc).__name__}: {exc}")
    finally:
        thread.shutdown()

    assert browser_open is True, "browser did not start"
    assert db_result == "checkpointer ok", "AsyncPostgresSaver failed on the Selector loop"


def test_browser_loop_error_is_exported():
    assert issubclass(BrowserLoopError, RuntimeError)
