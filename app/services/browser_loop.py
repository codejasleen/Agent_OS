"""A dedicated event loop for Playwright, on its own thread.

Windows forces an awkward choice on a single event loop:

* `psycopg` (which LangGraph's `AsyncPostgresSaver` is built on) drives its I/O
  with `loop.add_reader()` / `add_writer()`, which **ProactorEventLoop does not
  implement**.
* Playwright starts its driver with `create_subprocess_exec()`, which
  **SelectorEventLoop does not implement**.

Uvicorn's `--reload` sets `use_subprocess=True`, and its loop factory then
returns a `SelectorEventLoop` on Windows. That keeps the checkpointer working
and breaks the browser.

Rather than give one of them up, the browser gets its own loop. The main loop
stays exactly as uvicorn made it - the checkpointer is untouched, and no global
event-loop policy is changed. Browser coroutines are marshalled onto a
`ProactorEventLoop` running on a daemon thread, and their results are awaited
back on the caller's loop.

The invariant that makes this safe: a Playwright object is bound to the loop
that created it. Every handle a `BrowserSession` holds is created *and* used on
the browser loop, and never migrates.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import sys
import threading
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_START_TIMEOUT_S = 15.0
DEFAULT_SHUTDOWN_TIMEOUT_S = 15.0


class BrowserLoopError(RuntimeError):
    """The browser loop could not be started, or is no longer running."""


class BrowserLoopThread:
    """Owns an event loop on a dedicated daemon thread.

    Started lazily: a task that never browses never spawns the thread. Safe to
    `shutdown()` more than once, and safe to start again afterwards.
    """

    def __init__(
        self,
        name: str = "agentos-browser",
        *,
        start_timeout_s: float = DEFAULT_START_TIMEOUT_S,
    ) -> None:
        self._name = name
        self._start_timeout_s = start_timeout_s
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        #: A threading lock, not an asyncio one: start/shutdown are called from
        #: the main loop but manipulate cross-thread state.
        self._lock = threading.Lock()

    # ------------------------------------------------------------ state
    @property
    def is_running(self) -> bool:
        thread, loop = self._thread, self._loop
        return thread is not None and thread.is_alive() and loop is not None

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        return self._loop

    @property
    def thread_name(self) -> str:
        return self._name

    @staticmethod
    def _new_loop() -> asyncio.AbstractEventLoop:
        """A loop that can spawn subprocesses.

        Only Windows needs the explicit Proactor loop; elsewhere the default
        loop already supports subprocesses.
        """
        if sys.platform == "win32":
            return asyncio.ProactorEventLoop()
        return asyncio.new_event_loop()

    # ---------------------------------------------------------- lifecycle
    def ensure_started(self) -> None:
        with self._lock:
            if self.is_running:
                return

            self._ready.clear()
            loop = self._new_loop()
            thread = threading.Thread(target=self._run, args=(loop,), name=self._name, daemon=True)
            self._loop = loop
            self._thread = thread
            thread.start()

        if not self._ready.wait(timeout=self._start_timeout_s):
            self.shutdown()
            raise BrowserLoopError(
                f"browser event loop did not start within {self._start_timeout_s:.0f}s"
            )
        logger.debug("browser loop started on thread %s (%s)", self._name, type(self._loop).__name__)

    def _run(self, loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        loop.call_soon(self._ready.set)
        try:
            loop.run_forever()
        finally:
            # Cancel anything still pending so the loop closes cleanly rather
            # than emitting "Task was destroyed but it is pending" on reload.
            with contextlib.suppress(Exception):
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                loop.run_until_complete(loop.shutdown_asyncgens())
            with contextlib.suppress(Exception):
                loop.close()

    def shutdown(self, timeout: float = DEFAULT_SHUTDOWN_TIMEOUT_S) -> None:
        """Stop the loop and join the thread. Idempotent."""
        with self._lock:
            thread, loop = self._thread, self._loop
            self._thread = None
            self._loop = None
            self._ready.clear()

        if thread is None or loop is None:
            return  # never started, or already shut down

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(loop.stop)

        thread.join(timeout=timeout)
        if thread.is_alive():  # pragma: no cover - only on a wedged browser
            logger.warning("browser loop thread did not stop within %.0fs", timeout)

    # -------------------------------------------------------------- run
    async def run(self, coro: Any) -> Any:
        """Await `coro` on the browser loop, from any other loop.

        The coroutine executes on the browser thread; the caller awaits
        normally on its own loop.
        """
        if not inspect.isawaitable(coro):  # pragma: no cover - programming error
            raise TypeError(f"expected a coroutine, got {type(coro).__name__}")

        try:
            self.ensure_started()
        except BrowserLoopError:
            coro.close()  # never awaited; close it to avoid a warning
            raise

        loop = self._loop
        if loop is None or loop.is_closed():  # pragma: no cover - race on shutdown
            coro.close()
            raise BrowserLoopError("browser event loop is not running")

        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            # Propagate cancellation across the thread boundary.
            future.cancel()
            raise


class BrowserSessionProxy:
    """Dispatches a `BrowserSession`'s coroutines onto the browser loop.

    The rule, and the whole contract of this class:

    * **coroutine methods are dispatched** to the browser loop, so every
      Playwright call happens on the loop that created the objects;
    * **plain attributes pass through** and are read on the caller's thread,
      so they must not touch Playwright. `BrowserSession.is_open` is written
      that way deliberately, and `current_url` became the coroutine
      `get_url()` for exactly this reason.

    Using `__getattr__` rather than restating all fourteen methods keeps
    `BrowserSession` the single definition of browser behaviour, and means a
    method added there is dispatched automatically instead of silently
    bypassing the loop.
    """

    __slots__ = ("_session", "_loop_thread")

    def __init__(self, session: Any, loop_thread: BrowserLoopThread) -> None:
        self._session = session
        self._loop_thread = loop_thread

    @property
    def raw(self) -> Any:
        """The underlying session. For tests and introspection only."""
        return self._session

    @property
    def loop_thread(self) -> BrowserLoopThread:
        return self._loop_thread

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)

        attribute = getattr(self._session, name)

        if inspect.iscoroutinefunction(attribute):
            loop_thread = self._loop_thread

            @functools.wraps(attribute)
            async def dispatched(*args: Any, **kwargs: Any) -> Any:
                return await loop_thread.run(attribute(*args, **kwargs))

            return dispatched

        return attribute

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<BrowserSessionProxy {self._session!r} on {self._loop_thread.thread_name}>"
