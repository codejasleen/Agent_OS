"""In-process publish/subscribe used to stream live task events to the UI.

Deliberately simple: a per-task set of asyncio queues. The SSE endpoint
subscribes *before* backfilling from the database and de-duplicates by sequence
number, so no event is lost in the gap between the two.

Limitation, stated plainly: this is single-process. Running multiple API workers
means a subscriber only sees events from its own worker, and the endpoint falls
back to database polling to stay correct. Postgres LISTEN/NOTIFY is the natural
upgrade and is isolated behind this module.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

_QUEUE_MAXSIZE = 512


class EventBus:
    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._lock = asyncio.Lock()

    async def publish(self, topic: str, event: dict[str, Any]) -> None:
        queues = self._subscribers.get(topic)
        if not queues:
            return
        for queue in list(queues):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # A slow consumer must not block the agent loop. It will
                # recover the missed events from the database backfill.
                pass

    @contextlib.asynccontextmanager
    async def subscribe(self, topic: str) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_QUEUE_MAXSIZE)
        async with self._lock:
            self._subscribers.setdefault(topic, set()).add(queue)
        try:
            yield queue
        finally:
            async with self._lock:
                subscribers = self._subscribers.get(topic)
                if subscribers is not None:
                    subscribers.discard(queue)
                    if not subscribers:
                        self._subscribers.pop(topic, None)

    def subscriber_count(self, topic: str) -> int:
        return len(self._subscribers.get(topic, ()))


_bus = EventBus()


def get_event_bus() -> EventBus:
    return _bus
