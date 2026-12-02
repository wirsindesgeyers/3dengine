"""In-process pub/sub for WebSocket clients. Slow clients lose old events, never block the queue.

publish() may be called from FastAPI's threadpool (sync routes) as well as from the event loop.
asyncio.Queue is not thread-safe, so calls from another thread are handed to the loop.
"""

from __future__ import annotations

import asyncio


class EventBus:
    def __init__(self, maxsize: int = 512) -> None:
        self._subs: set[asyncio.Queue] = set()
        self._maxsize = maxsize
        self._loop: asyncio.AbstractEventLoop | None = None

    def subscribe(self) -> asyncio.Queue:
        self._loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=self._maxsize)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    def publish(self, event: dict) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is not loop:
                loop.call_soon_threadsafe(self._deliver, event)
                return
        self._deliver(event)

    def _deliver(self, event: dict) -> None:
        for q in list(self._subs):
            if q.full():
                try:
                    q.get_nowait()  # drop the oldest
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(event)

    @property
    def subscribers(self) -> int:
        return len(self._subs)
