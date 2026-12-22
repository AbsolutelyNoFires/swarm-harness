"""In-process pub/sub EventBus feeding live SSE telemetry to the Operator Web UI."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator


class EventBus:
    """Lightweight asyncio broadcast bus for Server-Sent Events."""

    def __init__(self, max_queue_size: int = 256) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._max_queue_size = max_queue_size

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        """Broadcast an event to all active SSE subscribers without blocking."""
        envelope = {
            "type": event_type,
            "ts": time.time(),
            "data": data,
        }
        stale: list[asyncio.Queue[dict[str, Any]]] = []
        for q in self._subscribers:
            try:
                q.put_nowait(envelope)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(envelope)
                except asyncio.QueueEmpty:
                    pass
                except asyncio.QueueFull:
                    stale.append(q)
        for q in stale:
            self._subscribers.discard(q)

    async def subscribe(self) -> AsyncIterator[str]:
        """Yield SSE-formatted event frames with periodic keepalive comments."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=self._max_queue_size
        )
        self._subscribers.add(queue)
        try:
            yield f"event: connected\ndata: {json.dumps({'ts': time.time()})}\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    payload = json.dumps(item, default=str)
                    yield f"event: {item['type']}\ndata: {payload}\n\n"
                except asyncio.TimeoutError:
                    yield f": keepalive {int(time.time())}\n\n"
        finally:
            self._subscribers.discard(queue)
