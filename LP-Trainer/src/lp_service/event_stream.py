"""SSE replay and follow. Never hold a database connection while waiting for a client."""

import asyncio
import time
from typing import NamedTuple

from fastapi.responses import StreamingResponse

from .errors import Problem
from .event_history import read_page
from .store import FINAL, dump


class Frame(NamedTuple):
    status: str
    cursor: int
    more: bool
    text: str


def _frame(store, key, after):
    # Encode the potentially large gradient payload in the same worker thread
    # as the read, after releasing the database snapshot.
    page = read_page(store, key, after, 200)
    items = page.events
    if not items:
        return Frame(page.status, after, False, "")
    seen = items[-1]["seq"]
    return Frame(page.status, seen, seen < page.seq, f"id: {seen}\ndata: {dump(items)}\n\n")


async def stream_response(request, scheduler, key, after):
    store = scheduler.store
    header = request.headers.get("last-event-id", "")
    cursor = max(after, int(header)) if header.isdecimal() and len(header) < 16 else after

    async def poll(frame):
        last = time.monotonic()
        while not scheduler.closed.is_set() and not await request.is_disconnected():
            if frame.text:
                yield frame.text
                last = time.monotonic()
            if not frame.more:
                if store.closing and frame.status == "queued":
                    yield "event: closing\ndata: {}\n\n"
                    return
                if frame.status in FINAL:
                    yield "event: done\ndata: {}\n\n"
                    return
                if time.monotonic() - last >= 10:
                    yield ": connected\n\n"
                    last = time.monotonic()
                await asyncio.sleep(0.35)
            try:
                frame = await asyncio.to_thread(_frame, store, key, frame.cursor)
            except Problem as exc:
                if exc.status != 404:
                    raise
                yield "event: done\ndata: {}\n\n"
                return

    # A missing task must fail before the HTTP response is committed.
    first = await asyncio.to_thread(_frame, store, key, cursor)
    return StreamingResponse(poll(first), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})
