"""Local-v1 task routes. SSE cursors and paged history use the same sequence."""

import asyncio
import logging
import sqlite3
import threading
import time

from fastapi import Query, Request
from fastapi.responses import StreamingResponse

from . import measurements, monitor
from .assets import task_detail
from .errors import require
from .live import register as register_live
from .sampling_history import available
from .store import FINAL, dump
from .submission import submit, submit_batch


def _wait_for_finish(scheduler, callback):
    warned = False
    while not scheduler.closed.wait(0.5):
        try:
            current = scheduler.store.schedule()
        except sqlite3.OperationalError:
            # A transient lock must neither abandon shutdown nor bypass a live worker.
            if not warned:
                logging.warning("等待退出时暂时无法读取任务库，将重试", exc_info=True)
                warned = True
            continue
        if current is None:
            callback()
            return


def register(app, checks, scheduler):
    store = scheduler.store
    register_live(app, store)
    root = "/api/v1/runs"

    @app.get("/api/v1/monitor")
    def summary(counts: bool = False, workflow: str | None = Query(None, min_length=1, max_length=96)):
        return monitor.summary(store, counts, workflow)

    @app.get(root)
    def page(
        limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0, le=10000000), active: bool = False,
        workflow: str | None = Query(None, min_length=1, max_length=96),
        target: str | None = Query(None, min_length=1, max_length=96),
        sampling: bool = False,
    ):
        require(target is None or workflow is not None, "指定训练分支时须同时选择工作流")
        result = store.page(limit, offset, active=active, workflow=workflow, target=target, sampling=sampling)
        if sampling:
            for row in result["runs"]:
                row["output_available"] = available(row)
        return result

    @app.post(root, status_code=202)
    def enqueue(body: dict):
        key = submit(store, checks, body)
        scheduler.wake.set()
        return store.get(key)

    @app.post(root + "/batch", status_code=202)
    def batch(body: dict):
        ids = submit_batch(store, checks, body)
        scheduler.wake.set()
        return {"ids": ids}

    @app.post("/api/v1/queue")
    def pause(body: dict):
        require(type(body.get("paused")) is bool, "需要提供队列状态")
        store.pause(body["paused"])
        scheduler.wake.set()
        return {"paused": body["paused"]}

    @app.post("/api/v1/service/shutdown", status_code=202)
    def service_stop(body: dict):
        callback = getattr(app.state, "request_shutdown", None)
        require(
            callback and body.get("confirm") is True and not store.closing, "请确认要退出当前服务", status=409
        )
        require("queued" not in body or type(body["queued"]) is int, "排队数量无效")
        store.shutdown(body.get("ids"), queued=body.get("queued"))
        scheduler.wake.set()

        threading.Thread(target=_wait_for_finish, args=(scheduler, callback), name="shutdown", daemon=True).start()
        return {"status": "closing"}

    @app.get(root + "/{key}")
    def detail(key: str):
        return task_detail(store, key)

    @app.get(root + "/{key}/snapshot")
    def original(key: str):
        rec = store.snapshot(key)
        info = {k: rec[k] for k in ("flow", "target", "native", "plan", "config", "sources")}
        info["engine"] = rec["identity"]["engine"]
        info["signature"] = rec["identity"]["config"]
        info["input_digest"] = rec["identity"]["data"]
        from lp_trainer.files import fingerprint

        identity = rec["identity"]
        sources = [identity.get("resume"), identity.get("adapter_sources")]
        info["initialization_digest"] = fingerprint(sources) if any(sources) else None
        resolved = identity.get("hashes", {})
        # Include the actual bytes, so two different checkpoints with the same
        # display name can never be silently treated as the same experiment.
        info["model_digest"] = (
            fingerprint([sorted(resolved.values()), identity.get("model", {}).get("revision")])
            if resolved and not identity.get("model", {}).get("missing")
            else None
        )
        return info

    @app.post(root + "/{key}/control")
    def control(key: str, body: dict):
        store.control(key, body.get("action"))
        scheduler.wake.set()
        return store.get(key)

    @app.get(root + "/{key}/events")
    def history(
        key: str,
        after: int = Query(0, ge=0, le=2**53),
        limit: int = Query(100, ge=1, le=1000),
        before: int = Query(0, ge=0, le=2**53),
        metrics: bool = False,
        compact: bool = False,
        curve: bool = False,
    ):
        seq, _ = store.cursor(key)
        rows = store.events(key, after, limit, before=before, metrics=metrics, compact=compact)
        result = {"seq": seq, "events": rows}
        if curve and metrics:
            result["events"] = measurements.curve(rows)
        elif compact and metrics and before:
            result["previous"] = measurements.earlier(store, key, rows, limit)
        return result

    @app.get(root + "/{key}/stream")
    async def live(request: Request, key: str, after: int = Query(0, ge=0, le=2**53)):
        await asyncio.to_thread(store.cursor, key)
        header = request.headers.get("last-event-id", "")
        cursor = max(after, int(header)) if header.isdecimal() and len(header) < 16 else after

        async def poll():
            last = time.monotonic()
            seen = cursor
            while not scheduler.closed.is_set() and not await request.is_disconnected():
                seq, current = await asyncio.to_thread(store.cursor, key)
                items = await asyncio.to_thread(store.events, key, seen, 200) if seq > seen else []
                if items:
                    seen = items[-1]["seq"]
                    yield f"id: {seen}\ndata: {dump(items)}\n\n"
                    last = time.monotonic()
                    continue
                if store.closing and current == "queued":
                    yield "event: closing\ndata: {}\n\n"
                    return
                if current in FINAL:
                    yield "event: done\ndata: {}\n\n"
                    return
                if time.monotonic() - last >= 10:
                    yield ": connected\n\n"
                    last = time.monotonic()
                await asyncio.sleep(0.35)

        return StreamingResponse(poll(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})
