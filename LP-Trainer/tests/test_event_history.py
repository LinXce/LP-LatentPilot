"""Exercise concurrent producers and SSE consumers without a trainer or device."""

import io
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from lp_service import history_delete
from lp_service.errors import Problem
from lp_service.event_history import read_page
from lp_service.events import collect
from lp_service.store import Store, append

try:
    from lp_service.event_stream import stream_response
except ModuleNotFoundError as exc:
    if exc.name != "fastapi":
        raise
    raise unittest.SkipTest("lp-trainer[service] only") from None


class EventHistoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.store = Store(Path(directory))
        self.key = self.store.enqueue("test", "digest", {
            "target": "train", "identity": {"engine": "test"}, "plan": {}, "flow": {"id": "workflow"},
            "config": {"output": {"name": "example"}, "runtime": {"device": "cpu"},
                       "components": {"base_model": "test", "adapter": "lora"}},
        })
        self.scheduler = SimpleNamespace(store=self.store, closed=threading.Event())
        self.request = SimpleNamespace(headers={}, is_disconnected=AsyncMock(return_value=False))

    def progress(self, count):
        with self.store.connection(True) as db:
            for step in range(1, count + 1):
                append(db, self.key, "progress", {"step": step, "loss": step / 1000})

    def line(self, kind, **fields):
        return b"[LP_EVENT] " + json.dumps(dict(v=1, run_id=self.key, event=kind, **fields)).encode() + b"\n"

    def test_many_events_publish_one_summary_and_keep_latest_progress_and_activity_distinct(self):
        actor = self.store.claim(self.key)
        self.store.begin_stage(self.key, actor, "train")
        plan = dict(total_steps=500, total_epochs=1, steps_per_epoch=500)

        def step(i):
            return self.line("progress", epoch=1, step=i, total_steps=500, total_epochs=1,
                             loss=.2, lr=.001, eta_seconds=0, it_per_sec=2)

        stream = io.BytesIO(b"".join(step(i) for i in range(1, 501)) + step(499)
                            + self.line("saving", step=500) + self.line("error", message="last"))
        statements = []
        connect = self.store.connection

        @contextmanager
        def traced(write=False):
            with connect(write) as db:
                db.set_trace_callback(statements.append)
                yield db

        with patch.object(self.store, "connection", side_effect=traced):
            self.assertEqual(collect(self.store, self.key, actor, "train", plan, stream, finished=True), "last")
        self.assertEqual(sum(q.startswith("UPDATE runs SET") for q in statements), 1)
        run = self.store.get(self.key)
        self.assertEqual(run["progress"]["step"], 500)
        self.assertEqual(run["activity"]["event"], "saving")
        self.assertEqual(run["seq"], 505)
        self.assertEqual([e["step"] for e in self.store.events(self.key, metrics=True, limit=1000)],
                         list(range(1, 501)))
        collect(self.store, self.key, actor, "train", plan, io.BytesIO(step(500)))
        self.assertEqual(self.store.get(self.key), run)

    def test_write_failure_rolls_back_events_position_and_disk_pause_together(self):
        actor = self.store.claim(self.key)
        self.store.begin_stage(self.key, actor, "train")
        start = self.store.get(self.key)
        with self.store.connection(True) as db:
            db.execute("""CREATE TRIGGER fail_before_summary BEFORE UPDATE OF seq ON runs
                          BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
        stream = io.BytesIO(self.line("warning", code="disk_guard") + self.line("saving", step=1))
        with self.assertRaisesRegex(sqlite3.IntegrityError, "interrupted"):
            collect(self.store, self.key, actor, "train", {}, stream)
        self.assertEqual(self.store.get(self.key), start)
        self.assertEqual(len(self.store.events(self.key)), start["seq"])
        with self.store.connection(True) as db:
            self.assertFalse(self.store.paused(db))
            self.assertIsNone(db.execute("SELECT 1 FROM positions").fetchone())
            db.execute("DROP TRIGGER fail_before_summary")
        stream.seek(0)
        collect(self.store, self.key, actor, "train", {}, stream)
        with self.store.connection() as db:
            self.assertTrue(self.store.paused(db))
            self.assertEqual(db.execute("SELECT position FROM positions").fetchone()[0], stream.tell())
        self.assertEqual(self.store.get(self.key)["seq"], start["seq"] + 2)

    def test_byte_limit_partial_lines_and_recovery_preserve_order_and_last_error(self):
        actor = self.store.claim(self.key)
        first = self.line("stage", stage="cache-latents")
        second = self.line("cache", completed=1, total=2)
        stream = io.BytesIO(first + second[:-1])
        collect(self.store, self.key, actor, "cache-latents", {}, stream)
        self.assertEqual(stream.tell(), len(first))
        self.assertEqual(self.store.get(self.key)["stage"], "cache-latents")
        stream.write(second + self.line("error", message="one") + self.line("error", message="two")
                     + self.line("cache", completed=2, total=2))
        stream.seek(len(first))
        with patch("lp_service.events.MAX_BATCH_BYTES", 1):
            error = collect(self.store, self.key, actor, "cache-latents", {}, stream, finished=True)
        self.assertEqual(error, "two")
        events = self.store.events(self.key)
        self.assertEqual([e["completed"] for e in events if e["event"] == "cache"], [1, 2])
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))

    def test_writer_between_cursor_and_rows_is_visible_only_on_the_next_read(self):
        self.progress(3)
        connect = self.store.connection
        writes = []

        def trace(sql):
            if "FROM events" in sql and not writes:
                with connect(True) as writer:
                    append(writer, self.key, "progress", {"step": 4, "loss": .004})
                writes.append(4)

        @contextmanager
        def traced():
            with connect() as db:
                db.set_trace_callback(trace)
                yield db

        with patch.object(self.store, "connection", side_effect=traced) as opened:
            body = read_page(self.store, self.key, limit=2, before=100, metrics=True, compact=True).body
            opened.assert_called_once()
        self.assertEqual(writes, [4])
        self.assertEqual([e["step"] for e in body["events"]], [2, 3])
        self.assertEqual(body["seq"], body["events"][-1]["seq"])
        self.assertEqual(body["previous"], {})
        next_page = read_page(self.store, self.key, after=body["seq"]).body
        self.assertEqual([e["step"] for e in next_page["events"]], [4])

    async def test_replay_honours_both_cursors_and_drains_final_pages_once(self):
        self.progress(407)
        self.store.control(self.key, "cancel")
        for header, after, start in (("6", 3, 6), ("2", 6, 6), ("ignored", 6, 6)):
            self.request.headers["last-event-id"] = header
            with patch.object(self.store, "connection", wraps=self.store.connection) as opens:
                response = await stream_response(self.request, self.scheduler, self.key, after)
                frames = [s async for s in response.body_iterator]
                self.assertEqual(opens.call_count, 3)
            self.assertEqual(frames[-1], "event: done\ndata: {}\n\n")
            received = []
            for frame in frames[:-1]:
                cursor, data = frame.strip().splitlines()
                items = json.loads(data.removeprefix("data: "))
                received.extend(item["seq"] for item in items)
                self.assertEqual(cursor, f"id: {received[-1]}")
            self.assertEqual(received, list(range(start + 1, 410)))
            self.assertEqual(items[-1]["status"], "canceled")

    async def test_deletion_during_replay_finishes_open_stream_and_new_connection_gets_404(self):
        self.progress(220)
        self.store.control(self.key, "cancel")
        response = await stream_response(self.request, self.scheduler, self.key, 0)
        self.assertTrue((await anext(response.body_iterator)).startswith("id: 200\n"))
        selection = {"ids": [self.key]}
        confirm = history_delete.preview(self.store, selection)["digest"]
        history_delete.remove(self.store, {"selection": selection, "confirm": confirm})
        self.assertEqual([s async for s in response.body_iterator], ["event: done\ndata: {}\n\n"])
        with self.assertRaises(Problem) as error:
            await stream_response(self.request, self.scheduler, self.key, 0)
        self.assertEqual(error.exception.status, 404)

    async def test_closing_queued_job_and_disconnected_client_do_not_poll(self):
        self.store.closing = True
        response = await stream_response(self.request, self.scheduler, self.key, 1)
        self.assertEqual([s async for s in response.body_iterator], ["event: closing\ndata: {}\n\n"])
        self.request.is_disconnected.return_value = True
        response = await stream_response(self.request, self.scheduler, self.key, 0)
        self.assertEqual([s async for s in response.body_iterator], [])
