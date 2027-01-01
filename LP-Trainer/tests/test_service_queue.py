import copy
import io
import json
import sqlite3
import tempfile
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

try:
    from lp_service.checks import Checks
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None

from lp_service.documents import publish_documents, verify_documents
from lp_service.errors import Problem
from lp_service.events import collect
from lp_service.monitor import summary
from lp_service.native import import_native
from lp_service.resources import Roots
from lp_service.runs import _wait_for_finish
from lp_service.scheduler import Scheduler
from lp_service.store import Store
from lp_service.submission import allocate, submit, submit_batch, verify_config
from lp_trainer.files import UserError
from tests.fixtures import tiny_pipeline


class QueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.p = p = Path(temp.name).resolve()
        cls.native = tiny_pipeline(p).read_text(encoding="utf8")
        (p / "runs").mkdir()

    def setUp(self):
        p = self.p
        self.home = p / uuid.uuid4().hex
        self.roots = Roots(
            self.home, [("data", p / "data"), ("output", p / "runs"), ("imports", p), ("models", p / "model")]
        )
        self.store = Store(self.home)
        self.inspector = Checks(self.roots)
        self.addCleanup(self.inspector.close)
        flow = import_native(self.roots, self.native, self.roots.reference(p, ["imports"]))
        self.body = {"flow": flow, "request_id": uuid.uuid4().hex, "target": "train"}
        cid = self.inspector.begin(self.body)["id"]
        self.body["check_id"] = cid
        deadline = time.monotonic() + 15
        while self.inspector.get(cid)["view"]["state"] == "checking":
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        self.assertEqual(self.inspector.get(cid)["view"]["state"], "ready")

    def add(self, body=None):
        return submit(self.store, self.inspector, body or self.body)

    def make_batch(self, *names):
        ids = []
        for name in names:
            flow = copy.deepcopy(self.body["flow"])
            out = next(n for n in flow["nodes"] if n["kind"] == "output")
            out["params"]["output.name"] = name
            cid = self.inspector.begin(dict(flow=flow, target="train", batch=True))["id"]
            deadline = time.monotonic() + 15
            while self.inspector.get(cid)["view"]["state"] == "checking":
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.01)
            rec = self.inspector.get(cid)
            self.assertEqual(rec["view"]["state"], "ready", rec["view"].get("error"))
            self.assertNotIn("batch_flow", rec["view"])
            out["params"]["output.name"] = "later edit"
            ids.append(cid)
        return dict(request_id=self.body["request_id"], checks=ids)

    def test_timeline_matches_train_and_read_only_preview(self):
        view = self.inspector.get(self.body["check_id"])["view"]
        flow = copy.deepcopy(self.body["flow"])
        flow["nodes"].append(dict(id="preview_plan", kind="plan_preview", version=1, params={}))
        flow["edges"].append(dict(source="train", target="preview_plan", out="metrics", port="metrics"))
        key = self.inspector.begin(dict(flow=flow, scope="plan_preview", target="preview_plan"))["id"]
        deadline = time.monotonic() + 15
        while self.inspector.get(key)["view"]["state"] == "checking":
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        result = self.inspector.get(key)["view"]
        self.assertEqual(result["state"], "ready", result.get("error"))
        self.assertEqual(result["timeline"], view["timeline"])
        self.assertEqual(result["timeline"]["end"], view["plan"]["total_steps"])
        self.assertEqual(self.store.page()["total"], 0)

    def test_batch_atomic_insert_retry_and_restart(self):
        body = self.make_batch("blue", "red")
        with self.store.connection(True) as db:
            db.execute("CREATE TRIGGER fail_second BEFORE INSERT ON runs WHEN NEW.name='red' "
                       "BEGIN SELECT RAISE(ABORT,'injected'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            submit_batch(self.store, self.inspector, body)
        self.assertEqual(self.store.active_count(), 0)
        with self.store.connection(True) as db:
            db.execute("DROP TRIGGER fail_second")
            for table in ("submissions", "events"):
                self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
        with self.store.idle_operation("迁移"):
            with self.assertRaises(Problem):
                submit_batch(self.store, self.inspector, body)
        self.store.pause(True)
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda _: submit_batch(self.store, self.inspector, body), range(3)))
        self.assertEqual(results, [results[0]] * 3)
        keys = results[0]
        self.assertEqual(self.store.active_count(), 2)
        self.assertEqual([self.store.snapshot(k)["config"]["output"]["name"] for k in keys], ["blue", "red"])
        self.assertIsNone(self.store.schedule())
        self.store.pause(False)
        self.assertEqual(self.store.schedule()["id"], keys[0])
        self.inspector.records.clear()
        self.assertEqual(submit_batch(Store(self.home), self.inspector, body), keys)
        with self.assertRaisesRegex(Problem, "不能更改"):
            submit_batch(self.store, self.inspector, body | {"checks": body["checks"][::-1]})
        with self.assertRaisesRegex(Problem, "不能更改"):
            self.add()

    def test_batch_no_partial_admission(self):
        invalid = self.make_batch("Aa", "aa")
        with self.assertRaisesRegex(Problem, "各不相同"):
            submit_batch(self.store, self.inspector, invalid)
        body = self.make_batch("green", "red")
        ids = body["checks"]
        for checks in ([], ids[:1], ids * 2, ids + [self.body["check_id"]], ids + [None],
                       [uuid.uuid4().hex for _ in range(17)]):
            with self.assertRaises(Problem):
                submit_batch(self.store, self.inspector, body | {"checks": checks})
        self.inspector.records[ids[1]]["expires"] = 0
        with self.assertRaisesRegex(Problem, "第 2 项"):
            submit_batch(self.store, self.inspector, body)
        self.assertEqual(self.store.active_count(), 0)
        self.add()
        with self.assertRaisesRegex(Problem, "不能更改"):
            submit_batch(self.store, self.inspector, body)

    def test_reuse_obeys_queue_head_pause_cancel_and_snapshot(self):
        from lp_service.train_lane import following, reuse_key
        from lp_trainer.files import exclusive_lock

        store = self.store
        key = self.add()
        store.claim(key)
        record = store.snapshot(key)
        second = self.add({**self.body, "request_id": uuid.uuid4().hex})
        self.assertIsNone(following(store, record))
        with exclusive_lock(self.home / "service.lock"):
            self.assertEqual(following(store, record), second)
            store.pause(True)
            self.assertIsNone(following(store, record))
            store.pause(False)
            for field, value in (("reuse_base", False), ("low_vram", True)):
                modified = copy.deepcopy(record)
                modified["config"]["runtime"][field] = value
                self.assertIsNone(reuse_key(modified))
            modified = copy.deepcopy(record)
            modified["config"]["training"]["precision"] = "different"
            self.assertIsNone(following(store, modified))
            modified = copy.deepcopy(record)
            modified["identity"]["hashes"]["new"] = "different"
            self.assertIsNone(following(store, modified))
            store.control(second, "cancel")
            self.assertIsNone(following(store, record))

    def test_interactive_commands_only_apply_once_at_update_boundaries(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from lp_service.live import Boundary
        from lp_service.live import submit as control

        key = self.add()
        store = self.store
        pause = {"action": "pause", "revision": 0}
        with self.assertRaises(Problem):
            control(store, key, pause)
        actor = store.claim(key)
        self.assertTrue(store.begin_stage(key, actor, "train"))
        for invalid in ({"action": "continue"}, {"action": "stop_at", "step": True},
                        {"action": "sample", "prompt": 1}, {"action": "save", "revision": False}):
            with self.assertRaises(Problem):
                control(store, key, {"revision": 0, **invalid})
        control(store, key, {"action": "save", "revision": 0})
        with self.assertRaises(Problem):
            control(store, key, {"action": "save", "revision": 1})
        saved, sample = Mock(), Mock(side_effect=RuntimeError("bad preview"))
        run = SimpleNamespace(stopping=lambda: False)
        with store.connection() as db:
            boundary = Boundary(store, key, actor, db)
            boundary(run, 1, saved, sample)
            boundary(run, 1, saved, sample)
            saved.assert_called_once_with()
            with self.assertRaises(Problem):
                control(store, key, pause)
            control(store, key, {"action": "sample", "prompt": "blue", "revision": 2})
            boundary(run, 1, saved, sample)
            self.assertIn("bad preview", store.get(key)["live"]["message"])
            with self.assertRaises(Problem):
                control(store, key, {"action": "stop_at", "step": 1, "revision": 4})
            saved.side_effect = OSError("disk full")
            control(store, key, {"action": "save", "revision": 4})
            boundary(run, 1, saved, sample)
            self.assertIn("disk full", store.get(key)["live"]["message"])
            control(store, key, {"action": "park", "revision": 6})
            self.assertTrue(store.page()["paused"])
            self.assertEqual(store.get(key)["status"], "stopping")

    def test_live_retry_only_on_busy_and_stop_safely_on_permanent_failure(self):
        from lp_service.live import Boundary

        db, run = Mock(), Mock(interrupted=False)
        run.stopping.side_effect = lambda: run.interrupted
        busy = sqlite3.OperationalError("database is locked")
        busy.sqlite_errorcode = sqlite3.SQLITE_BUSY | 512
        db.execute.side_effect = [busy, sqlite3.OperationalError("no such table")]
        Boundary(None, "job", None, db)(run, 2, Mock(), Mock())
        self.assertTrue(run.interrupted)
        self.assertEqual(db.execute.call_count, 2)
        run.emit.assert_called_once()

    def test_concurrent_retries_response_loss_and_expiry(self):
        with ThreadPoolExecutor(6) as pool:
            keys = set(pool.map(self.add, [self.body] * 13))
        self.assertEqual(len(keys), 1)
        self.inspector.records.clear()
        self.store = Store(self.home)
        self.assertIn(self.add(), keys)
        self.assertEqual(self.store.page()["total"], 1)
        with self.assertRaisesRegex(Problem, "同一提交编号"):
            self.add({**self.body, "target": "other"})
        with self.assertRaisesRegex(Problem, "过期"):
            self.add({**self.body, "request_id": uuid.uuid4().hex})

    def test_light_view_matches_dispatch_and_never_returns_event_or_model_details(self):
        first = self.add()
        second = self.add({**self.body, "request_id": uuid.uuid4().hex})
        s = self.store
        s.pause(True)
        self.assertEqual(summary(s, counts=True), {
            "active": 2, "queued": 2, "paused": True, "closing": False,
        })
        s.pause(False)
        actor = s.claim(first)
        self.assertTrue(s.begin_stage(first, actor, "train"))
        point = {"step": 3, "epoch": 2, "loss": 0.017, "it_per_sec": 1.1, "eta_seconds": 1}
        with s.connection(True) as db:
            db.execute("UPDATE runs SET progress=?, activity=? WHERE id=?", (
                json.dumps({**point, "gradients": {"layers": ["private"]}}),
                json.dumps({"event": "sample_progress", "iteration": 1, "iterations": 4,
                            "file": "private", "message": "private"}), first,
            ))
        item = summary(s)
        self.assertEqual((item["active"], item["queued"]), (2, 1))
        row = item["run"]
        self.assertEqual(row["status"], "running")
        self.assertEqual(row["progress"], point)
        self.assertEqual(row["activity"], {"event": "sample_progress", "iteration": 1, "iterations": 4})
        self.assertEqual(row["plan"], {"total_epochs": 2, "total_steps": 4})
        self.assertFalse(set(row) & {"directory", "id", "error", "result", "workflow", "device"})
        self.assertNotIn("private", json.dumps(item))
        workflow = s.get(first)["workflow"]
        compact = summary(s, counts=True, workflow=workflow)
        self.assertNotIn("run", compact)
        self.assertEqual([x["id"] for x in compact["recent"]], [second, first])
        self.assertEqual(set(compact["recent"][0]), {"id", "workflow", "target", "name", "status"})
        self.assertEqual(summary(s, counts=True, workflow="absent")["recent"], [])
        self.assertNotIn("run", summary(s, counts=True))
        s.verifying(first, actor)
        self.assertEqual(summary(s)["run"]["status"], "verifying")
        s.finish(first, actor, "succeeded")
        self.assertEqual(summary(s)["run"]["status"], "queued")
        s.control(second, "cancel")
        self.assertEqual(summary(s)["run"]["status"], "canceled")
        self.assertEqual(summary(s)["active"], 0)

    def test_deferred_plan_event_matches_v1_and_preserves_initial_snapshot(self):
        sample = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["deferred_plan"]
        initial = self.add()
        source = self.store.snapshot(initial)
        self.store.control(initial, "cancel")
        source.update(plan=sample["pending"], approved=True)
        key = self.store.enqueue("deferred-plan", "digest", source)
        actor = self.store.claim(key)
        self.store.begin_stage(key, actor, "prepare")
        change = sample["confirmed"]
        plan = change["plan"]
        for malformed, start in (({**plan, "total_epochs": 4}, 2), (plan, 6)):
            with self.assertRaises(Problem):
                self.store.confirm_plan(key, actor, malformed, start)
            self.assertEqual(self.store.get(key)["plan"], sample["pending"])
        self.store.confirm_plan(key, actor, plan, change["start_step"])
        event = self.store.events(key)[-1]
        self.assertEqual({k: v for k, v in event.items() if k not in ("time", "seq")}, change)
        self.assertEqual(self.store.snapshot(key)["plan"], sample["pending"])
        self.assertEqual(self.store.get(key)["start_step"], 2)
        self.assertEqual(summary(self.store)["run"]["plan"]["total_steps"], 6)

    def test_changed_plan_and_snapshot_separation(self):
        first = self.add()
        changed = copy.deepcopy(self.body)
        changed["request_id"] = uuid.uuid4().hex
        changed["flow"]["nodes"][0]["x"] = 70
        second = self.add(changed)
        self.assertNotEqual(first, second)
        self.assertNotEqual(self.store.snapshot(first)["flow"], self.store.snapshot(second)["flow"])
        changed["request_id"] = uuid.uuid4().hex
        next(n for n in changed["flow"]["nodes"] if n["kind"] == "train")["params"]["training.max_steps"] = 13
        with self.assertRaisesRegex(Problem, "生效配置已改变"):
            self.add(changed)

    def test_loading_activity_in_a_reopened_store_does_not_advance_training(self):
        key = self.add()
        actor = self.store.claim(key)
        self.store.begin_stage(key, actor, "train")
        before = self.store.get(key)
        stream = io.BytesIO()
        for n in (0, 32, 999):
            row = dict(v=1, run_id=key, event="model_loading", completed=n, total=252)
            stream.write(("[LP_EVENT] " + json.dumps(row) + "\n").encode())
        stream.seek(0)
        collect(self.store, key, actor, "train", before["plan"], stream, finished=True)
        store = Store(self.home)
        after = store.get(key)
        self.assertEqual(after["activity"]["event"], "model_loading")
        self.assertEqual(after["activity"]["completed"], 32)
        self.assertEqual(after["progress"], before["progress"])
        self.assertEqual(after["plan"], before["plan"])
        self.assertEqual([e["completed"] for e in store.events(key) if e["event"] == "model_loading"], [0, 32])

    def test_disk_guard_pauses_queue_even_if_last_write_fails(self):
        first = self.add()
        second = self.add({**self.body, "request_id": uuid.uuid4().hex})
        actor = self.store.claim(first)
        self.store.begin_stage(first, actor, "train")
        warning = dict(v=1, run_id=first, event="warning", code="disk_guard", free_bytes=512)
        stream = io.BytesIO(("[LP_EVENT] " + json.dumps(warning) + "\n").encode())
        collect(self.store, first, actor, "train", self.store.get(first)["plan"], stream, finished=True)
        self.store.finish(first, actor, "failed", "磁盘已满")
        self.assertIsNone(Store(self.home).claim(second))
        self.assertEqual(self.store.state(second), "queued")
        self.store.pause(False)
        self.assertIsNotNone(self.store.claim(second))

    def test_pause_cancel_and_stale_stop(self):
        s = self.store
        a = self.add()
        b = self.add({**self.body, "request_id": uuid.uuid4().hex})
        s.pause(True)
        self.assertIsNone(Store(self.home).claim(a))
        s.pause(False)
        self.assertIsNone(s.claim(b))
        actor = s.claim(a)
        self.assertIsNotNone(actor)
        with self.assertRaises(Problem):
            s.control(a, "cancel")
        s.control(a, "stop")
        self.assertFalse(s.begin_stage(a, actor, "train"))
        s.finish(a, actor, "stopped")
        self.assertIsNotNone(s.claim(b))
        s.control(a, "stop")
        self.assertEqual(s.state(b), "starting")
        with self.assertRaises(Problem):
            s.finish(b, actor, "succeeded")

    def test_tamper_actual_config_and_missing_receipt_not_success(self):
        key = self.add()
        data = self.store.snapshot(key)
        job = self.home / "jobs" / key
        job.mkdir()
        directory = allocate(self.store, key, data)
        verify_config(self.store, key, data, directory)
        path = job / "config.toml"
        path.write_text(
            path.read_text(encoding="utf8").replace("max_steps = 4", "max_steps = 19"), encoding="utf8"
        )
        with self.assertRaisesRegex(Problem, "启动配置"):
            verify_config(self.store, key, data, directory)
        with self.store.connection(True) as db:
            db.execute("UPDATE submissions SET data='{}' WHERE id=?", (key,))
        with self.assertRaisesRegex(Problem, "损坏"):
            self.store.snapshot(key)

    def test_run_documents_are_frozen_replayable_and_do_not_overwrite(self):
        from types import SimpleNamespace

        key = self.add()
        original = copy.deepcopy(self.body["flow"])
        self.body["flow"]["name"] = "编辑中的下一版"
        saved = Store(self.home).snapshot(key)
        self.assertEqual(saved["flow"], original)
        (self.home / "jobs" / key).mkdir()
        folder = allocate(self.store, key, saved)
        self.assertEqual(list(folder.iterdir()), [])  # Engine still owns the empty-directory check.
        run = SimpleNamespace(run_id=key, directory=folder)
        with self.assertRaisesRegex(Problem, "不匹配"):
            publish_documents(run, "wrong", folder, saved)
        params, flow = folder / "config.toml", folder / "workflow.lpflow.json"
        params.write_text("existing", encoding="utf8")
        with self.assertRaisesRegex(UserError, "拒绝覆盖"):
            publish_documents(run, key, folder, saved)
        self.assertFalse(flow.exists())
        self.assertEqual(params.read_text(encoding="utf8"), "existing")
        params.unlink()
        publish_documents(run, key, folder, saved)
        self.assertEqual(json.loads(flow.read_bytes()), original)
        self.assertEqual(params.read_bytes(), saved["native"].encode("utf8"))
        imported = import_native(self.roots, saved["native"], self.roots.reference(self.p, ["imports"]))
        self.assertTrue(any(n["kind"] == "output" for n in imported["nodes"]))
        report = {"issues": [], "integrity": "verified"}
        verify_documents(folder, saved, report)
        self.assertEqual(set(report["documents"]), {params.name, flow.name})
        self.assertFalse(report["issues"])
        with self.assertRaisesRegex(UserError, "拒绝覆盖"):
            publish_documents(run, key, folder, saved)
        flow.write_bytes(b"{}")
        params.unlink()
        verify_documents(folder, saved, report)
        self.assertEqual(report["integrity"], "failed")
        self.assertEqual(len(report["issues"]), 2)
        self.assertFalse(report["documents"])
        saved.pop("documents")
        old_report = {}
        verify_documents(folder, saved, old_report)
        self.assertEqual(old_report, {})

    def test_rollback_and_process_creation_failure(self):
        s = self.store
        with (
            patch("lp_service.store.append", side_effect=OSError(28, "no space")),
            self.assertRaises(OSError),
        ):
            self.add()
        self.assertEqual(s.page()["total"], 0)
        key = self.add()
        with (
            patch("lp_service.scheduler.occupied", return_value=False),
            patch("lp_service.scheduler.spawn", side_effect=OSError("No worker")),
        ):
            Scheduler(s).tick()
        self.assertEqual(s.get(key)["status"], "failed")

    def test_live_owner_and_dead_recovery(self):
        s = self.store
        key = self.add()
        s.claim(key)
        with s.connection(True) as db:
            db.execute("UPDATE runs SET updated=1 WHERE id=?", (key,))
        with patch("lp_service.scheduler.lock_held", return_value=True):
            Scheduler(s).tick()
        self.assertEqual(s.state(key), "starting")
        with patch("lp_service.scheduler.occupied", return_value=False):
            Scheduler(s).tick()
        self.assertEqual(s.state(key), "interrupted")

    def test_independent_metric_windows_keep_sparse_measurements_and_lazy_details(self):
        from lp_service.event_history import read_page
        from lp_service.store import append, dump
        key = self.add()
        report = dict(layers=[dict(layer=i, grad=.015, weight=.03, change=.00001) for i in range(42)],
                      channels=[])
        with self.store.connection(True) as db:
            for step in range(1, 2401):
                data = dict(step=step, loss=.3)
                if step in (1, 602, 1078, 1955):
                    data.update(gradients=report)
                if step in (32, 800, 920):
                    data.update(validation_loss=.245)
                append(db, key, "progress", data)
        before = self.store.get(key)["seq"] + 1
        for limit in (2, 1000):
            body = read_page(self.store, key, limit=limit, before=before, metrics=True, compact=True).body
            page = body["events"]
            self.assertNotIn('"gradients":', dump(page))
            extra = body["previous"]
            self.assertEqual([r["step"] for r in extra["validation"]], [32, 800, 920][-limit:])
            marks = extra["gradients"] + [p for p in page if "gradient_layers" in p]
            self.assertEqual([r["step"] for r in marks], [1, 602, 1078, 1955][-limit:])
            for mark in marks:
                self.assertEqual(mark["gradient_layers"], 42)
                full, = self.store.events(key, limit=1, before=mark["seq"]+1)
                self.assertEqual(full["step"], mark["step"])
                self.assertEqual(full["gradients"], report)
        body = read_page(self.store, key, limit=3, before=1000, metrics=True, compact=True).body
        older, earlier_rows = body["events"], body["previous"]
        self.assertEqual([r["step"] for r in earlier_rows["gradients"]], [1, 602])
        self.assertNotIn("gradients", older[0])

    def test_curve_events_use_recorded_steps_with_independent_cursors(self):
        from lp_service.event_history import read_page
        from lp_service.measurements import markers
        from lp_service.store import append, dump
        key = self.add()
        with self.store.connection(True) as db:
            append(db, key, "activation_policy", {"message": "setup"})
            append(db, key, "sample", dict(step=0, index=0, path="private"))
            for step in range(1, 1100):
                append(db, key, "progress", dict(step=step, loss=.2))
            append(db, key, "progress", dict(step=1100, loss=.2, validation_loss=.3, gradients={"layers":[]},
                                             allocated_mib=12.5, reserved_mib=22))
            append(db, key, "saving", dict(step=1100))
            append(db, key, "checkpoint", dict(step=1100, purpose="stop", path="private"))
            append(db, key, "export", dict(step=1100, ema=True, path="private"))
            append(db, key, "live", {"live": dict(step=1100, pending="", other="private"), "message":"pause"})
            append(db, key, "residency", dict(step=1100, message="shift"))
        through = self.store.get(key)["seq"] + 1

        def marks(after, before, limit):
            return read_page(self.store, key, after, limit, before=before, markers=True).body["events"]

        first = marks(0, 0, 3)
        last = marks(first[-1]["seq"], through, 10)
        self.assertEqual([r["event"] for r in first + last],
                         ["activation_policy", "sample", "progress", "checkpoint", "export", "live", "residency"])
        self.assertEqual(last, marks(0, through, 4))
        self.assertEqual(first, marks(0, last[0]["seq"], 10))
        self.assertEqual(first[1]["step"], 0)
        self.assertEqual(first[-1]["validation_loss"], .3)
        self.assertEqual(last[0]["purpose"], "stop")
        self.assertEqual(last[-1]["message"], "shift")
        with self.store.connection() as db:
            self.assertEqual(markers(db, "other", 0, through, 10), [])
        self.assertNotIn("private", dump(first + last))
        self.assertNotIn("gradients", dump(first + last))
        point, = read_page(self.store, key, metrics=True, before=through, limit=1, curve=True).body["events"]
        self.assertEqual((point["allocated_mib"], point["reserved_mib"]), (12.5, 22))
        self.assertNotIn("gradients", point)

    def test_comparison_history_scopes_before_paginating(self):
        key = self.add()
        row = self.store.get(key)
        self.assertEqual(self.store.page(workflow="different")["total"], 0)
        self.assertEqual(self.store.page(workflow=row["workflow"], target="other")["total"], 0)
        result = self.store.page(limit=1, offset=1, workflow=row["workflow"], target=row["target"])
        self.assertEqual((result["total"], result["runs"]), (1, []))
        self.assertEqual(self.store.page(workflow=row["workflow"], target=row["target"])["runs"][0]["id"], key)

    def test_sampling_picker_omits_busy_jobs_before_paginating_and_excludes_heavy_columns(self):
        first, second, canceled, live = [self.add({**self.body, "request_id": uuid.uuid4().hex})
                                         for _ in range(4)]
        with self.store.connection(True) as db:
            for key, state in [(first, "stopped"), (second, "succeeded"), (canceled, "canceled")]:
                db.execute("UPDATE runs SET status=? WHERE id=?", (state, key))
        normal = self.store.page()
        self.assertEqual((normal["total"], normal["active"], normal["runs"][0]["id"]), (4, 1, live))
        self.assertIn("plan", normal["runs"][0])
        for i, key in enumerate([second, first]):
            short = self.store.page(sampling=True, limit=1, offset=i)
            self.assertEqual((short["total"], short["active"], short["runs"][0]["id"]), (2, 1, key))
            self.assertEqual(set(short["runs"][0]),
                             {"id", "name", "adapter", "base_model", "created", "status", "directory"})
        self.assertFalse(self.store.page(sampling=True, offset=2)["runs"])
        self.assertEqual(self.store.page(), normal)

    def test_legacy_run_totals_include_older_pages_and_exclude_missing_steps(self):
        from lp_service.measurements import legacy_totals
        from lp_service.store import append

        key = self.add()
        read = legacy_totals(self.store)
        with self.store.connection(write=True) as db:
            for i in range(1001):
                append(db, key, "progress", dict(step=i+41, loss=float(i == 0), update_seconds=2.))
            append(db, key, "validation", dict(step=1041, loss=77.))
        seq = self.store.get(key)["seq"]
        self.assertEqual(read(key, seq, 40, 1041), {"average_loss": 1/1001, "total_update_seconds": 2002.})
        self.assertEqual(read(key, seq, 0, 1041), {})
        self.assertEqual(read(key, seq - 2, 40, 1041), {})
        self.assertEqual(read(key, seq, 40, 1041)["total_update_seconds"], 2002.)
        self.assertEqual(read.cache_info().hits, 1)

    def test_performance_reconnect_is_bounded_to_the_task_and_snapshot_cursor(self):
        from lp_service.measurements import performance
        from lp_service.store import append

        key = self.add()
        store = self.store
        self.assertEqual(performance(store, key, store.get(key)["seq"]), [])
        with store.connection(write=True) as db:
            append(db, key, "training", {"kernel_profile": True, "setup_seconds": 2, "extra": [1]})
            for i in range(12):
                append(db, key, "kernel_profile", {"updates": i + 1, "clock": "cpu"})
                for kind in ("activation_policy", "residency"):
                    append(db, key, kind, {"message": str(i)})
                append(db, key, "progress", {"step": i + 1})
        seq = store.get(key)["seq"]
        with store.connection(write=True) as db:
            append(db, key, "kernel_profile", {"updates": 32, "clock": "cpu"})
        window = performance(store, key, seq)
        self.assertEqual(len(window), 18)
        self.assertEqual([e["seq"] for e in window], sorted(e["seq"] for e in window))
        self.assertEqual(window[0]["setup_seconds"], 2)
        self.assertTrue(window[0]["kernel_profile"])
        self.assertNotIn("extra", window[0])
        self.assertEqual([e["updates"] for e in window if e["event"] == "kernel_profile"], [12])
        for kind in ("activation_policy", "residency"):
            self.assertEqual([e["message"] for e in window if e["event"] == kind], list(map(str, range(4, 12))))
        self.assertEqual(performance(store, "other", seq), [])
        self.assertEqual(performance(store, key, seq + 1)[-1]["updates"], 32)

    def test_progress_cursor_is_durable_and_checked(self):
        key = self.add()
        s = self.store
        actor = s.claim(key)
        s.begin_stage(key, actor, "train")
        valid = dict(
            run_id=key,
            event="progress",
            step=1,
            epoch=1,
            total_epochs=2,
            total_steps=4,
            loss=0.1,
            lr=0.02,
            it_per_sec=5,
            eta_seconds=9,
            v=1,
        )

        def line(**kwargs):
            return ("[LP_EVENT] " + json.dumps({**valid, **kwargs}) + "\n").encode()

        buffer = io.BytesIO(
            b"unparsed\n"
            + line()
            + line()
            + line(run_id="other")
            + line(step=2, loss=float("inf"))
            + line(step=3, epoch=1)
            + line(step=2, stage="cache-text")
            + line(step=2, gradients={"layers": [123], "channels": []})
            + line(step=2, validation_loss=0.1, validation_examples=-1)
            + line(step=2, grad_norm=float("inf"))
            + line(step=2, average_loss="0.4")
            + line(step=2, total_update_seconds=-1)
            + line(step=2, elapsed_seconds=False)
            + line(step=2, token="secret", grad_norm=1.5, average_loss=0.1,
                   total_update_seconds=0.4, elapsed_seconds=3)
            + line(event="sample_progress", iteration=999)
        )
        collect(s, key, actor, "train", s.get(key)["plan"], buffer, finished=True)
        rows = s.events(key)
        self.assertNotIn("secret", str(rows))
        self.assertEqual(s.get(key)["progress"]["step"], 2)
        self.assertEqual(s.get(key)["progress"]["grad_norm"], 1.5)
        self.assertEqual(s.get(key)["progress"]["average_loss"], 0.1)
        self.assertEqual(s.get(key)["progress"]["total_update_seconds"], 0.4)
        self.assertEqual(s.get(key)["progress"]["elapsed_seconds"], 3)
        self.assertEqual([e["step"] for e in s.events(key, metrics=True)], [1, 2])
        self.assertEqual(rows[2:], s.events(key, after=2))
        self.assertEqual(rows[1:3], s.events(key, before=4, limit=2))
        self.assertEqual(rows[-1]["seq"], s.get(key)["seq"])

    def test_unavailable_job_directory_fails_only_its_queued_run(self):
        first = self.add()
        second = self.add({**self.body, "request_id": uuid.uuid4().hex})
        with (patch("lp_service.scheduler.occupied", return_value=False),
              patch("lp_service.scheduler.job", side_effect=UserError("任务目录不可用")),
              patch("lp_service.scheduler.spawn") as spawn):
            Scheduler(self.store).tick()
        spawn.assert_not_called()
        self.assertEqual(self.store.state(first), "failed")
        self.assertIn("任务目录不可用", self.store.get(first)["error"])
        self.assertEqual(self.store.schedule()["id"], second)

    def test_failed_shutdown_commit_reopens_queue_without_changing_workers(self):
        store = self.store
        first = self.add()
        store.claim(first)
        second = self.add({**self.body, "request_id": uuid.uuid4().hex})
        connect = store.connection

        @contextmanager
        def failed_commit(write):
            with connect(write) as db:
                yield db
                raise sqlite3.OperationalError("test rollback")

        with patch.object(store, "connection", failed_commit), self.assertRaises(sqlite3.OperationalError):
            store.shutdown([first, second])
        self.assertFalse(store.closing)
        self.assertFalse(store.page()["paused"])
        self.assertEqual(store.state(first), "starting")
        self.assertEqual(store.state(second), "queued")
        third = self.add({**self.body, "request_id": uuid.uuid4().hex})
        store.shutdown([first, second, third])
        with self.assertRaises(Problem):
            store.shutdown([first, second, third])
        self.assertTrue(store.closing)
        self.assertEqual(store.state(first), "stopping")
        self.assertTrue(store.page()["paused"])

    def test_exit_checks_the_exact_background_operation_even_when_the_name_is_unchanged(self):
        store = self.store
        for name in ("创建量化副本", "生图采样", "本机测速"):
            with store.idle_operation(name, confirm_exit=True):
                page = store.page(active=True)
                self.assertEqual((page["total"], page["active"], page["runs"]), (0, 0, []))
                previous = page["operation"]
                self.assertEqual(previous["name"], name)
                self.assertEqual(len(previous["id"]), 32)
                self.assertNotIn("operation", store.page(history=True))
                with self.assertRaises(Problem):
                    store.shutdown([], queued=0)
                self.assertFalse(store.closing)
            self.assertNotIn("operation", store.page(active=True))
            with store.idle_operation(name, confirm_exit=True):
                self.assertNotEqual(store.exit_operation["id"], previous["id"])
                with self.assertRaises(Problem):
                    store.shutdown([], queued=0, operation_id=previous["id"])
                self.assertFalse(store.closing)
        with store.idle_operation("创建量化副本", confirm_exit=True):
            store.shutdown([], queued=0, operation_id=store.exit_operation["id"])
        self.assertTrue(store.closing)

    def test_exit_after_confirmed_conversion_ended_does_not_pause_an_idle_queue(self):
        with self.store.idle_operation("创建量化副本", confirm_exit=True):
            reviewed = self.store.exit_operation["id"]
        self.store.shutdown([], queued=0, operation_id=reviewed)
        self.assertTrue(self.store.closing)
        self.assertFalse(self.store.page(active=True)["paused"])

    def test_exit_rechecks_queue_claim_even_when_ids_have_not_changed(self):
        key = self.add()
        self.store.claim(key)
        for ids, queued in (([key], 1), ([key], False), ([key, key], 0)):
            with self.assertRaisesRegex(Problem, "已变化"):
                self.store.shutdown(ids, queued=queued)
            self.assertFalse(self.store.closing)
            self.assertEqual(self.store.state(key), "starting")
            self.assertFalse(self.store.page()["paused"])
        self.store.shutdown([key], queued=0)
        self.assertEqual(self.store.state(key), "stopping")

    def test_exit_wait_retries_a_locked_database_and_waits_through_verification(self):
        scheduler, callback = Mock(), Mock()
        scheduler.closed.wait.side_effect = [False, False, False, True]
        scheduler.store.schedule.side_effect = [sqlite3.OperationalError("database is locked"),
                                                {"status": "verifying"}, None]
        with self.assertLogs(level="WARNING"):
            _wait_for_finish(scheduler, callback)
        self.assertEqual(scheduler.store.schedule.call_count, 3)
        callback.assert_called_once_with()

    def test_exit_verifies_reviewed_runs_before_stopping(self):
        s = self.store
        first = self.add()
        actor = s.claim(first)
        another = self.add({**self.body, "request_id": uuid.uuid4().hex})
        with self.assertRaisesRegex(Problem, "已变化"):
            s.shutdown([first])
        self.assertEqual(s.state(first), "starting")
        s.shutdown([first, another])
        self.assertEqual(s.state(first), "stopping")
        with self.assertRaises(Problem):
            s.pause(False)
        s.finish(first, actor, "stopped")
        self.assertIsNone(s.schedule())
        self.assertEqual(s.state(another), "queued")
        with self.assertRaises(Problem):
            self.add({**self.body, "request_id": uuid.uuid4().hex})
        self.assertTrue(Store(self.home).page()["paused"])

    def test_derive_copy_keeps_original_and_detects_old_engine(self):
        from lp_service.history import derive

        key = self.add()
        original = self.store.snapshot(key)
        with patch("lp_service.history.__version__", "0.9.0"):
            copy1 = derive(self.store, self.roots, key)
        self.assertTrue(copy1["version_changed"])
        self.assertNotEqual(copy1["flow"]["id"], original["flow"]["id"])
        self.assertEqual(copy1["flow"]["target"], original["target"])
        self.assertEqual(copy1["flow"]["from_run"], key)
        self.assertEqual(self.store.snapshot(key), original)

    def test_old_implicit_adamw_is_pinned_only_on_the_derived_branch(self):
        from lp_service.compiler import compile_branch
        from lp_service.history import derive

        original = self.store.snapshot(self.add())
        original["identity"]["engine"] = "0.4.15"
        original["config"]["training"]["optimizer"] = "adamw"
        self.assertEqual(original["sources"]["training.optimizer"], "default")
        for mode in ("absent", "private", "shared", "inherited", "unknown"):
            with self.subTest(mode=mode):
                previous = copy.deepcopy(original)
                flow = previous["flow"]
                if mode == "inherited":
                    previous["sources"].update({"training.optimizer": "old_state", "resume.state": "old_state"})
                elif mode == "unknown":
                    del previous["sources"]["training.optimizer"]
                if mode in ("private", "shared"):
                    flow["nodes"].append(dict(kind="optimizer", version=1, id="opt",
                                              params={"training.learning_rate": 0.0002}))
                    flow["edges"].append(dict(source="opt", out="optimizer", target="train", port="optimizer"))
                if mode == "shared":
                    flow["nodes"].append(dict(kind="train", version=1, id="second", params={}))
                    flow["nodes"].append(dict(kind="schedule", version=1, id="schedule",
                                              params={"training.schedule": "cosine"}))
                    flow["edges"].append(dict(source="opt", out="optimizer", target="second", port="optimizer"))
                    flow["edges"].append(dict(source="schedule", out="schedule", target="opt", port="schedule"))
                store = Mock()
                store.snapshot.return_value = copy.deepcopy(previous)
                result = derive(store, self.roots, "original")["flow"]
                compiled = compile_branch(self.roots, result, "train")
                self.assertEqual(compiled.cfg["training"]["optimizer"], "adamw")
                if mode in ("private", "shared"):
                    self.assertEqual(compiled.cfg["training"]["learning_rate"], 0.0002)
                if mode == "shared":
                    self.assertEqual(compiled.cfg["training"]["schedule"], "cosine")
                    shared = next(n for n in result["nodes"] if n["id"] == "opt")
                    self.assertNotIn("training.optimizer", shared["params"])
                    self.assertEqual(next(e["source"] for e in result["edges"] if e["target"] == "second"), "opt")

    def test_historical_selection_is_pinned_across_rechecks(self):
        from lp_service.compiler import compile_branch
        from lp_service.history import derive
        from lp_trainer.files import sha256

        key = self.add()
        store = self.store
        actor = store.claim(key)
        folder = self.p / "runs" / key
        root = folder / "checkpoints" / "test"
        root.mkdir(parents=True)
        path = root / "manifest.json"
        path.write_bytes(b"1234")
        store.begin_stage(key, actor, "train", directory=str(folder))
        item = dict(
            id="abc", step=2, path="checkpoints/test", bytes=4, inspect_only=False, sha256=sha256(path)
        )
        store.finish(
            key,
            actor,
            "stopped",
            report=dict(
                checkpoints=[item, dict(item, id="end", step=4), dict(item, id="legacy", inspect_only=True)]
            ),
        )
        with self.assertRaisesRegex(Problem, "原任务不匹配"):
            derive(store, self.roots, key, "state", "abc")
        (folder / "resolved.json").write_text(json.dumps({"run_id": key}))
        for name in ("end", "legacy", "unknown"):
            with self.assertRaises(Problem):
                derive(store, self.roots, key, "state", name)
        out = derive(store, self.roots, key, "state", "abc")["flow"]
        entry = next(n for n in out["nodes"] if n["kind"] == "state")
        self.assertEqual(entry["origin"]["sha256"], item["sha256"])
        self.assertEqual(compile_branch(self.roots, out, "train").cfg["resume"]["state"], str(root))
        entry["origin"]["step"] = 3
        with self.assertRaisesRegex(Problem, "来源已改变"):
            compile_branch(self.roots, out, "train")
        entry["origin"]["step"] = 2
        path.write_bytes(b"5678")
        with self.assertRaisesRegex(Problem, "发生变化"):
            compile_branch(self.roots, out, "train")
