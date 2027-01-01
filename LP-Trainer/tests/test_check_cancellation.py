"""Exercise cancellation at the worker boundary without starting a trainer."""

import threading
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from unittest.mock import patch

from lp_service.checks import Checks
from lp_service.errors import Problem


class CancelChecks(unittest.TestCase):
    def setUp(self):
        self.checks = Checks(None)
        self.enterContext(patch("lp_service.checks.compile_branch", side_effect=lambda roots, flow, *a: flow))
        self.inspect = self.enterContext(patch("lp_service.checks.inspect_branch"))
        self.addCleanup(self.checks.close)

    def start(self, name):
        return self.checks.begin({"flow": {"name": name}, "target": "train", "batch": True})["id"]

    def expired(self, key):
        with self.assertRaises(Problem) as exc:
            self.checks.get(key)
        self.assertEqual(exc.exception.status, 409)

    def test_pending_release_running_abort_and_published_result_survives(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        entered = {str(i): threading.Event() for i in range(2)}
        completed = []

        def inspect(roots, flow, scope, emit, check):
            name = flow["name"]
            if name in entered:
                entered[name].set()
                gate.wait(5)
            if name == "0":
                emit("model_reading", bytes=1, total=2)
            check()
            completed.append(name)
            return {"state": "ready", "target": "train"}, {"name": name}

        self.inspect.side_effect = inspect
        ids = [self.start(str(i)) for i in range(6)]
        self.assertTrue(all(ready.wait(3) for ready in entered.values()))
        futures = [self.checks._pending[key][1] for key in ids]
        with self.assertRaises(Problem) as exc:
            self.start("full")
        self.assertEqual(exc.exception.status, 429)
        for key in reversed(ids):
            self.assertTrue(self.checks.cancel(key))
            self.assertFalse(self.checks.cancel(key))
            self.expired(key)
        self.assertTrue(all(f.cancelled() for f in futures[2:]))
        replacement = self.start("replacement")
        future = self.checks._pending[replacement][1]
        gate.set()
        for f in [*futures[:2], future]:
            f.result(3)
        self.assertEqual(completed, ["replacement"])
        self.assertEqual(self.inspect.call_count, 3)
        for key in ids:
            self.expired(key)
        self.assertFalse(self.checks.cancel(replacement))
        record = self.checks.get(replacement)
        self.assertEqual(record["view"]["state"], "ready")
        self.assertEqual(record["identity"], {"name": "replacement"})
        self.assertIn("batch_flow", record)

    def test_cancel_between_model_chunks_even_when_progress_is_throttled(self):
        gate, started = threading.Event(), threading.Event()
        self.addCleanup(gate.set)
        read = []

        def digest(path, *, on_read):
            on_read(1)
            started.set()
            gate.wait(5)
            try:
                on_read(1)
            except CancelledError:
                read.append("stopped")
                raise
            read.append("ran on")

        def inspect(roots, flow, scope, emit, check):
            emit.total = 10
            emit.digest(Path("mock"))
            return {"state": "ready"}, {}

        self.inspect.side_effect = inspect
        with patch("lp_trainer.models.inventory.sha256", side_effect=digest):
            key = self.start("large")
            self.assertTrue(started.wait(3))
            future = self.checks._pending[key][1]
            self.assertEqual(self.checks.get(key)["view"]["progress"]["bytes"], 1)
            self.assertTrue(self.checks.cancel(key))
            gate.set()
            future.result(3)
        self.assertEqual(read, ["stopped"])
        self.expired(key)

    def test_late_finish_cannot_restore_a_canceled_record(self):
        gate, started = threading.Event(), threading.Event()
        self.addCleanup(gate.set)

        def inspect(*args):
            started.set()
            gate.wait(5)
            return {"state": "ready"}, {}

        self.inspect.side_effect = inspect
        key = self.start("late")
        self.assertTrue(started.wait(3))
        future = self.checks._pending[key][1]
        self.assertTrue(self.checks.cancel(key))
        gate.set()
        future.result(3)
        self.expired(key)
