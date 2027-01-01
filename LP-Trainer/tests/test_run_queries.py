"""Isolate queue reads from the scheduler and test their committed view."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_service import measurements, run_management
from lp_service.monitor import summary
from lp_service.store import Store, dump


class RunQueries(unittest.TestCase):
    def setUp(self):
        self.store = Store(Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.key = self.enqueue("demo")

    def enqueue(self, name):
        return self.store.enqueue(name, "digest", {
            "target": "train", "identity": {"engine": "test"}, "plan": {"total_steps": 200},
            "flow": {"id": "workflow"},
            "config": {"output": {"name": name}, "runtime": {"device": "cpu"},
                       "components": {"base_model": "test", "adapter": "lora"}},
        })

    def stage(self, progress, activity):
        with self.store.connection(True) as db:
            db.execute("UPDATE runs SET progress=?, activity=? WHERE id=?", (progress, activity, self.key))

    def test_compact_read_does_not_materialize_layer_arrays_in_python(self):
        point = {"step": 18, "loss": 0.12345678912345678, "lr": 6e-7, "label": "测试",
                 "gradients": {"layers": [{"layer": k, "grad": .2} for k in range(256)]}}
        # Also handle the extra whitespace found in older rows written with json.dumps.
        self.stage(json.dumps(point), dump({"event": "progress", **point}))
        raw = self.store.get(self.key)
        decode = json.loads

        def bounded(data):
            self.assertNotIn('"layers"', data)
            return decode(data)

        with patch.object(json, "loads", side_effect=bounded):
            lite = self.store.page(compact=True, managed=True)["runs"][0]
            monitor = summary(self.store)["run"]
        self.assertEqual(monitor["progress"]["loss"], point["loss"])
        for key in ("progress", "activity"):
            self.assertEqual(lite[key], measurements.compact(raw[key].copy()))
            self.assertEqual(lite[key]["gradient_layers"], 256)
        self.assertEqual(self.store.get(self.key), raw)

    def test_compact_page_preserves_extension_events_and_legacy_shapes(self):
        activity = {"event": "extension", "step": 42, "gradients": {"layers": [0, 1]}}
        for value in (None, {}, {"channels": [1]}, {"layers": []}):
            progress = {"step": 42, "gradients": value}
            self.stage(dump(progress), dump(activity))
            item = self.store.page(compact=True)["runs"][0]
            self.assertEqual(item["activity"], activity)
            self.assertEqual(item["progress"], measurements.compact(progress))
        self.stage(None, "")
        self.assertEqual(self.store.page(compact=True), self.store.page())

    def test_queue_schedule_uses_eta_without_reading_gradient_layers(self):
        waiting = self.enqueue("second")
        with self.store.connection(True) as db:
            db.execute("UPDATE runs SET status='running' WHERE id=?", (self.key,))
            db.execute("INSERT OR REPLACE INTO queue_order(run,estimate) VALUES (?,60)", (self.key,))
        decode = json.loads

        def bounded(data):
            self.assertNotIn('"layers"', data)
            return decode(data)

        report = {"gradients": {"layers": [{"layer": i} for i in range(256)]}}
        for progress, seconds in (({}, 60), (report, None), (dict(report, eta_seconds=12.5), 12.5),
                                  (dict(report, eta_seconds=True), None)):
            self.stage(dump(progress), None)
            with self.store.connection() as db, patch.object(json, "loads", side_effect=bounded):
                result = run_management.queue(self.store, db)
            row, = result["waiting"]
            self.assertEqual(row["id"], waiting)
            self.assertEqual(row["starts_at"], None if seconds is None else result["timestamp"] + seconds)

    def test_page_head_counts_pause_and_notices_cannot_overtake_the_rows(self):
        previous = run_management.annotations

        def change_during_read(db, rows):
            self.store.control(self.key, "cancel")
            self.store.pause(True)
            previous(db, rows)

        with patch.object(run_management, "annotations", side_effect=change_during_read):
            first = self.store.page(compact=True, managed=True, notices=0)
        self.assertEqual(first["runs"][0]["status"], "queued")
        self.assertEqual(first["head"], {"id": self.key, "status": "queued"})
        self.assertEqual((first["active"], first["paused"], first["notices"]["items"]), (1, False, []))
        later = self.store.page(compact=True, managed=True, notices=0)
        self.assertEqual((later["active"], later["paused"], later["head"]), (0, True, None))
        self.assertEqual(later["notices"]["items"][0]["status"], "canceled")

    def test_filtered_counts_are_distinct_from_active_total_and_page_size(self):
        second = self.enqueue("other")
        self.enqueue("third")
        run_management.annotate(self.store, self.key, {"revision": 0, "starred": True, "note": "match"})
        run_management.annotate(self.store, second, {"revision": 0, "starred": True, "note": "match"})
        self.store.control(self.key, "cancel")
        starred = self.store.page(compact=True, starred=True, search="match", limit=1)
        self.assertEqual((starred["total"], starred["deletable_count"], starred["active"]), (2, 1, 2))
        filtered = self.store.page(active=True, search="other", offset=1)
        self.assertEqual((filtered["total"], filtered["active"], filtered["runs"]), (1, 2, []))
        whole = self.store.page(active=True, limit=1)
        self.assertEqual((whole["total"], whole["active"], len(whole["runs"])), (2, 2, 1))

    def test_sampling_selects_eligible_rows_before_paging_in_creation_order(self):
        states = ("succeeded", "running", "stopped", "failed", "canceled", "interrupted", "queued")
        keys = [self.key] + [self.enqueue(f"row-{i}") for i in range(1, len(states))]
        with self.store.connection(True) as db:
            # Scramble timestamps to catch accidental status/time index ordering.
            db.executemany("UPDATE runs SET status=?, created=? WHERE id=?",
                           [(status, 10 - i, keys[i]) for i, status in enumerate(states)])
        options = dict(sampling=True, workflow="workflow", target="train", limit=2)
        page = self.store.page(**options)
        self.assertEqual((page["total"], page["active"]), (4, 2))
        self.assertEqual([r["id"] for r in page["runs"]], [keys[5], keys[3]])
        self.assertNotIn("progress", page["runs"][0])
        more = self.store.page(**options, offset=2)
        self.assertEqual([r["id"] for r in more["runs"]], [keys[2], self.key])
        self.assertEqual(self.store.page(**options, offset=4)["runs"], [])
        self.assertEqual(self.store.page(sampling=True, search="row-2")["total"], 1)
        self.assertEqual(self.store.page(sampling=True, active=True)["runs"], [])
