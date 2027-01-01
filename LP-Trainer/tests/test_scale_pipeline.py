"""One future for a CPU-only reduction. No GPU, model files or training required."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from lp_trainer.files import UserError
from lp_trainer.models import scale_pipeline as pipeline
from lp_trainer.models.load_compression import LoadEncoder
from lp_trainer.models.load_progress import LoadStopped
from lp_trainer.models.weights import assign


class ScaleOverlap(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.shard = self.root / "weights"
        self.shard.write_bytes(b"one")
        self.part = {"shards": [str(self.shard)]}
        self.encoder = LoadEncoder("cuda:0", "nvfp4")
        self.room = self.enterContext(patch.object(pipeline, "available_host_bytes", return_value=5 << 30))
        self.weight = torch.ones((128, 64), dtype=torch.bfloat16)
        self.expected = {"w": self.weight.size()}

    def rows(self, count=4):
        return [(str(i), self.weight * (i+1), 0, {}) for i in range(count)]

    def prepare(self, rows):
        return pipeline.preparing(rows, self.part, self.expected, lambda key: key != "skip", self.encoder)

    def test_single_future_preserves_order_scale_and_input(self):
        owner = threading.get_ident()
        readers, tasks = [], []
        values = self.rows()
        original = pipeline.factor_for

        def inputs():
            for row in values:
                self.assertEqual(threading.get_ident(), owner)
                readers.append(row[0])
                yield row

        def factor(key, value):
            tasks.append(threading.get_ident())
            return original(key, value)

        with patch.object(pipeline, "factor_for", side_effect=factor), self.prepare(inputs()) as rows:
            for i, (name, w, _, extras) in enumerate(rows):
                self.assertEqual(name, str(i))
                self.assertIs(w, values[i][1])
                self.assertEqual(len(readers), min(len(values), i + 2))
                self.assertEqual(extras["shared_factor"], original(name, w))
        self.assertEqual(self.encoder.prepared, len(values))
        self.assertEqual(len(set(tasks)), 1)
        self.assertNotIn(owner, tasks)
        self.assertFalse(any(v[3] for v in values))

    def test_skip_shared_qkv_and_non_projection(self):
        factor = torch.tensor(0.25)
        rows = [("qkv", self.weight, 0, {"shared_factor": factor}),
                ("skip", self.weight, 0, {}), ("int8", self.weight, 256, {"scale": factor})]
        with patch.object(pipeline, "factor_for", side_effect=AssertionError), self.prepare(rows) as it:
            self.assertEqual(list(it), rows)
        self.assertEqual(self.encoder.prepared, 0)

    def test_stop_drains_pending_reduction_and_closes_file(self):
        entered, release, closed = threading.Event(), threading.Event(), []
        original = pipeline.factor_for

        def factor(key, value):
            if key == "1":
                entered.set()
                release.wait(3)
            return original(key, value)

        def inputs():
            try:
                yield from self.rows()
            finally:
                closed.append(True)

        with patch.object(pipeline, "factor_for", side_effect=factor), self.assertRaises(LoadStopped):
            with self.prepare(inputs()) as rows:
                next(rows)
                self.assertTrue(entered.wait(3))
                release.set()
                raise LoadStopped
        self.assertEqual(closed, [True])
        self.assertEqual(self.encoder.prepared, 1)
        self.assertFalse([t for t in threading.enumerate() if t.name.startswith("lp-nv4")])

    def test_ineligible_low_memory_cpu_and_thread_pressure_use_inline_path(self):
        rows = self.rows()
        for cap, field, value in [(1 << 30, "prepare", True), (5 << 30, "fused", False),
                                  (5 << 30, "prepare", False), (5 << 30, "device", torch.device("cpu"))]:
            self.room.return_value = cap
            with (patch.object(self.encoder, field, value), patch.object(pipeline, "ThreadPoolExecutor",
                  side_effect=AssertionError), self.prepare(rows) as it):
                self.assertIs(it, rows)
        with patch.object(pipeline.ThreadPoolExecutor, "submit", side_effect=RuntimeError) as submit:
            with self.prepare(rows) as it:
                self.assertEqual(list(it), rows)
            self.assertEqual(submit.call_count, 1)
        self.assertEqual(self.encoder.prepared, 0)

    def test_last_shard_replacement_and_future_validation_are_reported(self):
        with self.assertRaisesRegex(UserError, "重新预检"):
            with self.prepare(self.rows()) as it:
                self.assertEqual(len(list(it)), 4)
                self.shard.write_bytes(b"replaced")
        values = self.rows()
        values[2][1][0, 0] = torch.nan
        with self.assertRaisesRegex(UserError, "非有限"), self.prepare(values) as it:
            list(it)

    def test_assignment_keeps_inline_bytes_without_a_gpu(self):
        source = self.rows()
        def build(enc):
            model = torch.nn.Sequential(*(torch.nn.Linear(64, 128, False, device="meta") for _ in source))
            return assign(model, self.part, "transformer", device="cpu", storage="nvfp4",
                          items=((k+".weight", v, r, s) for k,v,r,s in source),
                          dtype=torch.bfloat16, quantize_if=lambda _: True, encoder=enc)
        # Force the same portable encoder after overlap so this can run without CUDA.
        with patch.object(self.encoder, "try_encode", return_value=None):
            actual = build(self.encoder)
        expected = build(None)
        self.assertEqual(self.encoder.prepared, 4)
        for (k, a), (j, b) in zip(actual.state_dict().items(), expected.state_dict().items(), strict=True):
            self.assertEqual(k, j)
            self.assertTrue(torch.equal(a, b), k)

    def test_report_separates_preparation_from_gpu_success(self):
        self.encoder.prepared = 4
        self.encoder.used = 3
        self.encoder.skip("memory")
        reports = []
        self.encoder.report(lambda name, **fields: reports.append(fields), load_seconds=2.64873)
        self.assertEqual(reports[0]["prepared"], 4)
        self.assertEqual(reports[0]["fused"], 3)
        self.assertEqual(reports[0]["load_seconds"], 2.6487)
        self.assertIn("并行准备比例 4 个", reports[0]["message"])
