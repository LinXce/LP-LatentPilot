"""Check placement predictions independently from asynchronous CUDA completion."""
import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from lp_trainer.core import update
from lp_trainer.models.paging import _Window, enable_prefetch
from lp_trainer.models.quant import FrozenProjection


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")
        self.compute = Mock(device=self.device)
        self.copy = Mock()
        self.active = self.enterContext(patch.object(torch.cuda, "current_stream", return_value=self.compute))
        self.enterContext(patch.object(torch.cuda, "Stream", return_value=self.copy))
        self.enterContext(patch.object(torch.cuda, "stream", return_value=nullcontext()))
        self.enterContext(patch("lp_trainer.models.paging._Slot", side_effect=self.slot))
        self.sources = [torch.tensor([i], dtype=torch.int8) for i in range(36)]
        self.window = _Window(self.sources, self.device, 1, torch.int8, False)

    @staticmethod
    def slot(*args):
        return SimpleNamespace(layer=None, host=None, data=torch.empty(1, dtype=torch.int8), ready=Mock())

    def visit(self, *indices):
        for i in indices:
            for _ in range(2):
                self.assertEqual(self.window.resolve(i, 0, self.sources[i], self.device).item(), i)

    def test_suffix_never_reads_frozen_prefix_during_backward(self):
        self.window.configure(10)
        for i in range(3):
            self.window.begin_batch()
            self.visit(*range(36), *range(35, 9, -1))
            self.assertEqual([s.layer for s in self.window.slots], [10, 11])
            self.window.end_batch(i < 2)
            if i < 2:
                self.assertEqual([s.layer for s in self.window.slots], [0, 1])
        report = self.window.summary()
        self.assertEqual(report["copies"], 180)
        self.assertEqual(report["copy_bytes"], 180)
        self.assertEqual(report["layer_requests"] - report["slot_hits"], 1)
        self.assertEqual(report["primed"], 4)
        self.assertEqual(self.copy.wait_stream.call_count, report["copies"])
        self.assertEqual(self.compute.wait_event.call_count, report["layer_requests"])

    def test_skips_odd_suffix_followed_by_preview_and_other_stream(self):
        self.window.configure(3)
        self.window.begin_batch()
        self.visit(0, 1, 4, 4, 2, 19, 21, 4, 3)
        self.window.end_batch(True)
        self.visit(0, 2, 5, 7, 9, 33)
        self.window.begin_batch()
        self.visit(0, 1, 2, 3, 5, 4, 3)
        self.active.return_value = Mock()
        self.window.end_batch(True)
        self.assertEqual(self.window.primed, 2)
        ref = Mock()
        self.window.resolve(1, 0, ref, self.device)
        ref.to.assert_called_once_with(self.device)

    def test_non_streaming_prefix_and_staging_do_not_prime(self):
        for first in (0, 36, 44):
            self.window.configure(first)
            self.assertEqual(self.window.prefix, 0)
        self.window.slots[0].host = torch.empty(1)
        self.window.configure(10)
        self.assertEqual(self.window.prefix, 0)

    def test_new_depth_rechecks_slots_and_never_changes_a_live_batch(self):
        self.window.configure(7)
        self.visit(16, 17)
        self.assertTrue(self.window.resize(3, 0))
        self.visit(17, *range(36), *range(35, 6, -1), 20, 2, 10)
        self.window.begin_batch()
        self.assertFalse(self.window.resize(2, 0))
        self.window.end_batch(True)
        self.assertEqual([s.layer for s in self.window.slots], [0, 1, 2])
        self.active.return_value = Mock()
        self.assertFalse(self.window.resize(2, 0))
        self.active.return_value = self.compute
        self.assertTrue(self.window.resize(2, 0))
        self.visit(*range(36), *range(35, 6, -1))
        self.assertFalse(self.window.resize(2, 35))
        self.assertFalse(self.window.resize(4, 0))
        with patch("lp_trainer.models.paging._Slot", side_effect=torch.cuda.OutOfMemoryError()):
            self.assertFalse(self.window.resize(3, 0))
        self.assertEqual(len(self.window.slots), 2)
        self.visit(8, 15, 29)

    def test_accumulation_only_primes_when_there_is_a_next_microbatch(self):
        param = torch.nn.Parameter(torch.tensor(3.))
        optimizer = torch.optim.SGD([param], lr=0.01)
        stream = Mock()
        session = SimpleNamespace(prefetch_window=stream, loss=lambda *_: param.square())
        for another in (True, False):
            update(session, {"p": param}, optimizer, {"max_grad_norm": 1.}, None, [[0], [1, 2]], "cpu",
                   None, another_step=another)
        self.assertEqual([c.args[0] for c in stream.end_batch.call_args_list], [True, True, True, False])


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class PrefetchCudaTests(unittest.TestCase):
    def test_automatic_timers_work_without_debug_profile_or_movable_device_tensors(self):
        from lp_trainer.components.adaptive import controller

        device = torch.device("cuda", 0)
        groups = [[FrozenProjection(torch.ones(64, 64, dtype=torch.bfloat16))] for _ in range(8)]
        window = enable_prefetch(None, len(groups), device, self.fail, groups=groups)
        window.configure(1)
        spec = dict(pipeline_floor=0, pipeline_blocks=8, pipeline_slack_bytes=512 * 2**20)
        cfg = dict(runtime=dict(device="cuda", compute_mode="fast_bf16", adaptive_cache=True, auto_checkpoint=True,
                                auto_offload=True, activation_offload=False),
                   training=dict(gradient_checkpointing=True))
        run = SimpleNamespace(cfg=cfg, emit=Mock(), inputs=dict(samples=[dict(bucket=(512, 512))]),
                              resources=dict(schedule=spec, layer_bytes=[8192] * 8))
        session = SimpleNamespace(prefetch_window=window, model=SimpleNamespace())
        self.assertIsNone(window.profile)
        control = controller(run, session, device)
        self.assertIsNotNone(control.pipeline)
        for step in range(1, 9):
            window.begin_batch()
            for i in [*range(8), *range(7, 0, -1)]:
                groups[i][0].stored_weight(device)
            window.end_batch(True)
            control.observe(step, [[0]], .5, 1)
        window.producer.synchronize()
        window.consumer.synchronize()
        control.poll(run, device, 8, 8)
        self.assertTrue(control.pipeline.finished)
        self.assertEqual(control.stats()["pipeline_slots"], 2)
        self.assertGreater(control.stats()["pipeline_copy_gbps"], 0)
        self.assertEqual(window.summary()["profile_batches"], 4)

    def test_promotions_replays_and_gradients_are_bit_exact(self):
        device = torch.device("cuda", 0)
        generator = torch.Generator().manual_seed(430)
        for dtype in (torch.int8, torch.bfloat16, torch.float16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype), torch.cuda.stream(torch.cuda.Stream(device=device)):
                def projection():
                    source = torch.randint(-16, 16, (128, 128), generator=generator).to(dtype)
                    scaled = dtype in (torch.int8, torch.float8_e4m3fn)
                    return FrozenProjection(source, scale=torch.full((128,), .01) if scaled else None)

                groups = [[projection(), projection()] for _ in range(10)]
                matrices = [[m.matrix(device, torch.bfloat16).clone() for m in group] for group in groups]
                window = enable_prefetch(None, len(groups), device, self.fail, groups=groups)
                window.configure(2, profile=True)
                checks = []
                for depth, resident in [(2, 0), (3, 0), (2, 6), (3, 3), (2, 1), (2, 0)]:
                    self.assertTrue(window.resize(depth, resident))
                    window.begin_batch()
                    for i in [*range(10), *range(9, 1, -1), 3, 7, 1, 8, 9, 5]:
                        for j in (0, 1):
                            actual = groups[i][j].matrix(device, torch.bfloat16)
                            checks.append((actual == matrices[i][j]).all())
                    x = torch.randn(4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
                    y = groups[3][1](groups[8][0](x))
                    for i in [7, 0, 9, 4, 5]:
                        groups[i][0].stored_weight(device)
                    grad = torch.randn_like(y)
                    dx, = torch.autograd.grad(y, x, grad)
                    checks.append((dx == (grad @ matrices[3][1]) @ matrices[8][0]).all())
                    window.end_batch(True)
                self.assertTrue(torch.stack(checks).all())
                self.assertEqual(window.summary()["retained_blocks"], 0)
                self.assertGreater(window.summary()["retained_copy_bytes"], 0)

    def test_initialization_reversals_and_measured_waits(self):
        device = torch.device("cuda")
        groups = [[FrozenProjection(torch.full((256, 1024), i, dtype=torch.int8),
                                    scale=torch.tensor(1.0))] for i in range(10)]
        stream = torch.cuda.Stream()
        original = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            with torch.cuda.stream(stream):
                window = enable_prefetch(None, 10, device, self.fail, groups=groups)
                window.configure(3, profile=True)
                checks = []
                for b in range(6):
                    window.begin_batch()
                    for i in [*range(10), *range(9, 2, -1)]:
                        checks.append((groups[i][0].stored_weight(device) == i).all())
                    window.end_batch(b < 5)
                self.assertTrue(torch.stack(checks).all())
                report = window.summary()
                self.assertEqual(report["profile_batches"], 4)
                self.assertEqual(report["primed"], 10)
                self.assertGreater(report["copy_ms"], 0)
                self.assertGreaterEqual(report["wait_ms"], 0)
        finally:
            torch.use_deterministic_algorithms(original)
