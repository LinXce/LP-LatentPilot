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
