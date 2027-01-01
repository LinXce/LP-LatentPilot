import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from torch import nn

from lp_trainer.components.adaptive import AdaptiveCache, Reading, Retention
from lp_trainer.components.residency import Residency, groups
from lp_trainer.models.frozen_reuse import Slot, building, queued
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.models.weights import assign


class TestReuse(unittest.TestCase):
    def test_clone_uses_no_module_or_training_state(self):
        slot = Slot()
        part = {"files": [{"path": "x", "sha256": "abc"}]}
        run = NS(cfg={"components": {"base_model": "a"}, "runtime": {"compute_mode": "fast_int8"}},
                 parts={"transformer": part}, emit=Mock())

        def load(keep, hit):
            model = nn.Sequential(nn.Linear(2, 2, bias=False, device="meta"), nn.LayerNorm(2, device="meta"))

            def source():
                if hit:
                    self.fail("a hit must not read or quantize the base again")
                yield "0.weight", torch.eye(2, dtype=torch.int8), 0, {"scale": torch.ones(2)}
                yield "1.weight", torch.ones(2), 0, {}
                yield "1.bias", torch.zeros(2), 0, {}

            with queued(slot, keep), building(run), patch("lp_trainer.models.paging.available_host_bytes", return_value=2**34):
                result = assign(model, part, "transformer", items=source())
            self.assertEqual(run.emit.call_args.kwargs["hit"], hit)
            return result

        previous = None
        for hit in (False, True, True):
            m = load(True, hit)
            self.assertIsNot(m, previous)
            self.assertIsNone(m[0].kernels)
            self.assertEqual(m[0].weight[0, 0].item(), 1)
            self.assertEqual(m[1].weight[0].item(), 1)
            m[0].kernels = {"stale": True}
            m[0].weight.zero_()
            m[1].weight.zero_()
            previous = m
        part["files"][0]["sha256"] = "xyz"
        load(True, False)
        load(False, True)
        self.assertFalse(slot.size)

    def test_insufficient_host_memory_prevents_copy_and_invalidates(self):
        slot = Slot()
        with patch("lp_trainer.models.paging.available_host_bytes", side_effect=[0, 2**34, 0]):
            slot.capture("a", {"a": torch.ones(1)}, {})
            self.assertFalse(slot.size)
            slot.capture("a", {"a": torch.ones(1)}, {})
            self.assertIsNone(slot.take("a", False))
            self.assertFalse(slot.size)

    def test_wider_bucket_same_count(self):
        policy = AdaptiveCache(Retention(0), 0, samples=[{"bucket": (256, 256)}, {"bucket": (384, 512)}])
        policy.upcoming(0, [[0]])
        policy.next_check = 9
        policy.upcoming(4, [[0]])
        self.assertEqual(policy.next_check, 9)
        policy.upcoming(5, [[1]])
        self.assertEqual(policy.next_check, 5)

    def test_unknown_projection_formats_and_modified_slots_are_dropped(self):
        class Packed(FrozenProjection):
            pass

        slot = Slot()
        with patch("lp_trainer.models.paging.available_host_bytes", return_value=2**34):
            slot.capture("a", {}, {"x": Packed(torch.eye(2))})
            self.assertFalse(slot.size)
            slot.capture("a", {"bias": torch.ones(2)}, {})
            slot.state["bias"][0].zero_()
            self.assertIsNone(slot.take("a", True))
            self.assertFalse(slot.size)

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
    def test_projection_placement_follows_current_budget(self):
        slot = Slot()
        first = FrozenProjection(torch.eye(32, dtype=torch.int8), scale=torch.ones(32))
        second = FrozenProjection(torch.eye(32, device="cuda", dtype=torch.int8), scale=torch.ones(32, device="cuda"))
        with patch("lp_trainer.models.paging.available_host_bytes", return_value=2**34):
            slot.capture("a", {}, {"a": first, "b": second})
            _, new = slot.take("a", False, (torch.device("cpu"), ("b",), torch.device("cuda")))
            self.assertTrue(new["a"].weight.is_cuda and new["a"].scale.is_cuda)
            self.assertFalse(new["b"].weight.is_cuda or new["b"].scale.is_cuda)
            torch.testing.assert_close(new["a"].weight, second.weight)
            torch.testing.assert_close(new["b"].weight, first.weight)

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
    def test_live_projection_transfer_skips_host_and_paged_weights(self):
        def projection(device):
            return FrozenProjection(torch.eye(32, device=device, dtype=torch.int8), scale=torch.ones(32, device=device))

        group = nn.ModuleList([projection("cuda"), projection("cuda"), projection("cpu")])
        group[1].page = object()
        policy = Residency(list(groups(NS(blocks=[group]))))
        self.assertEqual(policy.candidates, [(0, (group[0],), 1024)])
        x = torch.randn(2, 32, device="cuda", requires_grad=True)
        for i in range(5):
            if i:
                with patch("lp_trainer.models.paging.available_host_bytes", return_value=2**34):
                    policy.adjust(Reading(1 if i == 1 else 2**32, 1), 0, "cuda")
            self.assertEqual(group[0].weight.is_cuda, i in (0, 4))
            self.assertTrue(group[1].weight.is_cuda)
            self.assertFalse(group[2].weight.is_cuda)
            y = group[0](x)
            torch.testing.assert_close(x, y)
            torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.ones_like(x))
        self.assertEqual((policy.peak, policy.moves, policy.count), (1, 2, 0))
