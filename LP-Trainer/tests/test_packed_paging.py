"""Mixed/offloaded NVFP4 always transfers the matching scale bytes."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from lp_trainer.components.flow import FlowSession
from lp_trainer.components.krea2.memory import placement
from lp_trainer.components.memory import prefetch_window
from lp_trainer.kernels.registry import candidates
from lp_trainer.models.nvfp4_headers import note_layout
from lp_trainer.models.nvfp4_storage import PackedProjection, enable_fast_decode
from lp_trainer.models.paging import enable_direct, enable_prefetch
from lp_trainer.models.quant import FrozenProjection

_MIB = 2**20
_FAST = dict(compute_mode="fast_bf16", device="cuda", auto_offload=True, offload_blocks=2)


def layer(index=0):
    data = torch.arange(128 * 64).reshape(128, 64).add_(5 * index).byte()
    scales = torch.arange(128 * 8).reshape(128, 8).add_(index * 17).remainder_(90).byte()
    return PackedProjection(data, block_scale=scales.view(torch.float8_e4m3fn),
                            tensor_scale=torch.tensor(.001 * (1 + index)), dtype=torch.bfloat16)


class WindowPolicy(unittest.TestCase):
    def test_host_and_device_budget_includes_the_group_scale_slot(self):
        plan = {"layer_bytes": [48 * _MIB] * 5, "checkpoint_host_bytes": 0}
        note_layout(plan, 30, 30, _FAST)
        need = 4096 * _MIB
        minimum = need + (96 + 256) * _MIB
        def slots(free, host):
            return prefetch_window(plan, 4, free, need, host, 100 * _MIB)
        self.assertEqual(slots(minimum, 4096 * _MIB), (96 * _MIB, 192 * _MIB, False))
        self.assertEqual(slots(minimum, 2368 * _MIB), (96 * _MIB, 96 * _MIB, True))
        self.assertEqual(slots(minimum, 2368 * _MIB - 1), (0, 0, False))
        self.assertEqual(slots(minimum, 2496 * _MIB), (96 * _MIB, 192 * _MIB, False))
        self.assertEqual(slots(minimum, 2496 * _MIB - 1), (96 * _MIB, 96 * _MIB, True))
        self.assertEqual(slots(minimum, 2048 * _MIB), (0, 0, False))
        self.assertEqual(slots(minimum - 1, 8192 * _MIB), (0, 0, False))
        with patch("lp_trainer.components.krea2.memory.place", return_value=(2, need)):
            self.assertEqual(placement(plan, _FAST, minimum - 1, 8192 * _MIB), (2, need, 0, 0, False))
            self.assertEqual(placement(plan, _FAST, minimum, 8192 * _MIB)[2], 96 * _MIB)
            self.assertEqual(placement(plan, dict(_FAST, weight_prefetch="off"), minimum, 8192 * _MIB)[2], 0)

    def test_registry_and_planner_agree_when_partial_compact_or_off(self):
        part = {"quantization": {"key": {"format": "nvfp4"}}, "projection_formats": {"NVFP4": 12}}
        for count, toggle, expected in [
                (12, {}, "candidate"), (11, {}, "packed_prefetch"), (12, {"low_vram": True}, "packed_prefetch"),
                (12, {"weight_prefetch": "off"}, "disabled"), (12, {"kernel_mode": "legacy"}, "legacy")]:
            runtime = _FAST | toggle
            plan = {"layer_bytes": [4096, 4096], "checkpoint_host_bytes": 0}
            note_layout(plan, count, 12, runtime)
            state = candidates(dict(runtime=runtime, training={}), part, plan)["weight_prefetch"]
            self.assertEqual(state, expected)
            if expected in ("legacy", "packed_prefetch"):
                self.assertEqual(prefetch_window(plan, 2, 2**40, 0, 2**40, 0), (0, 0, False))

    def test_refuse_partial_and_unrecognized_without_leaving_bindings(self):
        first = layer()
        for other in (FrozenProjection(torch.zeros(128, 64, dtype=torch.uint8)),
                      FrozenProjection(torch.zeros(128, 64, dtype=torch.bfloat16))):
            self.assertFalse(enable_prefetch(None, 2, torch.device("cuda"), self.fail, groups=[[first], [other]]))
            self.assertIsNone(first.page)
            self.assertIsNone(other.page)
        original = first.block
        with patch("lp_trainer.models.paging._Window", side_effect=MemoryError("staging")):
            self.assertFalse(enable_prefetch(None, 2, torch.device("cuda"), lambda *a, **kw: None,
                                             groups=[[first], [layer(1)]], staging=True))
        self.assertIs(first.block, original)
        self.assertIsNone(first.page)


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1", "CUDA opt-in")
class CudaWindow(unittest.TestCase):
    def test_mixed_dynamic_residency_preserves_training_and_untouched_buffers(self):
        from lp_trainer.components.memory_pressure import Reading
        from lp_trainer.components.residency import create

        device = torch.device("cuda", 0)
        four = layer(1).to(device)
        w4 = FrozenProjection(
            torch.arange(128 * 64, device=device).reshape(128, 64).to(torch.int8),
            scale=torch.full((128,), .01, device=device),
            relative=torch.ones(128, 4, device=device), levels=torch.arange(16, device=device) - 8)
        int8 = FrozenProjection(torch.ones(128, 128, dtype=torch.int8, device=device),
                                scale=torch.tensor(.01, device=device))
        by_user, prefetched = layer(3), layer(4).to(device)
        prefetched.page = (None, 0, 0)
        adapter = nn.Parameter(torch.ones(128, device=device))
        model = nn.Module()
        model.adapter = adapter
        # A shared projection is counted just once.
        model.layers = nn.ModuleList([by_user, nn.ModuleList((four, w4, int8, prefetched)), four])
        session = SimpleNamespace(model=model)
        self.assertIsNone(create({"auto_offload": False}, session))
        control = create({"auto_offload": True}, session)
        self.assertEqual(len(control.candidates), 1)
        index, members, size = control.candidates[0]
        self.assertEqual((index, members), (1, (four, w4, int8)))
        self.assertEqual(size, sum(m.weight.nbytes for m in members) + four.block.nbytes + w4.relative.nbytes)
        fixed = (four.factor, w4.levels, w4.scale, int8.scale, by_user.weight, prefetched.weight, adapter)
        def probe():
            x = torch.linspace(-1, 1, 3 * 128, device=device, dtype=torch.bfloat16).view(3, 128)
            x.requires_grad_()
            y = sum(m(x) for m in members) * model.adapter
            dx, da = torch.autograd.grad(y.sum(), (x, adapter))
            return y.detach(), dx, da

        baseline = probe()
        with patch("lp_trainer.models.paging.available_host_bytes", return_value=6 * 2**30):
            for moving_out in (True, False):
                reading = Reading(0 if moving_out else 4096 * _MIB, 0)
                if not moving_out:
                    for _ in range(2):
                        self.assertIsNone(control.adjust(reading, 0, device))
                self.assertEqual(control.adjust(reading, 0, device), (index, size, moving_out))
                for value in (four.weight, four.block, w4.weight, w4.relative, int8.weight):
                    self.assertEqual(value.is_cuda, not moving_out)
                current = (four.factor, w4.levels, w4.scale, int8.scale, by_user.weight, prefetched.weight,
                           model.adapter)
                self.assertTrue(all(a is b for a, b in zip(fixed, current, strict=True)))
                for a, b in zip(baseline, probe(), strict=True):
                    self.assertTrue(torch.isfinite(b).all() and torch.equal(a, b))
        self.assertEqual((control.count, control.peak, control.moves), (0, 1, 2))

    def test_reversals_staging_other_stream_and_dx(self):
        device = torch.device("cuda", 0)
        for staging in (True, False):
            with self.subTest(staging=staging):
                groups = [[layer(i * 2 + j) for j in range(2)] for i in range(6)]
                model = nn.ModuleList(m for group in groups for m in group)
                source = [m.matrix("cpu", torch.bfloat16).to(device) for m in model]
                pointers = [m.block.data_ptr() for m in model]
                self.assertTrue(enable_fast_decode(model, device, self.fail))
                with patch("lp_trainer.models.paging.available_host_bytes", return_value=64 * 2**30):
                    window = enable_prefetch(None, 6, device, self.fail, groups=groups, staging=staging)
                self.assertEqual(window.staging, staging)
                self.assertEqual(pointers == [m.block.data_ptr() for m in model], staging)
                self.assertEqual(window.slots[0].data.numel(), 2 * (128 * 64 + 128 * 8))
                session = FlowSession()
                session.run = SimpleNamespace(cfg=dict(runtime=_FAST, training={}))
                session.offloaded = 6
                self.assertEqual(session.track_prefetch(window, first=2), staging)
                self.assertIs(session.prefetch_window, window)
                checks = []
                for b in range(3):
                    self.assertEqual(window.resize(*[(3, 0), (2, 3), (2, 0)][b]), not staging)
                    window.begin_batch()
                    for i in (0, 1, 5, 9, 11, 10, 8, 5, 3):
                        checks.append(torch.equal(model[i].matrix(device, torch.bfloat16), source[i]))
                    x = torch.randn(3, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
                    y = model[4](model[7](x))
                    model[10].matrix(device, torch.bfloat16)
                    dy = torch.randn_like(y)
                    dx, = torch.autograd.grad(y, x, dy)
                    self.assertTrue(torch.equal(dx, (dy @ source[4]) @ source[7]))
                    window.end_batch(b < 2)
                self.assertTrue(all(checks))
                self.assertGreater(window.summary()["slot_hits"], 0)
                before = window.summary()["copies"]
                alternate = torch.cuda.Stream(device=device)
                alternate.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(alternate):
                    self.assertTrue(torch.equal(model[0].matrix(device, torch.bfloat16), source[0]))
                self.assertEqual(window.summary()["copies"], before)
                self.assertTrue(torch.equal(model[7].matrix(device, torch.bfloat16), source[7]))

    def test_low_memory_transfers_both_arrays_without_a_device_ring(self):
        device = torch.device("cuda", 0)
        model = nn.ModuleList(layer(i) for i in range(3))
        expected = [m.matrix("cpu", torch.bfloat16) for m in model]
        with patch("lp_trainer.models.paging.available_host_bytes", return_value=64 * 2**30):
            self.assertTrue(enable_direct(model, device, {}, lambda *a, **kw: None))
        for i in [0, 2, 1, 0]:
            self.assertTrue(torch.equal(model[i].matrix(device, torch.bfloat16).cpu(), expected[i]))
