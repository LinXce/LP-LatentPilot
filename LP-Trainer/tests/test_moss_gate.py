import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from lp_trainer.kernels import moss_gate
from lp_trainer.kernels.stats import dispatch_metrics
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.models import cuda_ops, int8_kernels, moss_ffn
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


def _block(device, kernels):
    weight = torch.zeros((32, 8192), dtype=torch.int8, device=device)
    base = FrozenProjection(weight, scale=torch.ones(32, device=device))
    base.kernels = kernels
    layer = LoRALinear(base, 32, 128, device, 0.)
    return SimpleNamespace(proj={"ffn_down": layer}, kernels=kernels, gate_plan=None)


class GateGuards(unittest.TestCase):
    def setUp(self):
        self.block = _block("cpu", dict(gate=1, gate_grad=1, quantize=1))
        self.down = self.block.proj["ffn_down"]
        self.model = SimpleNamespace(layers=[self.block])

    def test_frozen_prefix_and_unverified_rotation_keep_their_paths(self):
        with patch.object(moss_gate, "_compile") as compile_gate:
            self.down.base.rotation = 256
            self.assertIsNone(moss_gate.enable(self.model, "cpu", None))
            self.down.base.rotation = 0
            self.block.proj["ffn_down"] = self.down.base
            self.assertIsNone(moss_gate.enable(self.model, "cpu", None))
            compile_gate.assert_not_called()
        self.assertIsNone(self.block.gate_plan)

    def test_failed_probe_falls_back_and_reports_only_real_attempts(self):
        events = []
        with patch.object(moss_gate, "_compile", return_value=object()), \
                patch.object(moss_gate, "_matches", return_value=False):
            plan = moss_gate.enable(self.model, "cpu", lambda name, **kw: events.append(name))
        self.assertEqual(events, ["warning"])
        self.assertIs(plan, self.block.gate_plan)
        self.assertEqual(plan.summary()["calls"], 0)
        self.assertIsNone(plan.apply(None, None, None))
        self.assertEqual(dispatch_metrics({"moss_gate": plan.summary()}),
                         dict(op_moss_gate_used=0, op_moss_gate_calls=1, op_moss_gate_mismatch=1))
        with patch.object(moss_gate, "_compile", side_effect=torch.cuda.OutOfMemoryError), \
                self.assertRaises(torch.cuda.OutOfMemoryError):
            moss_gate.enable(self.model, "cpu", None)

    def test_replay_state_is_local_and_only_shared_int8_needs_codes_again(self):
        x = torch.ones(2, 3, 4)
        seed = (0, 42, (x, x))
        plan = self.block.gate_plan = Mock()
        plan.apply.return_value = (x, seed)
        with patch.object(self.down, "prepare_input", return_value=x), \
                patch.object(cuda_ops.PackedGate, "apply", return_value=x) as plain:
            a = moss_ffn._make_tail(self.block)
            b = moss_ffn._make_tail(self.block)
            self.assertIs(a(x)[2], seed)
            self.assertIsNone(a(x)[2])
            self.assertIs(b(x)[2], seed)
            self.down.down_plan = object()
            c = moss_ffn._make_tail(self.block)
            self.assertIs(c(x)[2], seed)
            self.assertIs(c(x)[2], seed)
            self.assertEqual(plan.apply.call_count, 4)
            plain.assert_called_once()
            self.assertIsNone(cuda_ops._active.get())


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class GateFusion(unittest.TestCase):
    def test_exact_both_modes_hooks_rounding_and_probe_isolation(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("requires NVRTC and SM80+")
        device = torch.device("cuda", torch.cuda.current_device())
        self.enterContext(torch.random.fork_rng(devices=[device.index]))
        self.enterContext(training_math(True))
        torch.manual_seed(362)

        def emit(name, **kw):
            if name == "warning":
                self.fail(kw)

        kernels = cuda_ops.build_kernels(device, True, emit)
        block = _block(device, kernels)
        layer = block.proj["ffn_down"]
        model = SimpleNamespace(layers=[block])
        x = torch.randn((2, 73, 16384), device=device, dtype=torch.bfloat16, requires_grad=True)
        for rotation in (0, 256):
            layer.base.rotation = rotation
            report = int8_kernels.enable(layer, device, emit, experimental=True)
            rng = torch.cuda.get_rng_state(device)
            plan = moss_gate.enable(model, torch.device("cuda"), emit)
            self.assertEqual(plan.summary()["calls"], 0)
            self.assertEqual(report.used, 0)
            self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state(device)))
            y, seed = plan.apply(x, kernels, layer)
            self.assertEqual(plan.used, 1)
            self.assertEqual(plan.rotated, int(bool(rotation)))
            self.assertEqual(report.used, plan.rotated)
            ref = cuda_ops.PackedGate.apply(x, kernels)
            dy = torch.randn_like(y)
            self.assertTrue(torch.equal(y, ref))
            self.assertTrue(torch.equal(torch.autograd.grad(y, x, dy)[0], torch.autograd.grad(ref, x, dy)[0]))
            q, s = cuda_ops._encode(ref, layer.base.scale, False, layer.base.kernels, rotation)
            with cuda_ops.share_input(y, seed, grouped=False), \
                    patch.object(cuda_ops, "_encode_input") as encode:
                codes, steps = cuda_ops._activation(y, layer.base, layer.base.scale)
                encode.assert_not_called()
            self.assertTrue(torch.equal(q, codes))
            self.assertTrue(torch.equal(s, steps))
            for invalid in (x[:, ::2], x.float(), x.detach(), x[:, :0]):
                self.assertIsNone(plan.apply(invalid, kernels, layer))
            with layer.register_forward_hook(lambda *a: None):
                self.assertIsNone(plan.apply(x, kernels, layer))
            with torch.no_grad():
                self.assertIsNone(plan.apply(x, kernels, layer))
            self.assertEqual(plan.summary()["fallbacks"], {"layout": 6})
