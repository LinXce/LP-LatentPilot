import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from lp_trainer.kernels import lora_down
from lp_trainer.methods import lora_int8
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.models import cuda_ops, int8_kernels
from lp_trainer.models.moss import JointBlock
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


class ReductionTests(unittest.TestCase):
    def test_quantized_forward_uses_full_input_surrogate_only_in_backward(self):
        x = torch.randn(2, 9, 32, requires_grad=True)
        for n in (1, 3):
            w = torch.randn(8*n, 32, requires_grad=True)
            z = torch.randn(n, 18, 8)
            ref = lora_down._split(x.flatten(0, -2) @ w.T, n)
            y = lora_down._Down.apply(x, w, z)
            self.assertTrue(torch.equal(y, z))
            dy = torch.randn_like(y)
            expected = torch.autograd.grad(ref, (x, w), dy)
            actual = torch.autograd.grad(y, (x, w), dy)
            for a, b in zip(actual, expected, strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_layout_falls_back_without_calling_device_code(self):
        layer = LoRALinear(nn.Linear(32, 32, bias=False), 8, 8, "cpu", 0.)
        layer.down_plan = plan = lora_down.Plan("shared_int8")
        x = torch.randn(2, 32)
        self.assertTrue(torch.equal(layer.prepare_input(x), layer.reduce_input(x)))
        self.assertEqual(plan.summary()["fallbacks"], {"layout": 1})
        with torch.no_grad():
            self.assertTrue(torch.equal(layer.prepare_input(x), layer.reduce_input(x)))
        self.assertEqual(plan.summary()["calls"], 1)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class CudaReductionTests(unittest.TestCase):
    def setUp(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("SM80+")
        self.device = torch.device("cuda", 0)
        self.ctx = training_math(True)
        self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)
        torch.manual_seed(271)
        self.emit = lambda *a, **kw: None
        self.kernels = cuda_ops.build_kernels(self.device, True, self.emit)
        self.assertTrue(self.kernels)

    def build(self, mode, rotation, rank=32, selected=()):
        block = JointBlock(32, 2, 64)
        layers = []
        for name in "qkv":
            base = FrozenProjection(torch.randint(-127, 128, (3072, 3072), dtype=torch.int8, device=self.device),
                                    rotation=rotation, scale=torch.full((3072,), 1e-4, device=self.device))
            base.kernels = self.kernels
            layer = LoRALinear(base, rank, rank, self.device, 0.)
            layer.fused_add = True
            layer.up.data.normal_(std=.05)
            layers.append(layer)
            block.proj[name] = layer
        lora_int8.enable(layers, self.device, self.emit)
        report = int8_kernels.enable(block, self.device, self.emit, experimental=True)
        plan = lora_down.enable(SimpleNamespace(layers=[block]), self.device,
                                dict(lora_down=mode, lora_int8_projections=selected), self.emit)
        return block, layers, report, plan

    def test_packed_gradients_and_quantization_refresh(self):
        for mode, rotation, rank in (("packed_qkv", 0, 16), ("shared_int8", 0, 32), ("shared_int8", 256, 64)):
            with self.subTest(mode=mode, rotation=rotation):
                block, layers, report, plan = self.build(mode, rotation, rank)
                x = torch.randn(2, 39, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
                weights = torch.cat([p.down for p in layers]).bfloat16()
                ref = x @ weights.T
                with cuda_ops.share_input(x):
                    low = plan.qkv(x, layers)
                    self.assertTrue(all(t.is_contiguous() for t in low))
                    if mode == "shared_int8":
                        base = layers[0].base
                        q, s = cuda_ops._activation(x, base, base.scale)
                        a, ws = cuda_ops._encode(weights, base.scale, False, base.kernels, rotation)
                        expected = ((cuda_ops.int8_mm(q, a.T) * s) * ws.T).bfloat16().view_as(ref)
                    else:
                        expected = ref
                result = torch.cat(low, dim=-1)
                self.assertTrue(torch.equal(expected, result))
                self.assertLess((result.float() - ref.float()).norm() / ref.float().norm(), .04)
                self.assertEqual(report.used, int(rotation > 0))
                params = (x, *(p.down for p in layers))
                g = torch.randn_like(result)
                for a, b in zip(torch.autograd.grad(ref, params, g),
                                torch.autograd.grad(result, params, g), strict=True):
                    self.assertTrue(torch.equal(a, b))
                # Bypass version tracking, like a fused optimizer writing master storage.
                layers[1].down.data.neg_()
                with cuda_ops.share_input(x):
                    after = plan.qkv(x, layers)
                for n, a in enumerate(after):
                    self.assertTrue(torch.equal(a, -low[n] if n == 1 else low[n]))

    def test_real_fused_up_checkpoint_recompute_and_partial_target(self):
        for selected in ((), ("q", "v")):
            block, layers, report, plan = self.build("shared_int8", 256, selected=selected)
            x = torch.randn(1, 37, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
            self.assertEqual(block.qkv_plan is None, bool(selected))
            with patch.object(cuda_ops, "_encode_input", wraps=cuda_ops._encode_input) as enc:
                out = checkpoint(block.project_qkv, x, True, use_reentrant=False)
                self.assertEqual(enc.call_count, 1)
            self.assertEqual(plan.shared, len(selected) or 3)
            self.assertEqual(report.used, 1)
            sum(t.float().square().mean() for t in out).backward()
            for p in (x, *(w for layer in layers for w in (layer.up, layer.down))):
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)
            self.assertGreater(report.summary()["inverse"].get("decode", 0), 0)

    def test_split_fallback_and_short_inputs_match_the_cuda_epilogue(self):
        for rotation in (0, 256):
            block, layers, report, plan = self.build("shared_int8", rotation, rank=16)
            self.assertIsNotNone(plan.decoder)
            x = torch.randn(1, 7, 3072, device=self.device, dtype=torch.bfloat16)
            with cuda_ops.share_input(x):
                expected = plan.qkv(x, layers)
                first = plan.single(layers[0], x, None)[0]
                with patch.object(plan, "decoder", None):
                    fallback = plan.qkv(x, layers)
                    low = plan.single(layers[0], x, None)[0]
            self.assertTrue(torch.equal(first, low))
            for a, b in zip(expected, fallback, strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(report.used, int(bool(rotation)))

    def test_unshared_checkpoint_input_carries_codes_to_base(self):
        block, layers, report, plan = self.build("shared_int8", 256)
        x = torch.randn(1, 29, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        layer = layers[0]
        with patch.object(cuda_ops, "_encode_input", wraps=cuda_ops._encode_input) as enc:
            low = checkpoint(layer.prepare_input, x, use_reentrant=False)
            out = layer(x, reduced=low)
            self.assertEqual(enc.call_count, 1)
        out.float().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNotNone(layer.down.grad)
        self.assertGreaterEqual(plan.rotated, 1)
        self.assertEqual(plan.used, plan.shared)
        self.assertEqual(plan.used, report.used)
