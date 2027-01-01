"""High-value channels stay in the base prediction and in the ordinary LoRA gradient."""
import os
import unittest
from unittest.mock import patch

import torch

from lp_trainer.files import UserError
from lp_trainer.kernels import int8_gemm, moss_split as split
from lp_trainer.kernels.registry import allows
from lp_trainer.kernels.stats import dispatch_metrics
from lp_trainer.methods import lora_int8
from lp_trainer.models import cuda_ops
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


def noop(*args, **kwargs):
    pass


class SplitTests(unittest.TestCase):
    def test_explicit_unrotated_base_lora_only(self):
        cfg = dict(runtime=dict(device="cuda", compute_mode="fast_int8"),
                   components=dict(base_model="moss_image_base", adapter="lora"))
        self.assertFalse(allows(cfg, "moss_int8_split"))
        cfg["runtime"]["moss_int8_split"] = True
        self.assertTrue(allows(cfg, "moss_int8_split"))
        for section, key, value in (("components", "base_model", "moss_image_sft"),
                                    ("components", "base_model", "anima"),
                                    ("components", "adapter", "lokr"), ("lora", "dora", True),
                                    ("runtime", "device", "cpu"), ("runtime", "compute_mode", "fast_bf16"),
                                    ("runtime", "kernel_mode", "legacy")):
            other = {**cfg, section: {**cfg.get(section, {}), key: value}}
            self.assertFalse(allows(other, "moss_int8_split"))

    def test_high_only_and_ordinary_rows_including_noncontiguous_inputs(self):
        x = torch.zeros(3, 6144, dtype=torch.bfloat16)[:, ::2]
        x[1, 42], x[1, 1356] = 128, -256
        x[2].copy_(x[1])
        x[2, 12] = .125
        original = x.clone()
        codes, steps, high = split.encode(x)
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(high, original[:, split.CHANNELS].float()))
        self.assertTrue((steps > 0).all())
        self.assertEqual(torch.count_nonzero(codes), 1)
        self.assertEqual(codes[2, 12], 127)
        columns = torch.tensor([[1, -1], [-128, 3]], dtype=torch.int8)
        scale = torch.tensor([[.5], [2.]])
        acc = torch.zeros(3, 2, dtype=torch.int32)
        actual = split.decode(acc, steps, scale, high, columns)
        self.assertTrue(torch.equal(actual, ((high @ columns.float().T) * scale.T).bfloat16()))
        x[1, 42] = torch.nan
        self.assertTrue(torch.isnan(split.encode(x)[2][1, 0]))
        with self.assertRaises(UserError):
            split.encode(x[:, :-1])

    def test_tiled_fallback_keeps_full_gradient_and_no_alias_to_shared_input(self):
        torch.manual_seed(76)
        weight = torch.randint(-127, 128, (32, 3072), dtype=torch.int8)
        base = FrozenProjection(weight, scale=torch.rand(32, 1) * .001)
        base.kernels = {}
        x = torch.randn((1, 67, 3072), dtype=torch.bfloat16)
        x[..., 42] = 160
        x[..., 1356] = -96
        x.requires_grad_()
        grad = torch.randn((1, 67, 32), dtype=x.dtype)
        plan = split.Plan(None)
        plan.hits[35] = 0
        with patch.object(cuda_ops, "int8_mm", side_effect=lambda a, b: a.int() @ b.int()), cuda_ops.share_input(x):
            expected_dx, = torch.autograd.grad(base(x), x, grad)
            original = cuda_ops._activation(x, base, base.scale)
            base.channel_split = split.Projection(plan, 35, split._pair(weight))
            out = base(x)
            actual_dx, = torch.autograd.grad(out, x, grad)
            self.assertIs(original, cuda_ops._activation(x, base, base.scale))
        self.assertTrue(torch.equal(expected_dx, actual_dx))
        self.assertGreater(actual_dx[..., 42].abs().sum().item(), 0)
        self.assertEqual(plan.summary()["tiled"], 1)
        metrics = dispatch_metrics({"moss_int8_split": plan.summary()})
        self.assertEqual(metrics["op_moss_int8_split_tiled"], 1)
        self.assertEqual(metrics["op_moss_int8_split_fused"], 0)
        codes, steps, high = split.encode(x.detach())
        restored = codes.float() * steps
        restored[:, split.CHANNELS] = high
        ref = ((restored @ weight.T.float()) * base.scale.T).bfloat16()
        torch.testing.assert_close(out[0], ref, atol=.002, rtol=.008)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class SplitCudaTests(unittest.TestCase):
    def test_fused_projection_matches_tiled_for_both_weight_layouts_and_lora(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("SM80+")
        device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(328)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream), training_math(True):
            kernels = cuda_ops.build_kernels(device, True, noop)
            kernel = split._compile(device)
            rng = torch.cuda.get_rng_state()
            self.assertTrue(split._check_encoder(kernel, device, kernels))
            self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
            for rows, scales, adapted in ((1, 1, False), (129, 2048, False), (253, 2048, True)):
                x = torch.randn((1, rows, 3072), device=device, dtype=torch.bfloat16)
                x[..., 42] *= 50
                x[..., 1356] -= 37
                x.requires_grad_()
                weight = torch.randint(-128, 128, (2048, 3072), dtype=torch.int8, device=device)
                base = FrozenProjection(weight, scale=torch.rand(scales, 1, device=device) * .0003)
                base.kernels = kernels
                base.gemm_plan = int8_gemm.Plan(device, noop, False)
                plan = split.Plan(kernel)
                plan.hits[35] = 0
                base.channel_split = split.Projection(plan, 35, split._pair(weight))
                ref = split.encode(x.detach(), None, kernels)
                for a, b in zip(split.encode(x.detach(), kernel), ref):
                    self.assertTrue(torch.equal(a, b))
                q, s, h = ref
                expected = split.decode(cuda_ops.int8_mm(q, weight.T), s, base.scale, h, split._pair(weight))
                if adapted:
                    low = torch.randn((rows, 32), device=device, dtype=x.dtype, requires_grad=True)
                    up = torch.randn((2048, 32), device=device, dtype=x.dtype, requires_grad=True)
                    adapter = lora_int8._Plan(lora_int8._compile(device, 32), noop)
                    shared = cuda_ops._encode(x.detach(), base.scale, False, kernels)
                    actual = lora_int8.fused(x, x.view_as(x), low, up, base, 4., adapter, activation=shared)
                    expected.addmm_(low.detach(), up.detach().T, alpha=4.)
                    dy = torch.randn_like(actual)
                    dx, dl, du = torch.autograd.grad(actual, (x, low, up), dy)
                    self.assertTrue(torch.equal(dx, cuda_ops.int8_product(dy, base, True)))
                    self.assertTrue(torch.equal(dl, (dy[0] @ up) * 4))
                    self.assertTrue(torch.equal(du, (dy[0].T @ low) * 4))
                else:
                    actual = base(x)
                self.assertTrue(torch.equal(expected, actual[0]))
                self.assertEqual(plan.summary()["fused"], 1, base.gemm_plan.summary())
                base.gemm_plan = None
                if adapted:
                    tiled = lora_int8.fused(x, x.view_as(x), low, up, base, 4., adapter, activation=shared)
                else:
                    tiled = base(x)
                self.assertIsNotNone(plan.decoder)
                self.assertEqual(plan.summary()["tiled"], 1)
                self.assertTrue(torch.equal(expected, tiled[0]))
        stream.synchronize()
