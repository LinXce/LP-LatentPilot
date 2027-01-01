"""Group-coded weights must never be passed to INT8 GEMM before expansion."""

import os
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lp_service.projection_choices import adjustment
from lp_trainer.kernels import gemm_order, grouped_gemm, hardware, registry, stats
from lp_trainer.models import cuda_ops, int8_ops, w4_decode
from lp_trainer.models.quant import FrozenProjection, unpack_w4, unpack_w6
from lp_trainer.runtime import training_math

from tests.test_w4_decode import projection, six_bit


class GroupedConfig(unittest.TestCase):
    def test_only_calibrated_wave_layouts(self):
        self.assertEqual(gemm_order.gradient_rows(None), 0)
        self.assertEqual(gemm_order.gradient_rows(gemm_order.Hardware(84, 64 << 20, 84)), 0)
        self.assertEqual(gemm_order.gradient_rows(gemm_order.Hardware(84, 64 << 20, 168)), 1792)

    def test_header_only_and_safe_repair(self):
        runtime = dict(device="cuda", compute_mode="fast_bf16", base_storage="native")
        part = dict(projection_formats={"W6A8 ConvRot": 4, "BF16": 2})

        def status(sm=(8, 6)):
            return registry.candidates(dict(runtime=runtime, training={}), part, capability=sm)["grouped_gemm"]

        self.assertEqual(status(), "disabled")
        runtime["grouped_gemm"] = "forward"
        self.assertEqual(status(), "candidate")
        self.assertEqual(status((7, 5)), "device")
        self.assertIsNone(adjustment(part["projection_formats"], runtime, "manual"))
        part["projection_formats"] = {"W4A8 ConvRot": 2}
        self.assertEqual(status(), "candidate")
        part["projection_formats"] = {"NVFP4": 4}
        self.assertEqual(status(), "no_grouped")
        self.assertEqual(adjustment(part["projection_formats"], runtime, "manual")["values"],
                         {"runtime.grouped_gemm": "off"})
        runtime.update(compute_mode="fast_int8")
        self.assertEqual(status(), "mode")

    def test_disabled_never_compiles(self):
        with patch.object(cuda_ops, "build_kernels") as build:
            for mode, device in (("off", "cuda:0"), ("forward", "cpu")):
                self.assertIsNone(grouped_gemm.enable(nn.Identity(), torch.device(device), mode, print))
            build.assert_not_called()


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and hardware.native_bf16(torch.cuda.get_device_capability()), "LP_TEST_CUDA=1 and SM 8+")
class GroupedCuda(unittest.TestCase):
    def setUp(self):
        self.enterContext(training_math(True))
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.events = []
        torch.manual_seed(637)

    def emit(self, event, **data):
        self.events.append((event, data))

    def layer(self, make, *, compact=False, width=1024):
        layer = make(1024, width, compact=compact)
        layer.rotation = 256
        if not compact:
            layer.to(self.device)
        self.assertEqual(w4_decode.enable(layer, self.device, dict(compute_mode="fast_bf16"), self.emit,
                                          scope="transformer"), 1)
        return layer

    def random(self, *shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=self.device)

    def test_both_formats_and_host_match_independent_int8_grid(self):
        layers = nn.ModuleList([self.layer(projection), self.layer(six_bit, compact=True)])
        plan = grouped_gemm.enable(layers, self.device, "full", self.emit)
        x = self.random(3, 203, 1024).requires_grad_()
        dy = self.random(*x.shape)
        for m in layers:
            with self.subTest(bits=m.w4_decoder.bits):
                c, r = m.weight.to(self.device), m.relative.to(self.device)
                grid = unpack_w4(c, r, m.levels) if m.levels is not None else unpack_w6(c, r)
                ref = FrozenProjection(grid.to(torch.int8), scale=m.scale.to(self.device), rotation=256)
                ref.kernels = plan.kernels
                y = m(x)
                self.assertTrue(torch.equal(y, ref(x)))
                dx, = torch.autograd.grad(y, x, dy)
                dref, = torch.autograd.grad(ref(x), x, dy)
                self.assertTrue(torch.equal(dx, dref))
        self.assertEqual(plan.summary()["forward"], 2)
        self.assertEqual(plan.summary()["backward"], 2)

    def test_forward_only_original_dx_share_qkv_scope_and_bypass_inference(self):
        m = self.layer(six_bit, width=3072)
        x = self.random(600, 3072).requires_grad_()
        dy = self.random(600, 1024)
        original = m(x)
        grad, = torch.autograd.grad(original, x, dy)
        plan = grouped_gemm.enable(m, self.device, "forward", self.emit)
        with cuda_ops.share_input(x):
            out = m(x)
            self.assertTrue(torch.equal(out, m(x)))
            m(x.clone())
        dx, = torch.autograd.grad(out, x, dy)
        self.assertTrue(torch.equal(dx, grad))
        with torch.no_grad():
            self.assertTrue(torch.equal(original, m(x)))
        self.assertTrue(torch.equal(original, m(int8_ops.rotate_groups(x, 256), pre_rotated=True)))
        self.assertTrue(torch.equal(original, m.eval()(x)))
        m.train()
        m(x[:511])
        self.assertEqual(plan.summary(), dict(used=3, calls=4, forward=3, backward=0, shared=1,
                                             fallbacks={"layout": 1}))
        self.assertEqual(stats.dispatch_metrics({"grouped_gemm": plan.summary()})["op_grouped_gemm_used"], 3)

    def test_one_row_tail_streams_without_rounding_or_double_counting(self):
        m = self.layer(six_bit, width=3072)
        plan = grouped_gemm.enable(m, self.device, "full", self.emit)
        gemm = plan.gemm
        gemm.gradient_rows = 384
        dy = self.random(769, 1024)
        w = plan.decoders[6].matrix(m, self.device)
        scale = m.scale
        for base in (plan.plain, plan):
            if base.rotation and not int8_ops.has_inverse(base.kernels, m.in_features, base.rotation):
                continue
            codes, steps = cuda_ops._encode(dy, scale, True, base.kernels)
            ref = gemm.input_gradient((codes, w, steps, scale), base)
            before = gemm.backward
            actual = gemm.stream_gradient(dy, w, scale, base)
            self.assertTrue(torch.equal(actual, ref))
            self.assertEqual(gemm.backward, before + 1)
        self.assertGreater(gemm.streamed, 0)
        self.assertEqual(plan.summary()["streamed"], gemm.streamed)

    def test_rejected_gemm_returns_original_gradients_and_lora_math(self):
        m = self.layer(six_bit)
        x = self.random(640, 1024).requires_grad_()
        dy = self.random(*x.shape)
        down = self.random(1024, 32).requires_grad_()
        up = self.random(32, 1024).requires_grad_()

        def run():
            y = m(x) + (x @ down) @ up
            return y, *torch.autograd.grad(y, (x, down, up), dy)

        ref = run()
        plan = grouped_gemm.enable(m, self.device, "full", self.emit)
        with patch.object(plan.gemm, "project", return_value=None):
            self.assertTrue(all(torch.equal(u, v) for u, v in zip(ref, run())))
        with patch.object(plan.gemm, "input_gradient", return_value=None):
            self.assertTrue(all(torch.equal(u, v) for u, v in zip(ref[1:], run()[1:])))
        y, dx, ddown, dup = run()
        self.assertTrue(torch.isfinite(y).all() and torch.isfinite(dx).all())
        self.assertTrue(torch.equal(ddown, ref[2]) and torch.equal(dup, ref[3]))
        self.assertEqual(plan.summary()["fallbacks"], {"gemm": 2})
