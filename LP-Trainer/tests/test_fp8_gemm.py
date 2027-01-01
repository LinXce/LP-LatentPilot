"""Run-local FP8 precision contracts. CUDA cases use small synthetic projections only."""
import os
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lp_trainer.kernels import fp8_gemm, hardware
from lp_trainer.models import cuda_ops, fp8_ops
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


class Dispatch(unittest.TestCase):
    def test_cpu_and_disabled_do_not_compile(self):
        with patch.object(fp8_gemm, "_product") as compile_kernel:
            for device, mode in (("cpu", "full"), ("cuda", "off")):
                self.assertIsNone(fp8_gemm.enable(nn.Identity(), torch.device(device), mode, print))
            compile_kernel.assert_not_called()

    def test_nonmatching_projection_types_and_fatal_memory_failures(self):
        scale = torch.ones(1)
        weight = torch.empty((1024, 1024), dtype=torch.float8_e4m3fn)
        self.assertTrue(fp8_gemm._eligible(FrozenProjection(weight, scale=scale)))
        for kwargs in ({}, {"scale": scale, "rotation": 256}, {"scale": scale, "embedding": True},
                       {"scale": torch.ones(2)}):
            self.assertFalse(fp8_gemm._eligible(FrozenProjection(weight, **kwargs)))
        messages = []

        def emit(_, **data):
            messages.append(data["message"])

        def fail(error):
            def build():
                raise error
            return build

        self.assertIsNone(fp8_gemm._checked(emit, "编译", fail(RuntimeError()), "fallback"))
        self.assertIn("fallback", messages[0])
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            fp8_gemm._checked(emit, "编译", fail(torch.cuda.OutOfMemoryError()), "fallback")


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and hardware.fp8_gemm(torch.cuda.get_device_capability()), "LP_TEST_CUDA=1 and SM 8.9+")
class Fp8Cuda(unittest.TestCase):
    def setUp(self):
        self.enterContext(training_math(True))
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.messages = []
        torch.manual_seed(87)

    def emit(self, event, **data):
        self.messages.append((event, data))

    def random(self, *shape):
        return torch.randn(*shape, device=self.device, dtype=torch.bfloat16)

    def layer(self, dtype, scalar=False):
        weight = self.random(1024, 1536).float() / 32
        if scalar:
            scale = torch.tensor([[.001]], device=self.device)
        else:
            bound = 448 if dtype == torch.float8_e4m3fn else 57344
            scale = weight.abs().amax(1, keepdim=True) / bound
        return FrozenProjection((weight / scale).to(dtype), scale=scale)

    def test_live_row_encoders_all_widths_tiny_zero_and_nonfinite(self):
        for scaled in (False, True):
            kernel = fp8_ops.encoder(self.device, scaled)
            for width in fp8_ops.WIDTHS:
                x = self.random(7, width)
                x[0].zero_()
                x[1].mul_(1.e-19)
                x[-1, -1] = float("nan")
                scale = torch.rand(width, 1, device=self.device) / 64 if scaled else None
                codes, steps = fp8_ops.encode(kernel, x, scale)
                values = x[:-1].float()
                if scale is not None:
                    values *= scale.T
                ref = values.abs().amax(1, keepdim=True).clamp_min_(1.e-30).div_(448)
                self.assertTrue(torch.equal(steps[:-1], ref))
                self.assertFalse(torch.isfinite(steps[-1]).item())
                expected = (values / ref).to(torch.float8_e4m3fn)
                self.assertTrue(torch.equal(codes[:-1].view(torch.uint8), expected.view(torch.uint8)))

    def reference(self, x, weight, scale):
        values = x.view(-1, x.size(-1)).float()
        step = values.abs().amax(1, keepdim=True).clamp_min_(1.e-30).div_(448)
        codes = (values / step).to(torch.float8_e4m3fn)
        one = torch.ones(1, device=self.device)
        # Check MMA against identical bytes; comparison with BF16 activation is a separate error measure.
        ref = torch._scaled_mm(codes, weight.T, one, one, out_dtype=torch.float32)
        return (ref * step * scale).bfloat16().view(*x.shape[:-1], weight.size(0))

    def test_forward_backward_mixed_formats_and_both_transpose_paths(self):
        with torch.cuda.stream(torch.cuda.Stream(device=self.device)):
            layers = nn.ModuleList(self.layer(d, scalar) for d in (torch.float8_e4m3fn, torch.float8_e5m2)
                                  for scalar in (False, True))
            before = torch.cuda.get_rng_state()
            plan = fp8_gemm.enable(layers, self.device, "full", self.emit)
            self.assertIsNotNone(plan, self.messages)
            self.assertTrue(torch.equal(before, torch.cuda.get_rng_state()))
            self.assertEqual(len(plan.direct), 2, self.messages)
            for layer in layers:
                x = self.random(1, 513, 1536).requires_grad_()
                dy = self.random(1, 513, 1024).mul_(.0001)
                y = layer(x)
                dx = torch.autograd.grad(y, x, dy)[0]
                scale = layer.scale.T
                grad = dy if scale.numel() == 1 else dy.float() * scale
                ref = self.reference(grad, layer.weight.T.contiguous(), scale if scale.numel() == 1 else 1.)
                self.assertTrue(torch.equal(dx, ref))
                self.assertTrue(torch.equal(y, self.reference(x, layer.weight, scale)))
                with patch.dict(plan.direct, clear=True):
                    self.assertTrue(torch.equal(torch.autograd.grad(layer(x), x, dy)[0], ref))
            self.assertEqual(plan.summary()["direct"], 4)
            self.assertEqual(plan.summary()["backward"], 8)
            torch.cuda.current_stream().synchronize()

    def test_streamed_gradient_scalar_and_channel_steps_with_single_row_tail(self):
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            for scalar in (True, False):
                layer = self.layer(dtype, scalar)
                plan = fp8_gemm.enable(layer, self.device, "full", self.emit)
                plan.gradient_rows = 256
                dy = self.random(513, 1024)
                actual = plan._stream_gradient(dy, layer.weight, layer.scale, not scalar)
                expected = plan.compute(dy, layer, True)
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(plan.summary()["backward"], 2)
                self.assertEqual(plan.summary()["streamed"], 1)

    def test_autograd_bf16_input_gradient_sharing_and_sampling_bypass(self):
        layer = self.layer(torch.float8_e4m3fn)
        plan = fp8_gemm.enable(layer, self.device, "forward", self.emit)
        x = self.random(1, 513, 1536).requires_grad_()
        dy = self.random(1, 513, 1024)
        with cuda_ops.share_input(x):
            y = layer(x)
            self.assertTrue(torch.equal(layer(x), y))
            with torch.no_grad():
                x.neg_()
            self.assertTrue(torch.equal(layer(x), -y))
        weight = layer.matrix(x.device, x.dtype)
        self.assertTrue(torch.equal(torch.autograd.grad(y, x, dy)[0], dy @ weight))
        self.assertEqual(plan.shared, 1)
        small = x[:, :16]
        self.assertTrue(torch.equal(layer(small), nn.functional.linear(small, weight)))
        self.assertEqual(plan.summary()["fallbacks"], {"rows": 1})
        with torch.no_grad():
            self.assertTrue(torch.equal(layer(x), nn.functional.linear(x, weight)))
        layer.eval()
        self.assertTrue(torch.equal(layer(x), nn.functional.linear(x, weight)))
        self.assertEqual(plan.summary()["calls"], 4)
        self.assertEqual(plan.backward, 0)
