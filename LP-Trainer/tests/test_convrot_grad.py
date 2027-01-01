"""The frozen ConvRot gradient and LoRA product each round to BF16 before addition."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lp_trainer.kernels import convrot_grad, lora_grad, nvfp4
from lp_trainer.methods import lora_int8
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.models import cuda_ops, int8_kernels
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


class ConvRotPolicy(unittest.TestCase):
    def test_compilation_failure_is_cached_and_oom_is_fatal(self):
        out = SimpleNamespace(shape=(129, 3072), is_cuda=True, is_contiguous=lambda: True,
                              dtype=torch.bfloat16, device=torch.device("cpu"), data_ptr=lambda: 0)
        low, down = torch.zeros(129, 16, dtype=torch.bfloat16), torch.zeros(16, 3072)
        plan = convrot_grad.Plan()
        with patch.object(convrot_grad, "_compile", side_effect=RuntimeError()) as build:
            for _ in range(2):
                self.assertFalse(plan.apply(out, low, down, False, None, None))
            build.assert_called_once()
            self.assertEqual(plan.dispatch.summary()["fallbacks"], {"compiler": 2})
        with patch.object(convrot_grad, "_compile", side_effect=torch.cuda.OutOfMemoryError):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                plan.apply(out, low, down, True, None, None)

    def test_misaligned_operand_and_unsupported_rank_fall_back_before_compile(self):
        out = SimpleNamespace(shape=(129, 3072), is_cuda=True, is_contiguous=lambda: True,
                              dtype=torch.bfloat16, device=torch.device("cpu"), data_ptr=lambda: 0)
        offset = torch.empty(129 * 16 + 1, dtype=torch.bfloat16)[1:].view(129, 16)
        plan = convrot_grad.Plan()
        with patch.object(convrot_grad, "_compile", side_effect=AssertionError):
            for low in (offset, torch.empty(129, 40, dtype=torch.bfloat16), torch.ones(129, 16)):
                self.assertFalse(plan.apply(out, low, torch.empty(low.size(1), 3072), False, None, None))
            self.assertEqual(plan.dispatch.summary()["fallbacks"], {"layout": 3})

    def test_short_nvfp4_fallback_restores_lora_exactly_once(self):
        plan = nvfp4.Plan(torch.device("cpu"), (None, None, None))
        frozen = SimpleNamespace(out_features=128, in_features=3072, training=True, rotation=256,
                                 nvfp4_plan=plan, lora_grad=Mock())
        dy, base = torch.ones(32, 128, dtype=torch.bfloat16), torch.ones(32, 3072, dtype=torch.bfloat16)
        with patch.object(cuda_ops, "_int8_result", return_value=base):
            self.assertIs(cuda_ops.int8_product(dy, frozen, True, lora=123), base)
        frozen.lora_grad.add_input.assert_called_once_with(base, 123)
        frozen.lora_grad.add_rotated.assert_not_called()


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
class NativeFusion(unittest.TestCase):
    def setUp(self):
        if (torch.version.hip or torch.cuda.get_device_capability()[0] not in (10, 12)
                or not callable(getattr(F, "scaled_mm", None))):
            self.skipTest("NVFP4 and PyTorch scaled_mm required")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.enterContext(torch.random.fork_rng(devices=[self.device.index]))
        self.enterContext(training_math(True))
        self.enterContext(torch.cuda.stream(torch.cuda.Stream(device=self.device)))
        self.plan = nvfp4.build(self.device)
        torch.manual_seed(123)

    def test_all_ranks_and_k8_probe_match_two_rounded_contributions(self):
        original = torch.cuda.get_rng_state(self.device)
        for rank, width, narrow in ((16, 3072, False), (32, 8192, False),
                                    (32, 8192, True), (64, 3072, False)):
            with self.subTest(rank=rank, width=width, narrow=narrow):
                fused = convrot_grad._compile(self.device, rank, narrow)
                add = lora_grad._compile(self.device, rank, narrow)
                self.assertTrue(convrot_grad._matches(self.device, width, rank, fused, self.plan.inverse, add))
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(self.device), original))

    def test_checkpoint_exact_gradients_and_layout_guard(self):
        for rotation in (0, 256):
            with self.subTest(rotation=rotation):
                self.check_projection(rotation)

    def check_projection(self, rotation):
        emit = Mock()
        kernels = cuda_ops.build_kernels(self.device, True, emit)
        codes = torch.randint(-127, 128, (3072, 3072), device=self.device, dtype=torch.int8)
        scale = torch.rand(3072, device=self.device) * .001
        base = FrozenProjection(codes, scale=scale, rotation=rotation)
        base.kernels = kernels
        layer = LoRALinear(base, 32, 128, self.device, 0.)
        layer.fused_add = True
        layer.up.data.normal_(std=.03)
        int8_kernels.enable(layer, self.device, emit, experimental=True)
        lora_int8.enable([layer], self.device, emit)
        self.plan.bind(SimpleNamespace(layers=[SimpleNamespace(proj=layer)]))
        x = torch.randn(1, 129, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(1, 3072, 129, device=self.device, dtype=x.dtype).transpose(1, 2)

        def run(mode):
            runtime = dict(kernel_mode=mode, nvfp4_backward=True)
            plan = lora_grad.enable([layer], self.device, runtime, emit)
            y = checkpoint(layer, x, use_reentrant=False)
            result = torch.autograd.grad(y, (x, layer.down, layer.up), dy)
            return result, plan.summary()

        expected, auto = run("auto")
        self.assertNotIn("nvfp4_inverse", auto)
        actual, report = run("experimental")
        with patch.object(convrot_grad, "_matches", return_value=False):
            fallback, failed = run("experimental")
        for ref, got, rejected in zip(expected, actual, fallback, strict=True):
            self.assertTrue(torch.equal(ref, got))
            self.assertTrue(torch.equal(ref, rejected))
        if rotation:
            self.assertEqual(report["nvfp4_inverse"]["used"], 1)
            self.assertEqual(failed["nvfp4_inverse"]["fallbacks"], {"mismatch": 1})
        else:
            self.assertNotIn("nvfp4_inverse", report)
