"""Projection contract includes tensorwise scales, tails, ConvRot, and optional LoRA."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lp_trainer.kernels import int8_gemm as gemm
from lp_trainer.kernels.registry import allows
from lp_trainer.methods import lora_int8
from lp_trainer.models import cuda_ops, int8_kernels
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


class SelectionTests(unittest.TestCase):
    def test_direct_shape_filter_never_requests_a_compile_for_short_or_cpu_inputs(self):
        plan = gemm.Plan(torch.device("cuda"), print, True)
        scale = torch.ones(1024, 1)
        weight = torch.zeros(1024, 1024, dtype=torch.int8)
        with patch.object(plan, "_get", side_effect=AssertionError("unexpected compile")):
            for size in (255, 256):
                parts = weight[:size], weight, scale[:size], scale
                self.assertIsNone(plan.input_gradient(parts, SimpleNamespace(rotation=0)))
        self.assertEqual(plan.direct.summary()["fallbacks"], {"shape_policy": 1, "layout": 1})

    def test_limits(self):
        self.assertTrue(gemm._auto(4101, 3072, 16384, 32, False))
        self.assertFalse(gemm._auto(4101, 8192, 3072, 32, False))
        self.assertTrue(gemm._auto(4101, 8192, 3072, 32, True))
        self.assertFalse(gemm._auto(4101, 16384, 3072, 0, True))
        self.assertFalse(gemm._auto(128, 3072, 3072, 0, True))
        cfg = dict(runtime=dict(device="cuda", compute_mode="fast_int8"))
        self.assertTrue(allows(cfg, "int8_gemm"))
        cfg["runtime"]["int8_gemm"] = "legacy"
        self.assertFalse(allows(cfg, "int8_gemm"))
        self.assertTrue(allows(cfg, "int8_decode"))

    def test_build_is_optional_and_oom_is_never_hidden(self):
        events = []
        plan = gemm.Plan(torch.device("cuda"), lambda name, **kw: events.append(name), False)
        with patch.object(gemm, "_compile", side_effect=OSError("NVRTC")) as compile_kernel:
            self.assertIsNone(plan._get(32))
            self.assertIsNone(plan._get(32))
            self.assertEqual(compile_kernel.call_count, 1)
            self.assertEqual(events, ["warning"])
        with patch.object(gemm, "_compile", side_effect=torch.cuda.OutOfMemoryError()):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                plan._get(16)

    def test_host_and_capability_guard(self):
        with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)) as cap:
            self.assertIsNone(gemm.enable(None, torch.device("cpu"), {}, print))
            cap.assert_not_called()
            self.assertIsNone(gemm.enable(None, torch.device("cuda"), {}, lambda *a, **k: None))


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class GemmTests(unittest.TestCase):
    def setUp(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("SM80+")
        self.context = training_math(True)
        self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.plan = gemm.Plan(self.device, lambda *a, **kw: None, False)
        torch.manual_seed(218)

    def parts(self, rows, k, n, channel):
        codes = torch.randint(-127, 128, (rows, k), device=self.device, dtype=torch.int8)
        weight = torch.randint(-127, 128, (n, k), device=self.device, dtype=torch.int8)
        steps = torch.rand(rows, 1, device=self.device) * .007
        scale = torch.rand(n if channel else 1, 1, device=self.device) * .0002
        return codes, weight.T, steps, scale

    def test_tail_and_extreme_codes_exact_on_non_default_stream(self):
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            for m, k, n in ((1, 128, 128), (17, 192, 384), (127, 3072, 3072),
                            (128, 256, 128), (129, 8192, 3072), (449, 3072, 16384)):
                for channel in (True, False):
                    a, b, s, w = parts = self.parts(m, k, n, channel)
                    a[0].fill_(-128)
                    b[:, 0].fill_(-128)
                    acc = cuda_ops.int8_mm(a, b)
                    base = SimpleNamespace(rotation=0, kernels={})
                    for reverse in (True, False):
                        rng = torch.cuda.get_rng_state()
                        actual = self.plan.project(parts, base, reverse)
                        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), rng))
                        ref = cuda_ops._decode(acc, s, w, reverse, {})
                        self.assertTrue(torch.equal(actual, ref))
        stream.synchronize()
        self.assertEqual(self.plan.summary()["used"], 24)

    def test_lora_epilogue_rounds_base_before_adding(self):
        for rank in (16, 32, 64):
            codes, rhs, s, w = parts = self.parts(225, 3072, 3072, True)
            low = torch.randn(1, 225, rank, device=self.device, dtype=torch.bfloat16)
            up = torch.randn(3072, rank, device=self.device, dtype=low.dtype)
            plan = lora_int8._Plan(lora_int8._compile(self.device, rank), lambda *a, **kw: None)
            accum = cuda_ops.int8_mm(codes, rhs)
            ref = low.new_empty(225, 3072)
            lora_int8._launch(plan.kernel, accum, s, w, low.flatten(0, -2), up, ref, 2.5)
            with patch.object(lora_int8, "_matches_addmm", return_value=True):
                result = self.plan.project(parts, SimpleNamespace(kernels={}), False,
                                           (low, up, 2.5, plan), 232)
            self.assertTrue(torch.equal(result, ref))
            self.assertEqual(plan.fused_calls, 1)
        self.assertEqual(self.plan.summary()["adapted"], 3)

    def test_failed_lora_probe_preserves_native_addmm_and_validated_base_fusion(self):
        codes, rhs, s, w = parts = self.parts(418, 3072, 16384, True)
        low = torch.randn(2, 209, 32, device=self.device, dtype=torch.bfloat16)
        up = torch.randn(16384, 32, device=self.device, dtype=low.dtype)
        plan = lora_int8._Plan(lora_int8._compile(self.device, 32), lambda *a, **kw: None)
        ref = cuda_ops._decode(cuda_ops.int8_mm(codes, rhs), s, w, False, {})
        ref.addmm_(low.flatten(0, -2), up.T, alpha=4.)
        with patch.object(lora_int8, "_matches_addmm", return_value=False):
            actual = self.plan.project(parts, SimpleNamespace(kernels={}), False, (low, up, 4., plan))
        self.assertTrue(torch.equal(actual, ref))
        self.assertEqual((plan.fused_calls, plan.fallback_calls), (0, 1))
        self.assertEqual(self.plan.summary()["used"], 1)
        self.assertEqual(self.plan.summary()["adapted"], 0)
        self.assertEqual(self.plan.summary()["separate_addmm"], 1)
        # If the base also fails, leave both the raw fallback and its count
        # to the caller, with no successful arithmetic recorded here.
        other = gemm.Plan(self.device, lambda *a, **kw: None, False)
        with patch.object(gemm, "_probe", return_value=False):
            self.assertIsNone(other.project(parts, SimpleNamespace(kernels={}), False, (low, up, 4., plan)))
        self.assertEqual(other.summary()["used"], 0)
        self.assertEqual(plan.fallback_calls, 1)

    def test_wide_rank32_matches_full_blas_shape_with_nonzero_residual(self):
        # The configured BLAS, not a vendor/device name, decides whether the
        # K=16 or K=8 reduction order is usable.
        if torch.cuda.mem_get_info()[0] < 3 * 2**30:
            self.skipTest("wide BF16 equality check needs 3 GiB free")
        rows = 8376
        codes, rhs, s, w = parts = self.parts(rows, 256, 16384, True)
        low = torch.randn(2, rows // 2, 32, device=self.device, dtype=torch.bfloat16)
        up = torch.randn(16384, 32, device=self.device, dtype=low.dtype)
        plan = lora_int8._Plan(lora_int8._compile(self.device, 32), lambda *a, **kw: None)
        expected = cuda_ops._decode(cuda_ops.int8_mm(codes, rhs), s, w, False, {})
        expected.addmm_(low.flatten(0, -2), up.T, alpha=4.)
        rng = torch.cuda.get_rng_state()
        actual = self.plan.project(parts, SimpleNamespace(kernels={}), False, (low, up, 4., plan), 8514)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(plan.fused_calls + plan.fallback_calls, 1)
        self.assertEqual(self.plan.summary()["k8_calls"], int(bool(plan.narrow_shapes)))

    def test_inverse_convrot_and_real_projection_gradients(self):
        for width in (3072, 6144, 8192, 16384):
            weight = torch.randint(-127, 128, (3072, width), device=self.device, dtype=torch.int8)
            mod = FrozenProjection(weight, scale=torch.rand(3072, 1, device=self.device) * .0005, rotation=256)
            mod.kernels = cuda_ops.build_kernels(self.device, True, lambda *a, **k: None)
            int8_kernels.enable(mod, self.device, lambda *a, **k: None)
            grad = torch.randn(2, 67, 3072, device=self.device, dtype=torch.bfloat16)
            ref = cuda_ops.int8_product(grad, mod, True)
            mod.gemm_plan = self.plan
            actual = cuda_ops.int8_product(grad, mod, True)
            self.assertTrue(torch.equal(actual, ref))
        self.assertEqual(self.plan.summary()["backward"], 4)

    def test_direct_gradient_does_not_transpose_or_reload_paged_weight(self):
        for variant in ("plain", "mma", "butterfly"):
            for scalar in (True, False):
                weight = torch.randint(-128, 128, (1024, 3072), device=self.device, dtype=torch.int8)
                scale = torch.rand(1 if scalar else 1024, 1, device=self.device) * .0003
                mod = FrozenProjection(weight, scale=scale, rotation=0 if variant == "plain" else 256)
                noop = lambda *a, **kw: None
                mod.kernels = cuda_ops.build_kernels(self.device, True, noop)
                int8_kernels.enable(mod, self.device, noop, experimental=variant == "butterfly")
                if variant != "plain":
                    self.assertEqual(mod.kernels.get("convrot_impl"), variant)
                grad = torch.randn(1, 521, 1024, device=self.device, dtype=torch.bfloat16)
                reference = cuda_ops.int8_product(grad, mod, True)
                mod.gemm_plan = self.plan
                with (patch.object(cuda_ops, "_backward_weight", side_effect=AssertionError("full transpose")),
                      patch.object(mod, "stored_weight", wraps=mod.stored_weight) as get_weight):
                    self.assertTrue(torch.equal(reference, cuda_ops.int8_product(grad, mod, True)))
                    self.assertEqual(get_weight.call_count, 1)
        summary = self.plan.summary()
        self.assertEqual(summary["calls"], 6)
        self.assertEqual(summary["direct_input"]["used"], 6)
        self.assertEqual(summary["direct_input"]["signatures"], 3)

    def test_rejected_direct_load_reuses_codes_and_the_previous_projection(self):
        _, b, _, scale = self.parts(153, 1024, 1024, True)
        mod = FrozenProjection(b.T, scale=scale)
        mod.kernels = cuda_ops.build_kernels(self.device, True, lambda *a, **kw: None)
        dy = torch.randn(153, 1024, device=self.device, dtype=torch.bfloat16)
        reference = cuda_ops.int8_product(dy, mod, True)
        mod.gemm_plan = self.plan
        original = gemm._probe

        def reject(*args, **kwargs):
            return False if kwargs.get("direct") else original(*args, **kwargs)

        with (patch.object(gemm, "_probe", side_effect=reject) as probe,
              patch.object(mod, "stored_weight", wraps=mod.stored_weight) as weight,
              patch.object(cuda_ops, "_encode", wraps=cuda_ops._encode) as encode):
            for _ in range(2):
                self.assertTrue(torch.equal(reference, cuda_ops.int8_product(dy, mod, True)))
            self.assertEqual((probe.call_count, weight.call_count, encode.call_count), (2, 2, 2))
        summary = self.plan.summary()
        self.assertEqual((summary["used"], summary["calls"]), (2, 2))
        self.assertEqual(summary["direct_input"]["fallbacks"], {"mismatch": 2})

    def test_unsafe_layouts_and_probe_rejection(self):
        a, b, s, w = self.parts(64, 128, 128, True)
        base = SimpleNamespace(kernels={})
        for parts in ((a, b.T, s, w), (a, b, s.float()[:14], w), (a, b, s, w.double()),
                      (a, b[:, :-1], s, w[:-1]), (a, b, s, w[:2])):
            self.assertIsNone(self.plan.project(parts, base, False))
        with patch.object(gemm, "_probe", return_value=False) as probe:
            for _ in range(2):
                self.assertIsNone(self.plan.project((a, b, s, w), base, False))
            self.assertEqual(probe.call_count, 1)
        self.assertEqual(self.plan.summary()["fallbacks"], dict(layout=5, mismatch=2))
