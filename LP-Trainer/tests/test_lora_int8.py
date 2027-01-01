"""Compare the fused INT8 base + LoRA output against the usual BF16 addmm."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from lp_trainer.kernels import lora_grad
from lp_trainer.methods import lora_int8
from lp_trainer.methods.lora import LoRABinding, LoRALinear
from lp_trainer.models import cuda_ops, int8_kernels
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


class LoRASelectionTests(unittest.TestCase):
    def test_second_reduction_is_shape_local_and_keeps_strict_rejection(self):
        primary, alternate = object(), object()
        plan = lora_int8._Plan(primary, lambda *a, **kw: None)
        wide = SimpleNamespace(shape=(8376, 16384), device="cuda", is_cuda=True)
        other = SimpleNamespace(shape=(4192, 16384), device="cuda", is_cuda=True)
        with (patch.object(lora_int8, "_matches_addmm", side_effect=[False, True, True, False, False]) as check,
              patch.object(lora_int8, "_compile", return_value=alternate) as build):
            self.assertTrue(plan.accepts(None, wide, 32, 4.))
            self.assertTrue(plan.accepts(None, wide, 32, 4.))
            self.assertIs(plan.kernel_for(wide, 4.), alternate)
            self.assertTrue(plan.accepts(None, other, 32, 4.))
            self.assertIs(plan.kernel_for(other, 4.), primary)
            self.assertFalse(plan.accepts(None, wide, 32, 2.))
            self.assertEqual(check.call_count, 5)
            build.assert_called_once_with("cuda", 32, True)
        self.assertEqual((plan.fused_calls, plan.fallback_calls), (3, 1))

    def test_unavailable_second_reduction_does_not_mask_out_of_memory(self):
        wide = SimpleNamespace(shape=(8416, 16384), device="cuda", is_cuda=True)
        with patch.object(lora_int8, "_matches_addmm", return_value=False):
            with patch.object(lora_int8, "_compile", side_effect=OSError()) as build:
                plan = lora_int8._Plan(object(), lambda *a, **kw: None)
                for alpha in (1., 4.):
                    self.assertFalse(plan.accepts(None, wide, 32, alpha))
                build.assert_called_once()
            with (patch.object(lora_int8, "_compile", side_effect=torch.cuda.OutOfMemoryError()),
                  self.assertRaises(torch.cuda.OutOfMemoryError)):
                lora_int8._Plan(object(), None).accepts(None, wide, 32, 4.)

    def test_report_counts_shared_plans_once_and_limits_fallback_examples(self):
        events = []

        def emit(name, **data):
            events.append((name, data))

        plan = lora_int8._Plan(123, emit)
        shared = SimpleNamespace(int8_up=(16, plan))
        binding = SimpleNamespace(run=SimpleNamespace(emit=emit),
                                  targets={"q": shared, "k": shared, "v": SimpleNamespace(int8_up=None)})
        with patch.object(lora_int8, "_matches_addmm", side_effect=[False, False, True]) as probe:
            for rows in (100, 100, 101, 113, 113):
                self.assertEqual(plan.accepts(None, torch.empty((rows, 64)), 16, 2.), rows == 113)
            self.assertEqual(probe.call_count, 3)
        LoRABinding.report_execution(binding)
        self.assertEqual([key for key, _ in events], ["lora_up_fallback", "lora_up_summary"])
        self.assertEqual(events[-1][1], dict(decisions=3, fused_calls=2, fallback_calls=3))

    def test_late_gradient_layout_rejection_counts_once_and_limits_examples(self):
        plan = lora_grad.Plan({16: object()})
        weight = torch.ones((16, 128))
        grad = torch.ones((17, 16), dtype=torch.bfloat16)
        dx = torch.ones((128, 17), dtype=torch.bfloat16).T
        with patch.object(lora_grad, "_matches", return_value=True):
            plan.add_input(dx, plan.prepare(grad, weight))
        self.assertTrue(torch.all(dx == 17))
        self.assertEqual(plan.summary(), dict(signatures=1, calls=1, used=0, fallbacks={"layout": 1}))
        with patch.object(lora_grad, "_matches", return_value=False):
            for rows in range(18, 24):
                low = torch.ones((rows, 16), dtype=torch.bfloat16)
                plan.add_input(torch.zeros((rows, 128), dtype=low.dtype), plan.prepare(low, weight))
        self.assertEqual(plan.summary()["fallbacks"], {"layout": 1, "mismatch": 6})
        self.assertEqual(plan.summary()["mismatch_shapes"],
                         [dict(rows=r, columns=128, rank=16) for r in range(18, 21)])

    def test_rank_filter_compile_failure_and_cpu(self):
        base = FrozenProjection(torch.ones(2048, 128, dtype=torch.int8), scale=torch.ones(1))
        base.kernels = {"quantize": object()}
        layers = [LoRALinear(base, r, r, "cpu", 0.) for r in (4, 16, 32, 16, 48)]
        events = []

        def emit(name, **kwargs):
            events.append((name, kwargs))

        device = torch.device("cuda")
        with patch.object(lora_int8, "_compile", side_effect=[AttributeError("no JIT"), 99]) as compiler:
            lora_int8.enable(layers, torch.device("cpu"), emit)
            compiler.assert_not_called()
            lora_int8.enable(layers, device, emit)
            self.assertEqual(compiler.call_count, 2)
        self.assertEqual(events[0][0], "warning")
        self.assertEqual(events[1], ("lora_up", {"projections": 1, "ranks": [32]}))
        self.assertEqual([p.int8_up and p.int8_up[0] for p in layers], [None, None, 32, None, None])
        self.assertEqual(layers[2].int8_up[1].kernel, 99)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
class LoRAEpilogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            raise unittest.SkipTest("native CUDA SM80+ required")
        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.kernels = cuda_ops.build_kernels(cls.device, True, lambda *a, **k: None)
        if not cls.kernels:
            raise unittest.SkipTest("NVRTC unavailable")

    def setUp(self):
        torch.manual_seed(6703)
        self.enterContext(training_math(True))

    def layer(self, rank, width, rotation, channels, dropout=0.):
        q = torch.randint(-125, 125, (width, 3072), device=self.device, dtype=torch.int8)
        scales = torch.rand(width if channels else 1, device=self.device) * 0.0007
        base = FrozenProjection(q, scale=scales, rotation=rotation)
        base.kernels = self.kernels
        layer = LoRALinear(base, rank, rank * 1.25, self.device, dropout)
        layer.fused_add = True
        layer.up.data.normal_(std=.17)
        int8_kernels.enable(layer, self.device, lambda *a, **k: None)
        lora_int8.enable([layer], self.device, lambda *a, **k: None)
        self.assertIsNotNone(layer.int8_up)
        return layer

    def compare(self, layer, rows, recompute=False, input_grad=True):
        x = torch.randn((1, rows, 3072), dtype=torch.bfloat16, device=self.device,
                        requires_grad=input_grad)
        dy = torch.randn((1, layer.base.out_features, rows), dtype=x.dtype, device=self.device).transpose(1, 2)

        def run():
            torch.manual_seed(97531)
            y = checkpoint(layer, x, use_reentrant=False) if recompute else layer(x)
            params = (layer.down, layer.up) + ((x,) if input_grad else ())
            return (y.detach(), *torch.autograd.grad(y, params, dy))

        original = x.detach().clone()
        frozen = layer.base.weight.clone()
        with patch.object(layer, "int8_up", None):
            expected = run()
        with patch.object(lora_int8.Up, "apply", wraps=lora_int8.Up.apply) as call:
            results = run()
            self.assertGreaterEqual(call.call_count, 1)
        for actual, ref in zip(results, expected, strict=True):
            self.assertEqual(actual.dtype, ref.dtype)
            self.assertEqual(actual.shape, ref.shape)
            diff = (actual.float() - ref.float()).norm() / ref.float().norm()
            self.assertLess(diff.item(), .004)
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(layer.base.weight, frozen))
        self.assertIsNone(layer.base.weight.grad)

    def test_uneven_rows_scalar_and_channel_scales_grouped_ranks(self):
        for rank, width, rows, rotation, channels in (
            (16, 2048, 1, 0, True), (32, 3072, 17, 256, False),
            (64, 6144, 65, 256, True), (32, 16384, 127, 0, False)
        ):
            with self.subTest(rank=rank, width=width, rows=rows):
                self.compare(self.layer(rank, width, rotation, channels), rows)

    def test_wide_gate_tiling_padded_tail_native_fallback_and_capacity(self):
        layer = self.layer(32, 16384, 256, True)
        # Force a single-row final tile. Compare against a complete integer
        # product and the same epilogue, including the full-shape addmm fallback.
        rows = 1281
        x = torch.randn(1, rows, 3072, device=self.device, dtype=torch.bfloat16)
        layer.cache_rows = rows + 64
        with torch.no_grad():
            low = layer.reduce_input(x)
            up = layer.up.bfloat16()
            codes, rhs, steps, scale = cuda_ops.int8_operands(x, layer.base, False)
            raw = cuda_ops.int8_mm(codes, rhs)
        plan = layer.int8_up[1]
        for fused in (True, False):
            expected = torch.empty((rows, 16384), dtype=x.dtype, device=self.device)
            if fused:
                lora_int8._launch(plan.kernel, raw, steps, scale, low, up, expected, layer.scale)
            else:
                expected = cuda_ops._decode(raw, steps, scale, False, layer.base.kernels)
                expected.addmm_(low[0], up.T, alpha=layer.scale)
            with patch.object(plan, "accepts", return_value=fused), \
                    patch.object(cuda_ops, "int8_mm", wraps=cuda_ops.int8_mm) as mm:
                actual = layer(x)
            self.assertEqual([c.args[0].size(0) for c in mm.call_args_list], [640, 640, 1])
            self.assertTrue(torch.equal(actual[0], expected))
            self.assertEqual(actual.untyped_storage().nbytes(), (rows + 64) * 16384 * 2)
            # Low-memory operation also eliminates unused BF16 padding.
            with patch.object(layer.base, "low_vram", True), patch.object(plan, "accepts", return_value=fused), \
                    patch.object(cuda_ops, "int8_mm", wraps=cuda_ops.int8_mm) as mm:
                compact = layer(x)
            self.assertEqual([c.args[0].size(0) for c in mm.call_args_list], [256] * 5 + [1])
            self.assertTrue(torch.equal(compact[0], expected))
            self.assertEqual(compact.untyped_storage().nbytes(), rows * 16384 * 2)
        layer.cache_rows = 8192
        self.assertEqual(layer(x).untyped_storage().nbytes(), rows * 16384 * 2)
        self.compare(layer, rows)

    def test_checkpoint_replay_dropout_and_frozen_prefix(self):
        layer = self.layer(32, 3072, 256, True, .15)
        self.compare(layer, 129, recompute=True)
        self.compare(layer, 35, recompute=True, input_grad=False)

    def test_probe_cached_between_layers_and_native_fallback_moves_no_rng(self):
        layers = [self.layer(32, 3072, 256, True) for _ in range(2)]
        events = []
        lora_int8.enable(layers, self.device, lambda name, **kw: events.append((name, kw)))
        self.assertIs(layers[0].int8_up[1], layers[1].int8_up[1])
        x = torch.randn((2, 35, 3072), device=self.device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        before = torch.cuda.get_rng_state(self.device)
        with patch.object(lora_int8, "_matches_addmm", return_value=False) as probe:
            for layer in layers:
                def run(current=layer):
                    y = current(x)
                    return (y, *torch.autograd.grad(y, (x, current.up, current.down), dy))
                result = run()
                with patch.object(layer, "int8_up", None):
                    expected = run()
                for got, ref in zip(result, expected, strict=True):
                    torch.testing.assert_close(got, ref, atol=0, rtol=0)
            self.assertEqual(probe.call_count, 1)
        self.assertTrue(torch.equal(before, torch.cuda.get_rng_state(self.device)))
        self.assertEqual([e[0] for e in events], ["lora_up", "lora_up_fallback"])
        self.assertEqual(events[-1][1]["rows"], 70)

    def test_input_gradient_accumulation_and_rejected_probes(self):
        for rank, width, rows in ((16, 3072, 257), (32, 16384, 128), (64, 3072, 129)):
            layer = self.layer(rank, width, 256, True)
            x = torch.randn((1, rows, 3072), device=self.device, dtype=torch.bfloat16, requires_grad=True)
            grad = torch.randn((1, rows, width), device=self.device, dtype=x.dtype)

            def run(layer=layer, x=x, grad=grad):
                out = checkpoint(layer, x, use_reentrant=False)
                return torch.autograd.grad(out, (x, layer.up, layer.down), grad)

            reference = run()
            plan = lora_grad.enable([layer], self.device, {}, lambda *a, **k: None)
            for compute, expected in zip(run(), reference, strict=True):
                self.assertTrue(torch.equal(compute, expected))
            self.assertEqual(plan.summary()["calls"], 1)
            again = lora_grad.enable([layer], self.device, {}, lambda *a, **k: None)
            with patch.object(lora_grad, "_matches", return_value=False):
                for compute, expected in zip(run(), reference, strict=True):
                    self.assertTrue(torch.equal(compute, expected))
            self.assertEqual(again.summary()["fallbacks"], {"mismatch": 1})
            self.assertEqual(again.summary()["mismatch_shapes"],
                             [dict(rows=rows, columns=3072, rank=rank)])
            # prepare_input already detached the projection. A subsequent
            # frozen hook must still restore the native gradient edge.
            with patch.object(lora_int8, "supported", return_value=False):
                got = run()
                with patch.object(layer, "int8_up", None):
                    ref = run()
                for compute, expected in zip(got, ref, strict=True):
                    self.assertTrue(torch.equal(compute, expected))

    def test_wide_input_gradient_checks_both_reduction_orders(self):
        if torch.cuda.mem_get_info()[0] < 2 * 2**30:
            self.skipTest("wide BF16 equality check needs 2 GiB free")
        plan = lora_grad.Plan({32: lora_grad._compile(self.device, 32)})
        weight = torch.randn(32, 8192, device=self.device)
        with training_math(True):
            for rows in (4192, 4202, 8376):
                grad = torch.randn(rows, 32, device=self.device, dtype=torch.bfloat16)
                dx = torch.randn(rows, 8192, device=self.device, dtype=grad.dtype)
                expected = dx + grad @ weight.bfloat16()
                rng = torch.cuda.get_rng_state()
                plan.add_input(dx, plan.prepare(grad, weight))
                self.assertTrue(torch.equal(dx, expected))
                self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertEqual(plan.summary()["calls"], 3)
        self.assertEqual(plan.narrow_calls, len(plan.narrow_shapes))

    def test_gradient_plan_ignores_dropout_and_legacy(self):
        layer = self.layer(32, 3072, 256, True, .25)
        self.assertIsNone(lora_grad.enable([layer], self.device, {}, print))
        layer.dropout = 0.
        self.assertIsNone(lora_grad.enable([layer], self.device, {"lora_backward": "legacy"}, print))

    def test_shared_input_gradient_order_and_one_quantization(self):
        layers = torch.nn.ModuleList([self.layer(32, 3072, 256, True) for _ in range(3)])
        plan = lora_grad.enable(layers, self.device, {}, lambda *a, **k: None)
        for layer in layers:
            layer.base.kernels = layers[0].base.kernels
        x = torch.randn((1, 127, 3072), dtype=torch.bfloat16, device=self.device, requires_grad=True)
        dy = tuple(torch.randn_like(x) for _ in layers)

        def run():
            with cuda_ops.share_input(x):
                out = tuple(layer(x) for layer in layers)
            return torch.autograd.grad(out, x, dy)[0]

        with patch.object(cuda_ops, "_encode", wraps=cuda_ops._encode) as encode:
            actual = run()
            self.assertEqual(sum(not c.args[2] for c in encode.call_args_list), 1)
        self.assertEqual(plan.summary()["calls"], 0)
        for layer in layers:
            layer.int8_up = None
        expected = run()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_forward_hook_on_frozen_projection_is_observed(self):
        layer = self.layer(16, 2048, 0, False)
        x = torch.randn((1, 35, 3072), dtype=torch.bfloat16, device=self.device)
        calls = []
        layer.base.register_forward_hook(lambda *args: calls.append(True))
        with patch.object(lora_int8.Up, "apply", side_effect=AssertionError):
            layer(x)
        self.assertEqual(calls, [True])

    def test_inference_does_not_use_fused_training_path(self):
        layer = self.layer(16, 2048, 0, False)
        x = torch.randn((2, 17, 3072), dtype=torch.bfloat16, device=self.device)
        with patch.object(lora_int8.Up, "apply", side_effect=AssertionError):
            with torch.no_grad():
                expected = layer(x)
            self.assertTrue(torch.equal(layer.eval()(x), expected))
