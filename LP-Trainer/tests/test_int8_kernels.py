"""Run CPU fallback checks everywhere and optional numerical checks on one CUDA device."""

import os
import unittest
from unittest.mock import patch

import torch

from lp_trainer.models import convrot_mma, cuda_ops, int8_kernels
from lp_trainer.models.quant import FrozenProjection, rotate_groups
from lp_trainer.runtime import training_math


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.layers = torch.nn.ModuleList([
            FrozenProjection(torch.ones(8, 3072, dtype=torch.int8), scale=torch.ones(1), rotation=256)
            for _ in range(2)
        ])
        self.regular = {"quantize": object(), "dequantize": object()}
        for layer in self.layers:
            layer.kernels = self.regular
        self.events = []

    def emit(self, name, **data):
        self.events.append((name, data))

    def enable(self, device="cuda"):
        int8_kernels.enable(self.layers, torch.device(device), self.emit, experimental=True)

    def test_disabled_cpu_and_unavailable_existing_kernels(self):
        with patch.object(int8_kernels, "_compile") as compile_kernel:
            self.enable("cpu")
            self.layers[0].kernels = None
            self.layers[1].kernels = {}
            self.enable()
            compile_kernel.assert_not_called()
        self.assertEqual(self.events, [])

    def test_auto_uses_mma_only_if_local_probe_matches(self):
        mma = {"convrot_impl": "mma", "convrot_encode": 11, "convrot_backward": 12}
        with patch.object(int8_kernels, "_compile", side_effect=[{"decode4": 42}, mma] * 2) as compiler, \
                patch.object(convrot_mma, "matches_native", side_effect=[False, True]) as probe:
            int8_kernels.enable(self.layers, torch.device("cuda"), self.emit)
            self.assertNotIn("convrot_encode", self.layers[0].kernels)
            self.assertEqual(self.events[-1][1]["convrot_projections"], 0)
            int8_kernels.enable(self.layers, torch.device("cuda"), self.emit)
            self.assertEqual(probe.call_args.args[1], (3072,))
            self.assertEqual([c.args[1] for c in compiler.call_args_list], ["vector", "mma"] * 2)
            self.assertEqual(self.events[-1][1]["convrot_projections"], 2)
            self.assertEqual(self.layers[0].kernels["convrot_impl"], "mma")
        self.assertEqual(self.events[0][0], "warning")
        self.assertNotIn("convrot_encode", self.regular)

    def test_vector_and_rotation_are_independent_session_local_options(self):
        rotation = {"convrot_impl": "butterfly", "convrot_encode": 11, "convrot_backward": 12}
        with patch.object(int8_kernels, "_compile", side_effect=[{"decode4": 42}, rotation]) as compile_kernel:
            first, second = self.layers
            a = int8_kernels.enable(first, torch.device("cuda"), self.emit, convrot=False)
            b = int8_kernels.enable(second, torch.device("cuda"), self.emit, vector=False, experimental=True)
            self.assertEqual([call.args[1] for call in compile_kernel.call_args_list], ["vector", "butterfly"])
            self.assertNotIn("convrot_encode", first.kernels)
            self.assertEqual(a.status, "disabled")
            self.assertIs(first.kernels["decode_usage"], a.decode_usage)
            self.assertEqual(b.impl, "butterfly")
            self.assertNotIn("decode4", second.kernels)
            self.assertNotIn("decode_usage", self.regular)

    def test_gradient_compiler_is_optional_and_does_not_replace_the_original_quantizer(self):
        layer = FrozenProjection(torch.ones(3072, 8, dtype=torch.int8), scale=torch.ones(3072))
        layer.kernels = self.regular
        with patch.object(int8_kernels, "_compile", side_effect=[{"decode4": 42}, RuntimeError("no grad")]):
            int8_kernels.enable(layer, torch.device("cuda"), self.emit)
        self.assertEqual(layer.kernels["decode4"], 42)
        self.assertIs(layer.kernels["quantize"], self.regular["quantize"])
        self.assertFalse(self.events[-1][1]["vector_gradient"])
        self.assertNotIn("gradient4", self.regular)

    def test_unrotated_inputs_do_not_compile_convrot(self):
        for layer in self.layers:
            layer.rotation = 0
        with patch.object(int8_kernels, "_compile", return_value={"decode4": 42}) as compiler:
            int8_kernels.enable(self.layers, torch.device("cuda"), self.emit)
            compiler.assert_called_once_with(torch.device("cuda"), "vector")
        self.assertNotIn("convrot_encode", self.layers[0].kernels)
        self.assertEqual(self.events[-1][1]["convrot_status"], "unrotated")

    def test_activation_counts_actual_calls_only_once_across_qkv(self):
        pair = (torch.empty(2, 3072, dtype=torch.int8), torch.ones(2, 1))
        x = torch.ones(2, 3072, dtype=torch.bfloat16)
        with patch.object(int8_kernels, "_compile", side_effect=[
                {"decode4": 42}, {"convrot_impl": "butterfly", "convrot_encode": 1}]):
            report = int8_kernels.enable(self.layers, torch.device("cuda"), self.emit, experimental=True)
        self.assertEqual(report.summary()["calls"], 0)
        with patch.object(cuda_ops.int8_ops, "encode", return_value=pair) as encode, cuda_ops.share_input(x):
            for layer in self.layers:
                self.assertIs(cuda_ops._activation(x, layer, layer.scale), pair)
            encode.assert_called_once()
        cuda_ops._activation(x, self.layers[0], self.layers[0].scale)
        self.assertEqual(report.summary()["used"], 1)
        self.assertEqual(report.summary()["calls"], 2)
        self.assertEqual(report.summary()["fallbacks"], {"layout": 1})
        self.assertEqual(report.summary()["inverse"], {})

    def test_partial_compile_preserves_other_session_and_shared_input(self):
        with patch.object(int8_kernels, "_compile", side_effect=[{"decode4": 123}, RuntimeError("no JIT")]):
            self.enable()
        self.assertEqual([k for k, _ in self.events], ["warning", "int8_kernels"])
        self.assertEqual(self.events[-1][1], {"vector_decode": True, "vector_gradient": False,
                                               "convrot_projections": 0, "convrot_impl": None,
                                               "convrot_status": "compiler"})
        self.assertIs(self.layers[0].kernels, self.layers[1].kernels)
        self.assertNotIn("decode4", self.regular)
        self.assertEqual(self.layers[0].kernels["decode4"], 123)
        self.assertNotIn("convrot_encode", self.layers[0].kernels)

    def test_failure_never_masks_oom_and_keeps_legacy_on_compile_error(self):
        with patch.object(int8_kernels, "_compile", side_effect=AttributeError()):
            self.enable()
        self.assertEqual([k for k, _ in self.events], ["warning", "warning"])
        self.assertIs(self.layers[0].kernels, self.regular)
        with patch.object(int8_kernels, "_compile", side_effect=torch.cuda.OutOfMemoryError()), \
                self.assertRaises(torch.cuda.OutOfMemoryError):
            self.enable()


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
class Int8FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            raise unittest.SkipTest("native CUDA SM80+ required")
        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.old = cuda_ops.build_kernels(cls.device, True, lambda *a, **k: None)
        if not cls.old:
            raise unittest.SkipTest("NVRTC unavailable")
        cls.new = {**cls.old, **int8_kernels._compile(cls.device, "butterfly"),
                   **int8_kernels._compile(cls.device, "vector")}
        cls.mma = {**cls.old, **int8_kernels._compile(cls.device, "mma")}

    def setUp(self):
        torch.manual_seed(913)
        self.enterContext(training_math(True))

    def relative(self, got, ref):
        ratio = (got.float() - ref.float()).norm() / ref.float().norm()
        self.assertLess(ratio.item(), 0.0005)

    def test_compact_integer_tiles_include_the_last_row_and_preserve_all_decoders(self):
        rows, width = 513, 8192
        codes = torch.randint(-100, 100, (rows, 64), dtype=torch.int8, device=self.device)
        rhs = torch.randint(-100, 100, (width, 64), dtype=torch.int8, device=self.device).T
        steps = torch.rand(rows, 1, device=self.device)
        scale = torch.rand(width, 1, device=self.device)
        accum = cuda_ops.int8_mm(codes, rhs)
        for kernels, rotation, backward in ((None, 0, False), (self.old, 256, True),
                                            (self.new, 0, False), (self.new, 0, True),
                                            (self.new, 256, True), (self.mma, 256, True)):
            with self.subTest(rotation=rotation, backward=backward):
                ref = int8_kernels.decode(accum, steps, scale, backward, kernels, rotation)
                if ref is None:
                    ref = rotate_groups(cuda_ops._decode(accum, steps, scale, backward, kernels), rotation)
                with patch.object(cuda_ops, "int8_mm", wraps=cuda_ops.int8_mm) as mm:
                    out = cuda_ops._tiled_result(codes, rhs, steps, scale, backward, kernels, rotation)
                self.assertEqual([c.args[0].size(0) for c in mm.call_args_list], [512, 1])
                self.assertTrue(torch.equal(out, ref))
        scratch = torch.empty(accum.numel()+1, dtype=torch.bfloat16, device=self.device)
        for bad in (scratch[1:].view_as(accum), scratch[:-1].view(width, rows).T, accum):
            self.assertIsNone(int8_kernels.decode(accum, steps, scale, True, self.new, 256, out=bad))

    def test_four_channel_gradient_is_exact_and_checks_both_alignments(self):
        new = {**self.old, **int8_kernels._compile(self.device, "gradient")}
        for width in (3072, 6144, 8192, 16384):
            with self.subTest(width=width):
                rows = torch.randn(103, width, dtype=torch.bfloat16, device=self.device)
                weights = torch.rand(width, 1, device=self.device)
                rows[0].zero_()
                rows[1, :3] = torch.tensor([float("inf"), float("nan"), -1.], device=self.device)
                with patch.dict(new, {"quantize": unittest.mock.Mock(side_effect=AssertionError)}):
                    codes, steps = cuda_ops._encode(rows, weights, True, new)
                actual, reference = cuda_ops._encode(rows, weights, True, self.old)
                self.assertTrue(torch.equal(codes, actual))
                self.assertTrue(torch.equal(steps, reference))
                self.assertTrue(torch.isinf(steps[1]))
        with patch.dict(new, {"gradient4": unittest.mock.Mock(side_effect=AssertionError)}):
            x = torch.zeros(2 * width + 1, device=self.device, dtype=torch.bfloat16)
            w = torch.ones(width + 1, device=self.device)
            for a, b, backward in ((x[1:].view(2, -1), weights, True),
                                   (rows, w[1:, None], True), (rows, w[:1, None], True),
                                   (rows, weights, False)):
                actual = cuda_ops._encode(a, b, backward, new)
                ref = cuda_ops._encode(a, b, backward, self.old)
                for got, expected in zip(actual, ref, strict=True):
                    self.assertTrue(torch.equal(got, expected))

    def test_basis_matches_256_rotation_and_inverse_exactly(self):
        x = torch.eye(256, device=self.device, dtype=torch.bfloat16).repeat(1, 12)
        x[0].zero_()
        w = torch.ones((1, 1), device=self.device)
        actual = int8_kernels.encode(x, self.new)
        expected = cuda_ops._encode(rotate_groups(x, 256), w, False, self.old)
        for a, b in zip(actual, expected, strict=True):
            self.assertTrue(torch.equal(a, b))
        steps = torch.ones((x.size(0), 1), device=self.device)
        out = int8_kernels.decode(x.int(), steps, w, True, self.new, 256)
        self.assertTrue(torch.equal(out, rotate_groups(x, 256)))

    def test_mma_full_and_partial_tiles_and_native_gate(self):
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
        accepted = convrot_mma.matches_native(
            self.device, int8_kernels._WIDTHS, self.mma["convrot_encode"], self.mma["convrot_backward"],
            self.old["quantize"], self.old["dequantize"],
        )
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertTrue(torch.equal(gpu, torch.cuda.get_rng_state(self.device)))
        scale = torch.ones((1, 1), device=self.device)
        for width in int8_kernels._WIDTHS:
            with self.subTest(width=width):
                x = torch.randn((127, width), dtype=torch.bfloat16, device=self.device)
                x[0].zero_()
                ref = cuda_ops._encode(x, scale, False, self.old, 256)
                got = int8_kernels.encode(x, self.mma)
                for a, b in zip(got, ref, strict=True):
                    if accepted:
                        self.assertTrue(torch.equal(a, b))
                    else:
                        self.assertLess((a != b).float().mean().item(), 0.01)
                accum = torch.randint(-400000, 400000, x.shape, dtype=torch.int32, device=self.device)
                steps = torch.rand((127, 1), device=self.device)
                dx = int8_kernels.decode(accum, steps, scale, True, self.mma, 256)
                native = cuda_ops._decode(accum, steps, scale, True, self.old)
                expected = rotate_groups(native, 256)
                self.assertLess(((dx.float() - expected).norm() / expected.float().norm()).item(), .001)
                x[1, 17] = torch.inf
                self.assertFalse(int8_kernels.encode(x, self.mma)[1][1].isfinite().item())

    def test_real_widths_both_directions_and_nonfinite_rows(self):
        for width in (3072, 6144, 8192, 16384):
            with self.subTest(width=width):
                x = torch.randn((137, width), dtype=torch.bfloat16, device=self.device)
                x[0].zero_()
                original = x.clone()
                s = torch.ones(1, device=self.device)
                q, step = int8_kernels.encode(x, self.new)
                oldq, oldstep = cuda_ops._encode(rotate_groups(x, 256), s, False, self.old)
                self.relative(q * step, oldq * oldstep)
                self.assertTrue(torch.equal(x, original))
                self.assertEqual(q[0].count_nonzero().item(), 0)
                accum = torch.randint(-550000, 550000, x.shape, dtype=torch.int32, device=self.device)
                dx = int8_kernels.decode(accum, step, s, True, self.new, 256)
                ref = rotate_groups(cuda_ops._decode(accum, step, s, True, self.old), 256)
                self.relative(dx, ref)
                x[1, 0], x[2, 34] = float("nan"), float("-inf")
                _, bad = int8_kernels.encode(x, self.new)
                self.assertFalse(torch.isfinite(bad[1:3]).any())
                self.assertTrue(torch.isfinite(bad[3:]).all())

    def test_decode_four_column_tail_is_exact(self):
        for width in (2048, 2052, 3072, 6144, 16384):
            values = torch.randint(-115000, 115000, (13, width), dtype=torch.int32, device=self.device)
            steps = torch.randn(13, 1, device=self.device)
            for count, reverse in ((1, False), (width, False), (1, True)):
                scales = torch.rand(count, 1, device=self.device)
                actual = int8_kernels.decode(values, steps, scales, reverse, self.new, 0)
                expected = cuda_ops._decode(values, steps, scales, reverse, self.old)
                self.assertTrue(torch.equal(actual, expected))

    def test_decode_writes_the_supplied_tile_only(self):
        width = 3072
        accum = torch.randint(-300000, 300000, (17, width), device=self.device, dtype=torch.int32)
        steps = torch.rand(17, 1, device=self.device)
        scale = torch.rand(width, 1, device=self.device)
        out = torch.zeros(19, width, dtype=torch.bfloat16, device=self.device)
        result = int8_kernels.decode(accum, steps, scale, False, self.new, 0, out=out[1:-1])
        self.assertEqual(result.data_ptr(), out[1].data_ptr())
        self.assertTrue(torch.equal(out[1:-1], cuda_ops._decode(accum, steps, scale, False, self.old)))
        self.assertEqual(out[[0, -1]].count_nonzero().item(), 0)
        for bad in (out, out[1:-1].float(), out[1:-1].T.contiguous().T,
                    out.flatten()[1:1 + accum.numel()].view_as(accum)):
            self.assertIsNone(int8_kernels.decode(accum, steps, scale, False, self.new, 0, out=bad))

    def test_unsupported_widths_alignment_and_noncontiguous_inputs_fall_back(self):
        x = torch.randn(3072 * 7 + 1, device=self.device, dtype=torch.bfloat16)[1:].view(7, 3072)
        s = torch.ones(1, device=self.device)
        for source in (x, x[:, ::2], x[:, :1024].contiguous(), x.contiguous().float()):
            self.assertIsNone(int8_kernels.encode(source, self.new))
        pair = cuda_ops._encode(x, s, False, self.new, 256)
        ref = cuda_ops._encode(rotate_groups(x, 256), s, False, self.old)
        for a, b in zip(pair, ref, strict=True):
            self.assertTrue(torch.equal(a, b))
        accum = torch.zeros(x.numel() + 1, device=self.device, dtype=torch.int32)
        shifted = accum[1:].view_as(x)
        steps = pair[1]
        self.assertIsNone(int8_kernels.decode(shifted, steps, s, True, self.new, 256))
        self.assertIsNone(int8_kernels.decode(shifted, steps, s, False, self.new, 0))
        scale = torch.ones(3073, device=self.device)[1:]
        self.assertIsNone(int8_kernels.decode(shifted.clone(), steps, scale, False, self.new, 0))
