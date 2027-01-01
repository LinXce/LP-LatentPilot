"""Opt-in numerical and stream checks. Set LP_TEST_CUDA=1 on an idle BF16 GPU."""

import os
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from lp_trainer.models import cuda_ops
from lp_trainer.models.moss import MossDiT, gated, rotate
from lp_trainer.models.paging import enable_prefetch
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math
from tests.fixtures import DIT


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and torch.cuda.is_bf16_supported(), "requires LP_TEST_CUDA=1 and a BF16 GPU")
class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda")
        cls.kernels = cuda_ops.build_kernels(cls.device, True, lambda *a, **k: None)

    def setUp(self):
        torch.manual_seed(22)
        self.enterContext(training_math(True))

    def check_relative(self, actual, reference, limit=0.004):
        expected = reference.float()
        diff = torch.linalg.vector_norm(actual.float() - expected)
        self.assertLess((diff / torch.linalg.vector_norm(expected)).item(), limit)

    def test_paged_compression_preserves_source_and_reference_codes(self):
        from lp_trainer.models.quant import compress

        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            weight = torch.randn(1025, 4096).to(dtype)
            weight[0].zero_()
            original = weight.clone()
            for kind in ("int8", "fp8"):
                expected = compress(weight.to(device=self.device, dtype=torch.float32), kind)
                actual = compress(weight, kind, scratch_device=self.device)
                self.assertTrue(torch.equal(expected[0].cpu().view(torch.uint8), actual[0].view(torch.uint8)))
                self.assertTrue(torch.equal(expected[1].cpu(), actual[1]))
                self.assertTrue(torch.equal(weight, original))

    def test_fp8_decode_all_codes_both_scales_and_fallbacks(self):
        from lp_trainer.models import fp8_decode

        device = torch.device("cuda", torch.cuda.current_device())
        data = torch.arange(256, device=device, dtype=torch.uint8).repeat(7, 1)
        original = data.clone()
        for width in (256, 255):
            weight = data[:, :width].view(torch.float8_e4m3fn)
            for rows in (1, len(data)):
                scale = torch.linspace(.001, .21, rows, device=device).reshape(-1, 1)
                layer = FrozenProjection(weight, scale=scale)
                if not fp8_decode.enable(layer, device, lambda *args, **kwargs: None):
                    self.skipTest("FP8 acceleration unavailable")
                with patch.object(fp8_decode, "decode", wraps=fp8_decode.decode) as decode:
                    for dtype in (torch.bfloat16, torch.float32):
                        expected = (weight.float() * scale).to(dtype)
                        torch.testing.assert_close(layer.matrix(device, dtype), expected,
                                                   atol=0, rtol=0, equal_nan=True)
                    self.assertEqual(decode.call_count, int(width == 256))
                self.assertTrue(torch.equal(data, original))

    def test_both_fp8_codebooks_coexist_and_use_their_own_scales(self):
        from lp_trainer.models import fp8_decode

        device = torch.device("cuda", torch.cuda.current_device())
        codes = torch.arange(256, device=device, dtype=torch.uint8).repeat(5, 1)
        layers = torch.nn.ModuleList([
            FrozenProjection(codes.view(fmt), scale=torch.linspace(.001, .02, rows, device=device))
            for fmt in (torch.float8_e4m3fn, torch.float8_e5m2) for rows in (1, 5)])
        self.assertEqual(fp8_decode.enable(layers, device, lambda *_a, **_k: None), 4)
        for layer in layers:
            reference = (layer.weight.float() * layer.scale).bfloat16()
            actual = layer.fp8_decoder.try_decode(layer.weight, layer.scale, torch.bfloat16)
            self.assertIsNotNone(actual)
            torch.testing.assert_close(actual, reference, atol=0, rtol=0, equal_nan=True)
        self.assertIsNone(layers[0].fp8_decoder.try_decode(layers[-1].weight, layers[-1].scale, torch.bfloat16))

    def test_rotary_and_gate_forward_and_gradients(self):
        if not self.kernels:
            self.skipTest("optional NVRTC kernels unavailable")
        phase = torch.randn((1, 41, 1, 64), device="cuda")
        angles = (phase.cos().bfloat16(), phase.sin().bfloat16())
        for shape, fast, reference in (
            ((1, 41, 24, 128),
             lambda x: cuda_ops.Rotate.apply(x, *angles, self.kernels["rotate"]),
             lambda x: rotate(x, angles)),
            ((2, 3, 16384),
             lambda x: cuda_ops.PackedGate.apply(x, self.kernels),
             lambda x: gated(*x.chunk(2, dim=-1))),
        ):
            x = torch.randn(shape, dtype=torch.bfloat16, device="cuda").requires_grad_()
            original = x.detach().float().requires_grad_()
            y, ref = fast(x), reference(original)
            dy = torch.randn_like(y)
            y.backward(dy)
            ref.backward(dy.float())
            self.check_relative(y, ref)
            self.check_relative(x.grad, original.grad)

    def test_rotary_layouts_broadcast_and_distinct_batches(self):
        if not self.kernels:
            self.skipTest("optional NVRTC kernels unavailable")
        for batch, heads, grid in ((2, 16, 2), (2, 24, 1), (1, 48, 1), (3, 12, 1)):
            phase = torch.randn((grid, 37, 1, 64), device=self.device)
            angles = (phase.cos().bfloat16(), phase.sin().bfloat16())
            x = torch.randn((batch, 37, heads, 128), device=self.device, dtype=torch.bfloat16,
                            requires_grad=True)
            ref = x.detach().float().requires_grad_()
            y = cuda_ops.Rotate.apply(x, *angles, self.kernels["rotate"])
            baseline = rotate(ref, angles)
            dy = torch.randn_like(y)
            y.backward(dy)
            baseline.backward(dy.float())
            self.check_relative(y, baseline)
            self.check_relative(x.grad, ref.grad)

    def test_all_quantized_widths_include_grouped_query_and_cross_attention(self):
        if not self.kernels:
            self.skipTest("optional NVRTC kernels unavailable")
        for width in cuda_ops._ROW_WIDTHS:
            for backward in (False, True):
                x = torch.randn((13, width), device=self.device, dtype=torch.bfloat16)
                x[0].zero_()
                scale = torch.rand((width, 1), device=self.device)
                ref, step = cuda_ops._encode(x, scale, backward, None)
                actual, factor = cuda_ops._encode(x, scale, backward, self.kernels)
                torch.testing.assert_close(factor, step, atol=1e-7, rtol=1e-6)
                self.assertLessEqual(int((ref.short() - actual.short()).abs().max()), 1)
                self.assertTrue(torch.equal(actual[0], ref[0]))

    def test_shared_bf16_convrot_preserves_lora_gradients_and_replay(self):
        from contextlib import nullcontext

        from lp_trainer.methods.lora import LoRALinear
        from lp_trainer.models import int8_ops, int8_weight

        x = torch.randn(2, 37, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        layers = []
        for width in (3072, 2048, 2048):
            weight = torch.randint(-127, 128, (width, 3072), dtype=torch.int8, device="cuda")
            base = FrozenProjection(weight, scale=torch.rand(width, device="cuda") * .0006, rotation=256)
            self.assertEqual(int8_weight.enable(base, x.device, {"compute_mode": "fast_bf16"},
                                               lambda *a, **kw: None, scope="transformer"), 1)
            m = LoRALinear(base, 32, 128, self.device, 0.)
            m.fused_add = True
            with torch.no_grad():
                m.up.normal_(std=.01)
            layers.append(m)
        targets = (x, *(p for m in layers for p in (m.down, m.up)))
        dy = tuple(torch.randn(*x.shape[:-1], m.base.out_features, dtype=x.dtype, device=x.device) for m in layers)

        def project(value, share):
            with cuda_ops.share_input(value) if share else nullcontext():
                return tuple(m(value) for m in layers)

        expected = project(x, False)
        grads = torch.autograd.grad(expected, targets, dy)
        with patch.object(int8_ops, "rotate_groups", wraps=int8_ops.rotate_groups) as rotate_group:
            for replay in (False, True):
                rotate_group.reset_mock()
                y = checkpoint(project, x, True, use_reentrant=False) if replay else project(x, True)
                self.assertEqual(rotate_group.call_count, 1)
                actual = torch.autograd.grad(y, targets, dy)
                self.assertEqual(rotate_group.call_count, 2 if replay else 1)
                for a, b in zip((*y, *actual), (*expected, *grads), strict=True):
                    self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    def test_bf16_rotation_scratch_never_crosses_input_edits_or_groups(self):
        from lp_trainer.models import int8_ops

        x = torch.randn((64, 3072), device="cuda", dtype=torch.bfloat16)
        with cuda_ops.share_input(x):
            a = cuda_ops.rotated_input(x, 256)
            b = cuda_ops.rotated_input(x, 256)
            self.assertEqual(a.data_ptr(), b.data_ptr())
            with cuda_ops.share_input(x):
                c = cuda_ops.rotated_input(x, 256)
                self.assertNotEqual(c.data_ptr(), b.data_ptr())
            x.add_(1)
            d = cuda_ops.rotated_input(x, 256)
            self.assertFalse(torch.equal(d, a))
            self.assertTrue(torch.equal(d, int8_ops.rotate_groups(x, 256)))
            self.assertTrue(torch.equal(cuda_ops.rotated_input(x, 64), int8_ops.rotate_groups(x, 64)))
        self.assertIsNone(cuda_ops.input_group(x))

    def test_shared_inputs_use_one_encoding_and_preserve_each_rotated_gradient(self):

        from lp_trainer.models.quant import rotate_groups

        x = torch.randn((2, 53, 3072), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        layers, heads = [], (3072, 1536, 1536)
        for i, width in enumerate(heads):
            weight = torch.randint(-127, 128, (width, 3072), dtype=torch.int8, device="cuda")
            scale = torch.rand(width if i else 1, device="cuda") * .003
            module = FrozenProjection(weight, scale=scale, rotation=256)
            module.kernels = self.kernels
            layers.append(module)
        grad = tuple(torch.randn(*x.shape[:-1], width, dtype=x.dtype, device=x.device) for width in heads)
        # The independent legacy path rotates each input before the quantized product.
        old = [FrozenProjection(layer.weight, scale=layer.scale) for layer in layers]
        for m in old:
            m.kernels = self.kernels
        expected = [m(rotate_groups(x, 256)) for m in old]
        torch.autograd.backward(expected, grad)
        dx = x.grad
        x.grad = None
        with patch.object(cuda_ops, "_encode", wraps=cuda_ops._encode) as encoder:
            with cuda_ops.share_input(x):
                actual = [m(x) for m in layers]
            self.assertEqual(encoder.call_count, 1)
            torch.autograd.backward(actual, grad)
            self.assertEqual(encoder.call_count, 4)
        self.assertTrue(torch.equal(x.grad, dx))
        for a, b in zip(actual, expected, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_shared_inputs_scope_version_and_checkpoint_replay(self):

        x = torch.randn((1, 13, 1024), dtype=torch.bfloat16, device="cuda")
        w = torch.randint(-126, 127, (1024, 1024), dtype=torch.int8, device="cuda")
        modules = [FrozenProjection(w, scale=torch.tensor(.002, device="cuda"), rotation=r)
                   for r in (0, 256)]
        for m in modules:
            m.kernels = self.kernels
        a, b = modules
        other = x * 2
        with patch.object(cuda_ops, "_encode", wraps=cuda_ops._encode) as encode:
            with cuda_ops.share_input(x):
                first = a(x)
                with self.assertRaises(ValueError), cuda_ops.share_input(other):
                    b(other)
                    raise ValueError("interrupt")
                self.assertTrue(torch.equal(first, a(x)))
                self.assertEqual(encode.call_count, 2)
                x.add_(1)
                self.assertFalse(torch.equal(first, a(x)))
                b(x)
                self.assertEqual(encode.call_count, 4)
            b(x)
            self.assertEqual(encode.call_count, 5)

        def branch(z):
            with cuda_ops.share_input(z):
                return a(z).sin() + a(z).cos()

        x.requires_grad_()
        expected = branch(x)
        grad = torch.randn_like(expected)
        expected.backward(grad)
        dx = x.grad
        x.grad = None
        actual = checkpoint(branch, x, use_reentrant=False)
        actual.backward(grad)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(x.grad, dx))

    def test_staging_window_preserves_backing_weights_and_handles_reversals(self):
        for dtype in (torch.bfloat16, torch.int8, torch.float8_e4m3fn):
            groups = []
            for _ in range(5):
                group = []
                for size in (80, 32):
                    weights = torch.randint(-9, 9, (size, 48)).to(dtype)
                    scale = None if dtype == torch.bfloat16 else torch.tensor(0.01)
                    group.append(FrozenProjection(weights, scale=scale))
                groups.append(group)
            storage = [p.weight for group in groups for p in group]
            self.assertTrue(enable_prefetch(None, 5, self.device, self.fail, groups=groups, staging=True))
            window = groups[0][0].page[0]
            self.assertTrue(len(window.slots) == 2 and all(s.host.is_pinned() for s in window.slots))
            steps = [0, 1, 2, 3, 4, 2, 1, 3, 4, 3, 2, 1, 0, 1]
            actual = [p.stored_weight(self.device).clone() for i in steps for p in groups[i]]
            for x, ref in zip(actual, [p.weight for i in steps for p in groups[i]], strict=True):
                self.assertTrue(torch.equal(x.cpu().view(torch.uint8), ref.view(torch.uint8)))
            self.assertEqual(storage, [p.weight for group in groups for p in group])

    def test_transpose_is_exact_for_full_tiles_and_fallbacks(self):
        for rows, cols, shift in ((3072, 3072, 0), (3072, 8192, 0), (16384, 3072, 0),
                                  (128, 256, 1), (96, 128, 0)):
            raw = torch.randint(-128, 128, (rows * cols + shift,), device="cuda", dtype=torch.int8)
            w = raw[shift:].view(rows, cols)
            actual = cuda_ops._backward_weight(w, self.kernels)
            self.assertTrue(actual.T.is_contiguous())
            self.assertTrue(torch.equal(actual, w))

    def test_real_width_int8_and_nonfinite_propagation(self):
        weight = torch.randint(-127, 128, (3072, 3072), dtype=torch.int8, device="cuda")
        for size in (1, 3072):
            module = FrozenProjection(weight, scale=torch.rand(size, device="cuda") * 0.01)
            x = torch.randn((1, 37, 3072), dtype=torch.bfloat16, device="cuda")
            x[0, 0].zero_()
            grad = torch.randn_like(x)
            module.kernels = {}
            ref_y = cuda_ops.int8_product(x, module, False)
            ref_dx = cuda_ops.int8_product(grad, module, True)
            module.kernels = self.kernels
            x.requires_grad_()
            y = module(x)
            y.backward(grad)
            self.assertEqual(torch.count_nonzero(y[0, 0]).item(), 0)
            self.check_relative(y, ref_y)
            self.check_relative(x.grad, ref_dx)
            invalid = x.detach().clone()
            invalid[0, 0, 0] = float("inf")
            invalid[0, 1, 0] = float("nan")
            out = module(invalid)
            self.assertFalse(torch.isfinite(out[0, :2]).any())
            self.assertTrue(torch.isfinite(out[0, 2:]).all())

    def test_paged_views_survive_direction_changes_and_recomputation(self):
        model = MossDiT(dict(DIT, num_layers=4))
        for layer in model.layers:
            for name, p in layer.proj.items():
                codes = torch.randint(-12, 13, p.weight.shape, dtype=torch.int8)
                layer.proj[name] = FrozenProjection(codes, scale=torch.tensor(0.007))
        self.assertTrue(enable_prefetch(model, 4, self.device, lambda *a, **k: None))
        got, expected = [], []
        for i in [0, 1, 2, 3, 3, 2, 1, 0, 3, 1, 2, 0]:
            for module in model.layers[i].proj.values():
                self.assertTrue(module.weight.is_pinned())
                got.append(module.stored_weight(self.device).clone())
                expected.append(module.weight)
        self.assertTrue(all(torch.equal(a.cpu(), b) for a, b in zip(got, expected, strict=True)))
        other = torch.cuda.Stream()
        with torch.cuda.stream(other):
            alt = model.layers[0].proj["q"].stored_weight(self.device)
        other.synchronize()
        self.assertTrue(torch.equal(alt.cpu(), model.layers[0].proj["q"].weight))

        x = torch.randn(37, 32, device="cuda", dtype=torch.bfloat16).requires_grad_()
        result = x
        for layer in model.layers:
            layer.proj["q"].kernels = self.kernels
            result = checkpoint(lambda x, p=layer.proj["q"]: p(x).tanh(), result, use_reentrant=False)
        grad = torch.randn_like(result)
        result.backward(grad)
        ref = x.detach().clone().requires_grad_()
        z = ref
        for layer in model.layers:
            p = layer.proj["q"]
            base = FrozenProjection(p.weight.cuda(), scale=p.scale)
            base.kernels = self.kernels
            z = base(z).tanh()
        z.backward(grad)
        self.assertTrue(torch.equal(result, z))
        self.assertTrue(torch.equal(x.grad, ref.grad))

    def test_padded_text_and_selective_recompute(self):
        model = MossDiT(DIT).to("cuda", torch.bfloat16).train()
        model.retain_attention = True
        for layer in model.layers:
            layer.kernels = self.kernels
        latent = torch.randn(2, DIT["latent_channels"], 4, 5, device="cuda")
        text = torch.randn(2, 7, DIT["text_dim"], device="cuda")
        mask = torch.arange(7, device="cuda")[None] < torch.tensor([[3], [7]], device="cuda")
        time = torch.tensor([210.0, 530.0], device="cuda")
        out = model(latent, time, text, context_mask=mask)
        out.float().square().mean().backward()
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters() if p.requires_grad))
