"""Boundaries, masked reference, independent gradients and checkpoint replay."""
import os
import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lp_trainer.data.batches import PrefixMask, batch
from lp_trainer.kernels.attention import Attention, sdpa
from lp_trainer.kernels.moss_varlen import Segments, prepare, segmented
from lp_trainer.models.attention import joint_scope, retain_joint_attention
from lp_trainer.runtime import training_math


class PrefixInputs(unittest.TestCase):
    def test_only_requested_ragged_batches_keep_the_actual_selected_lengths(self):
        samples = [dict(weight=1, text=torch.randn(1, n, 8), latents=torch.zeros(1, 4, 4, 4))
                   for n in (4, 7, 4)]
        inputs = dict(samples=samples, conditions={"empty": {"text": torch.zeros(1, 1, 8)}})
        reader = SimpleNamespace(tensor=lambda sample, kind, device: sample[kind])

        def read(ids, rate, keep=True):
            rng = torch.Generator().manual_seed(0)
            return batch(reader, inputs, ids, "cpu", rng, rate, keep_lengths=keep)["context_mask"]

        self.assertIsNone(read([0], 0))
        self.assertIsNone(read([0, 2], 0))
        raw = read([0, 1], 0, False)
        self.assertIsInstance(raw, torch.Tensor)
        result = read([0, 1], 0)
        self.assertIsInstance(result, PrefixMask)
        self.assertEqual(result.lengths, (4, 7))
        self.assertTrue(torch.equal(raw, result.mask))
        self.assertEqual(read([0, 1], .5).lengths, (1, 7))
        self.assertIsNone(read([0, 1], 1))

    def test_unsupported_metadata_keeps_native_mask(self):
        mask = torch.ones((2, 1, 1, 71), dtype=torch.bool)
        for lengths in ((), (7,), (7, 7), (-3, 7), (True, 7), (6, 8), (2, 3, 7)):
            self.assertIs(prepare(mask, 64, lengths), mask)
        joint = prepare(mask, 64, (3, 7))
        self.assertIsInstance(joint, Segments)
        self.assertEqual(joint.lengths, (67, 71))
        # CPU fallback must still honor an arbitrary key mask.
        mask[0, :, :, 0] = False
        q, k, v = [torch.randn(2, 3, 71, 16) for _ in range(3)]
        torch.testing.assert_close(sdpa(q, k, v, joint, plan=Attention()), F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask))

    def test_dit_uses_the_same_position_grid_and_preserves_per_image_gradients(self):
        from unittest.mock import patch

        from lp_trainer.models.moss import MossDiT
        from tests.fixtures import DIT

        rng = torch.Generator().manual_seed(186)
        model = MossDiT(DIT).train()
        model.retain_attention = True
        plan = Attention(optimize_moss=True)
        plan.variable_moss = True
        for block in model.layers:
            block.attention_plan = plan
        latent = torch.randn(2, 8, 3, 4, generator=rng, requires_grad=True)
        t = torch.tensor([315., 824.])
        context = torch.randn(2, 7, 32, generator=rng, requires_grad=True)
        mask = torch.arange(7) < torch.tensor([3, 7])[:, None]
        inputs = latent, context, model.layers[0].proj["q"].weight
        dy = torch.randn(latent.shape, generator=rng)
        expected = model(latent, t, context, context_mask=mask)
        reference = torch.autograd.grad(expected, inputs, dy)
        calls = []

        def check_segments(q, k, v, attn_mask=None, **options):
            if isinstance(attn_mask, Segments):
                calls.append(attn_mask.lengths)
                return segmented(q, k, v, attn_mask.lengths, F.scaled_dot_product_attention)
            return sdpa(q, k, v, attn_mask=attn_mask, **options)

        # Exercise the same attention boundaries on small CPU fixtures.
        with patch("lp_trainer.models.moss.sdpa", check_segments):
            actual = model(latent, t, context, context_mask=PrefixMask(mask, (3, 7)))
            computed = torch.autograd.grad(actual, inputs, dy)
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(set(calls), {(15, 19)})
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        for found, ref in zip(computed, reference, strict=True):
            torch.testing.assert_close(found, ref, atol=1e-5, rtol=1e-4)

    def test_variable_segments_replay_and_isolation(self):
        lengths = (19, 35, 32)
        mask = torch.arange(35) < torch.tensor(lengths)[:, None]
        args = [torch.randn(3, 35, 3, 16).transpose(1, 2).requires_grad_() for _ in range(3)]

        def run(*parts):
            with joint_scope():
                return segmented(*parts, lengths, F.scaled_dot_product_attention)

        native = F.scaled_dot_product_attention(*args, attn_mask=mask[:, None, None, :])
        actual = checkpoint(run, *args, use_reentrant=False, context_fn=retain_joint_attention)
        torch.testing.assert_close(actual, native)
        grad = torch.randn_like(native)
        grad[1:].zero_()
        for dx, ref in zip(torch.autograd.grad(actual, args, grad),
                           torch.autograd.grad(native, args, grad), strict=True):
            torch.testing.assert_close(dx, ref)
            self.assertEqual(int(dx[1:].count_nonzero()), 0)
        with torch.no_grad():
            for tensor in args:
                tensor[1:].normal_(0, 4.)
        frozen = run(*(x.detach() for x in args))
        self.assertFalse(frozen.requires_grad)
        torch.testing.assert_close(frozen[0], actual[0])


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "optional CUDA test")
class RaggedAttention(unittest.TestCase):
    def test_mixed_length_cuda_has_no_cross_image_gradients(self):
        rng = torch.Generator(device="cuda").manual_seed(578)
        opts = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
        lengths = (13, 49)
        qkv = [torch.randn((2, 2097, 24, 128), **opts).transpose(1, 2).requires_grad_() for _ in range(3)]
        grad = torch.randn((2, 2097, 24, 128), **opts).transpose(1, 2)
        grad[1:].zero_()
        mask = torch.arange(2097, device="cuda") < torch.tensor([2061, 2097], device="cuda")[:, None]
        native_mask = mask[:, None, None, :]
        plan = Attention(optimize_moss=True)
        plan.variable_moss = True
        spec = prepare(native_mask, 2048, lengths)

        def solve(*parts):
            with joint_scope():
                return sdpa(*parts, attn_mask=spec, plan=plan)

        with training_math(True, plan):
            ref = sdpa(*qkv, attn_mask=native_mask, plan=plan)
            result = checkpoint(solve, *qkv, use_reentrant=False, preserve_rng_state=False,
                                context_fn=retain_joint_attention)
            self.assertGreater(plan.variable_calls, 0)
            dx = torch.autograd.grad(result, qkv, grad)
            expected = torch.autograd.grad(ref, qkv, grad)
            for found, target in zip((result, *dx), (ref, *expected), strict=True):
                self.assertTrue(torch.isfinite(found).all())
                error = (found.float() - target.float()).norm() / target.float().norm()
                self.assertLess(error.item(), .015)
            for g in dx:
                self.assertEqual(g[1:].count_nonzero().item(), 0)
            for g in dx[1:]:
                self.assertEqual(g[0, :, 2061:].count_nonzero().item(), 0)
            self.assertGreaterEqual(plan.removed_keys, 36)
