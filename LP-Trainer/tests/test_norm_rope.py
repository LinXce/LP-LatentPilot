"""Validate the optional head-wise kernel, numerical gate and native fallbacks."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from lp_trainer.models import cuda_ops, norm_rope
from lp_trainer.models.attention import rotate
from lp_trainer.models.moss import Norm


class GuardTests(unittest.TestCase):
    def test_compile_failure_or_self_check_mismatch_keeps_original_table(self):
        original = {"rotate": object()}
        messages = []

        def emit(name, **fields):
            messages.append(name)

        with patch.object(norm_rope, "_compile", side_effect=TypeError("no NVRTC")):
            self.assertIs(norm_rope.extend(original, "cuda", emit), original)
        with patch.object(norm_rope, "_compile", return_value=42), \
                patch.object(norm_rope, "_matches_native", side_effect=[False, True]):
            self.assertIs(norm_rope.extend(original, "cuda", emit), original)
            updated = norm_rope.extend(original, "cuda", emit)
        self.assertNotIn("norm_rope", original)
        self.assertEqual(updated["norm_rope"], 42)
        self.assertEqual(messages, ["warning", "warning", "norm_rope"])
        with patch.object(norm_rope, "_compile", side_effect=torch.cuda.OutOfMemoryError()), \
                self.assertRaises(torch.cuda.OutOfMemoryError):
            norm_rope.extend(original, "cuda", emit)

    def test_cpu_uses_native_autograd(self):
        x = torch.randn(1, 4, 3, 128, requires_grad=True)
        norm = torch.nn.RMSNorm(128, eps=1e-6)
        a = torch.randn(1, 4, 1, 64, requires_grad=True)
        phases = (a.cos(), a.sin())
        result = norm_rope.normalized_rotary(x, norm, phases, {"norm_rope": self.fail})
        torch.testing.assert_close(result, rotate(norm(x), phases))
        result.sum().backward()
        for tensor in (x, norm.weight, a):
            self.assertTrue(tensor.grad.isfinite().all())


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
class NormRoPETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.original = cuda_ops.build_kernels(cls.device, False, lambda *a, **k: None)
        if not cls.original:
            raise unittest.SkipTest("native CUDA SM80+ and NVRTC required")
        cls.kernel = staticmethod(norm_rope._compile(cls.device))

    def setUp(self):
        torch.manual_seed(433)
        self.x = self.rand(2, 113, 7, 128).requires_grad_()
        self.norm = torch.nn.RMSNorm(128, eps=1e-6, device=self.device, dtype=self.x.dtype).requires_grad_(False)
        self.norm.weight.copy_(self.rand(128))
        self.kernels = {**self.original, "norm_rope": self.kernel}

    def rand(self, *shape):
        return torch.randn(*shape, device=self.device, dtype=torch.bfloat16)

    def test_gate_does_not_advance_either_rng_or_change_cached_table(self):
        before = (torch.get_rng_state(), torch.cuda.get_rng_state(self.device))
        events = []
        norm_rope._matches_native.cache_clear()
        with torch.no_grad():
            kernels = norm_rope.extend(self.original, self.device, lambda name, **kw: events.append(name))
        self.assertTrue(torch.equal(before[0], torch.get_rng_state()))
        self.assertTrue(torch.equal(before[1], torch.cuda.get_rng_state(self.device)))
        self.assertNotIn("norm_rope", self.original)
        self.assertEqual(events, ["norm_rope" if "norm_rope" in kernels else "warning"])

    def test_broadcast_and_per_example_phases_checkpoint_and_strided_gradients(self):
        x = self.x
        moss = Norm(128).to(device=self.device, dtype=x.dtype).requires_grad_(False)
        moss.fused = True
        moss.weight.copy_(self.norm.weight)
        for batch, norm in ((1, self.norm), (2, moss)):
            phase = self.rand(batch, 113, 1, 64)
            angles = (phase.cos(), phase.sin())
            if batch == 1:
                grad = self.rand(2, 7, 113, 128).transpose(1, 2)
            else:
                grad = self.rand(x.numel() + 1)[1:].view_as(x)
            ref = norm_rope.normalized_rotary(x, norm, angles, self.original)
            dx, = torch.autograd.grad(ref, x, grad)
            with patch.object(norm_rope._NormRoPE, "apply", wraps=norm_rope._NormRoPE.apply) as op:
                actual = checkpoint(norm_rope.normalized_rotary, x, norm, angles, self.kernels, use_reentrant=False)
                got, = torch.autograd.grad(actual, x, grad)
                self.assertGreaterEqual(op.call_count, 1)
            for value, target in ((actual, ref), (got, dx)):
                diff = (value.float() - target.float()).norm() / target.float().norm()
                self.assertLess(diff.item(), 0.0003)
                if norm_rope._matches_native(self.device, self.kernel, self.original["rotate"]):
                    torch.testing.assert_close(value, target, rtol=0, atol=0)

    def test_fallback_for_views_eps_trainable_gains_inference_and_hooks(self):
        x = self.x
        phase = self.rand(1, 113, 1, 64)
        a = phase.cos(), phase.sin()
        norm = self.norm

        def fallback(value=x, angles=a):
            out = norm_rope.normalized_rotary(value, norm, angles, self.kernels)
            ref = norm_rope.normalized_rotary(value, norm, angles, self.original)
            torch.testing.assert_close(out, ref)
            return out

        with patch.object(norm_rope._NormRoPE, "apply", side_effect=AssertionError):
            with torch.no_grad():
                fallback()
            fallback(self.rand(x.numel() + 1)[1:].view_as(x))
            fallback(self.rand(2, 113, 7, 256)[..., ::2])
            fallback(x, (self.rand(1, 113, 1, 64).requires_grad_(), a[1]))
            with patch.object(norm, "eps", 1e-4):
                fallback()
            with norm.register_forward_hook(lambda *args: None):
                fallback()
            norm.requires_grad_(True)
            fallback().sum().backward()
            self.assertIsNotNone(norm.weight.grad)

    def test_first_op_on_fresh_autograd_thread_has_driver_context(self):
        # The CUDA autograd worker must not rely on an earlier ATen op to bind
        # its CUDA context. Test in a fresh process with a contiguous gradient.
        src = Path(__file__).resolve().parents[1] / "src"
        code = f"""
import sys, torch
sys.path.insert(0, {str(src)!r})
from lp_trainer.models import cuda_ops
dev = torch.device('cuda', torch.cuda.current_device())
kernels = cuda_ops.build_kernels(dev, False, lambda *a, **k: None)
x = torch.randn(1, 73, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
c = torch.ones(1, 73, 1, 64, device=dev, dtype=x.dtype)
grad = torch.randn_like(x)
out = cuda_ops.Rotate.apply(x, c, torch.zeros_like(c), kernels['rotate'])
dx, = torch.autograd.grad(out, x, grad)
torch.testing.assert_close(dx, grad, rtol=0, atol=0)
"""
        result = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf8", "replace")[-1800:])
