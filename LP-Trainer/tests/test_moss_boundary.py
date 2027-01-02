"""BF16 edge, integer encoding and checkpoint replay on a real-width block."""
import os
from types import SimpleNamespace as NS
import unittest

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from lp_trainer.kernels import int8_gemm, moss_boundary
from lp_trainer.runtime import training_math
from tests import test_moss_ffn as fixture


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
class BoundaryTests(unittest.TestCase):
    def setUp(self):
        fixture.FFNCheckpoints.setUpClass()
        self.device = fixture.FFNCheckpoints.device
        self.enterContext(torch.random.fork_rng(devices=[self.device.index]))
        self.enterContext(training_math(True))
        self.enterContext(sdpa_kernel(SDPBackend.MATH))
        torch.manual_seed(912)
        self.block = fixture.FFNCheckpoints().block()
        self.model = NS(layers=[self.block])
        int8_gemm.enable(self.block, self.device, {"int8_gemm": "fused"}, fixture.silent)
        def draw(*shape):
            return torch.randn(*shape, device=self.device, dtype=torch.bfloat16)
        self.x = draw(2, 131, 3072)
        phase = draw(2, 131, 1, 64)
        self.args = ((phase.cos(), phase.sin()), draw(2, 6, 3072))

    def enable(self, *options):
        return moss_boundary.attach(self.model, self.device, self.fail_event, options)

    def fail_event(self, name, **event):
        self.fail(str(event))

    def test_frozen_prefix_and_noncontiguous_gains(self):
        for k, layer in self.block.proj.items():
            self.block.proj[k] = layer.base
        ref = self.block(self.x, *self.args)
        plans = self.enable("moss_frozen_ffn", "moss_residual_fusion")
        self.assertTrue(torch.equal(ref, self.block(self.x, *self.args)))
        self.assertEqual(plans["moss_frozen_ffn"].projected, 1)
        self.assertEqual(plans["moss_residual_fusion"].projected, 2)
        with self.block.proj["ffn_up_gate"].register_forward_hook(lambda *_: None):
            self.assertTrue(torch.equal(ref, self.block(self.x, *self.args)))
        self.assertEqual(plans["moss_frozen_ffn"].projected, 1)

    def test_both_gradients_and_weight_edges(self):
        x = self.x.requires_grad_()
        targets = x, *(p for p in self.block.parameters() if p.requires_grad)
        def run(cache):
            y = self.block(x, *self.args, cache_gate=cache)
            return (y.detach(), *torch.autograd.grad(y.float().square().mean(), targets))
        expected = run(True)
        plans = self.enable("moss_gate_gradient", "moss_residual_fusion")
        for cache in (True, False):
            for a, b in zip(run(cache), expected, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        for name, count in [("moss_gate_gradient", 2), ("moss_residual_fusion", 4)]:
            self.assertEqual(plans[name].summary()["used"], count, plans[name].summary())

    def test_independent_boundaries_all_gradients(self):
        x = self.x.requires_grad_()
        targets = x, *(p for p in self.block.parameters() if p.requires_grad)
        def run(gate, qkv, out):
            y = self.block(x, *self.args, cache_gate=gate, cache_projection=(qkv, out))
            return (y.detach(), *torch.autograd.grad(y.float().square().mean(), targets))
        expected = run(False, False, False)
        for qkv, out in [(False, True), (True, False), (True, True)]:
            for gate in (True, False):
                for actual, ref in zip(run(gate, qkv, out), expected, strict=True):
                    torch.testing.assert_close(actual, ref, atol=0, rtol=0)

    def test_single_attention_is_reached_through_real_width_joint_block(self):
        from lp_trainer.kernels.attention import Attention
        from lp_trainer.kernels.moss_attention import SingleAttention

        plan = self.block.attention_plan = Attention("auto", optimize_moss=True, fuse_query=True)
        branch = plan.single_plan = SingleAttention(self.device)
        self.assertIsNotNone(branch.kernels, branch.reason)
        self.enable("moss_gate_gradient", "moss_residual_fusion")
        phase, mod = self.args
        angles = tuple(t[:1] for t in phase)
        x = self.x[:1].requires_grad_()
        for keep in ((True, False), (False, True)):
            output = self.block(x, angles, mod[:1], cache_gate=True, cache_projection=keep)
            dx, = torch.autograd.grad(output.float().square().mean(), x)
            self.assertTrue(torch.isfinite(dx).all())
            self.assertGreater(dx.float().norm().item(), 0.)
        self.assertEqual((branch.used, branch.replays), (2, 2))
        self.assertFalse(branch.fallbacks)

    def test_packed_attention_local_replay(self):
        from torch.utils.checkpoint import checkpoint
        from lp_trainer.kernels.flash_varlen import FlashVarlen, pack_spec
        from lp_trainer.models.attention import joint_scope, retain_joint_attention

        plan = FlashVarlen(self.device)
        if plan.provider != "fa2_sm120":
            self.skipTest("local FA2 provider unavailable")
        mask = torch.arange(131, device=self.device)[None] < torch.tensor([[119], [131]], device=self.device)
        spec = pack_spec(mask[:, None, None, :], (119, 131))
        operands = tuple(self.x.view(2, 131, 24, 128).transpose(1, 2).clone().requires_grad_() for _ in range(3))
        def attend(q, k, v):
            with joint_scope():
                return plan.attend(q, k, v, spec)
        ref = attend(*operands)
        dy = torch.randn_like(ref)
        expected = torch.autograd.grad(ref, operands, dy)
        plan.reuse = True
        y = checkpoint(attend, *operands, use_reentrant=False, context_fn=retain_joint_attention)
        actual = torch.autograd.grad(y, operands, dy)
        self.assertEqual((plan.captured, plan.replayed), (1, 1))
        self.assertTrue(torch.equal(ref, y))
        for a, b in zip(actual, expected, strict=True):
            self.assertLess(float((a.float()-b.float()).norm()/b.float().norm()), .005)

    def test_modified_gradient_is_never_reused(self):
        plan = self.enable("moss_gate_gradient")["moss_gate_gradient"]
        base = self.block.proj["ffn_up_gate"].base
        packed = self.x.new_ones((1, 17, 16384))
        grad = plan.gradient(base, True, packed, packed[:, :, :8192])
        grad.zero_()
        self.assertIsNone(moss_boundary.take_gradient(grad, base))
        self.assertEqual(plan.summary()["used"], 0)
        self.assertFalse(hasattr(grad, "_lp_row_codes"))
