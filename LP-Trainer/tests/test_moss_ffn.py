"""Check MOSS FFN recomputation without real weights, including both cache tiers."""

import os
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from lp_trainer.kernels import lora_grad
from lp_trainer.methods import lora_int8
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.models import cuda_ops, int8_kernels, moss_ffn
from lp_trainer.models.moss import JointBlock
from lp_trainer.models.quant import FrozenProjection


def silent(*args, **kwargs):
    pass


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
class FFNCheckpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            raise unittest.SkipTest("native CUDA SM80+ required")
        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.kernels = cuda_ops.build_kernels(cls.device, True, silent)
        if not cls.kernels:
            raise unittest.SkipTest("NVRTC unavailable")

    def block(self):
        with torch.device("meta"):
            block = JointBlock(3072, 24, 8192)
        block.kernels = self.kernels
        for norm in (block.q_norm, block.k_norm, block.norm1, block.norm2):
            norm.fused = True
            norm.weight = torch.nn.Parameter(torch.ones(norm.weight.shape, device=self.device,
                                                         dtype=torch.bfloat16), requires_grad=False)
        for key, spec in block.proj.items():
            w = torch.randint(-110, 110, spec.weight.shape, device=self.device, dtype=torch.int8)
            scale = torch.rand(w.size(0), device=self.device) * .0002 + .00003
            base = FrozenProjection(w, scale=scale, rotation=256)
            base.kernels = self.kernels
            layer = LoRALinear(base, 32, 128, self.device, 0.)
            layer.fused_add = True
            with torch.no_grad():
                layer.up.normal_(std=.01)
            block.proj[key] = layer
        lora_int8.enable(block.proj.values(), self.device, silent)
        int8_kernels.enable(block, self.device, silent)
        return block

    def test_lokr_fusion_and_gate_replay_preserve_block_gradients(self):
        from lp_trainer.kernels import int8_gemm, lokr
        from lp_trainer.methods.lokr import LoKrLinear
        from lp_trainer.runtime import training_math

        self.enterContext(torch.random.fork_rng(devices=[self.device.index]))
        self.enterContext(training_math(True))
        self.enterContext(sdpa_kernel(SDPBackend.MATH))
        torch.manual_seed(782)
        block = self.block()
        gemm = int8_gemm.Plan(self.device, silent, False)
        for key, original in block.proj.items():
            layer = LoKrLinear(original.base, dict(factor=8, rank=32, alpha=80, dropout=0.), self.device)
            layer.base.gemm_plan = gemm
            with torch.no_grad():
                layer.lokr_w2_a.normal_(std=.01)
            block.proj[key] = layer
        x = torch.randn(2, 65, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        phase = torch.randn(2, 65, 1, 64, device=self.device, dtype=x.dtype)
        mod = torch.randn(2, 6, 3072, device=self.device, dtype=x.dtype)
        dy = torch.randn_like(x)
        inputs = (x, (phase.cos(), phase.sin()), mod, None)
        params = (x, *(p for p in block.parameters() if p.requires_grad))
        ref = block(*inputs)
        expected = torch.autograd.grad(ref, params, dy)
        self.assertFalse(moss_ffn.eligible(block))
        plan = lokr.enable(block.proj.values(), self.device, silent)
        self.assertTrue(moss_ffn.eligible(block))
        self.assertTrue(moss_ffn.can_retain_projections(block))
        for field, value in (("mix_plan", None), ("factor", 4), ("rank_dropout", .1),
                             ("compute_dtype", torch.float32)):
            with patch.object(block.proj["q"], field, value):
                self.assertFalse(moss_ffn.can_retain_projections(block))
        for cache, retain in ((None, False), (False, False), (True, False), (True, True)):
            with self.subTest(cache=cache, retain=retain):
                block.retain_projections = retain
                with patch.object(cuda_ops, "int8_operands", wraps=cuda_ops.int8_operands) as calls:
                    actual = block(*inputs, cache_gate=cache)
                    gradients = torch.autograd.grad(actual, params, dy)
                if retain:
                    forwards = [c.args[1] for c in calls.call_args_list if not c.args[2]]
                    for key in "qkvo":
                        self.assertEqual(forwards.count(block.proj[key].base), 1)
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                for grad, target in zip(gradients, expected, strict=True):
                    torch.testing.assert_close(grad, target, rtol=0, atol=0)
        self.assertGreater(plan.summary()["used"], 0)
        self.assertGreater(plan.summary()["fused_projections"], 0)

    def test_attention_only_avoids_replaying_frozen_output(self):
        from lp_trainer.models.residual import checkpoint_residual

        self.enterContext(torch.random.fork_rng(devices=[self.device.index]))
        self.enterContext(sdpa_kernel(SDPBackend.MATH))
        torch.manual_seed(608)
        block = self.block()
        for key in ("ffn_up_gate", "ffn_down"):
            block.proj[key] = block.proj[key].base
        x = torch.randn(1, 67, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        phase = torch.randn(1, 67, 1, 64, device=self.device, dtype=x.dtype)
        mod = torch.randn(1, 6, 3072, device=self.device, dtype=x.dtype)
        inputs = (x, (phase.cos(), phase.sin()), mod, None)
        targets = (x, *(p for p in block.parameters() if p.requires_grad))
        reference = checkpoint(block, *inputs, use_reentrant=False)
        dy = torch.randn_like(x)
        expected = torch.autograd.grad(reference, targets, dy)
        down = block.proj["ffn_down"]
        with patch.object(down, "forward", wraps=down.forward) as calls:
            actual = checkpoint_residual(block, *inputs, down=down, addcmul=True)
            gradients = torch.autograd.grad(actual, targets, dy)
            self.assertEqual(calls.call_count, 1)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(gradients, expected, rtol=0, atol=0)

    def test_gradient_fusion_with_cache_and_chunk_replay(self):
        from lp_trainer.runtime import training_math

        with training_math(True), sdpa_kernel(SDPBackend.MATH):
            torch.manual_seed(567)
            block = self.block()
            x = torch.randn(2, 65, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
            phase = torch.randn(2, 65, 1, 64, device=self.device, dtype=x.dtype)
            mod = torch.randn(2, 6, 3072, device=self.device, dtype=x.dtype)
            dy = torch.randn_like(x)
            inputs = (x, (phase.cos(), phase.sin()), mod, None)
            targets = (x, *(p for p in block.parameters() if p.requires_grad))
            for kwargs in (dict(cache_gate=False), dict(cache_gate=True), dict(ffn_width=33)):
                for layer in block.proj.values():
                    layer.base.lora_grad = None
                ref = torch.autograd.grad(block(*inputs, **kwargs), targets, dy)
                plan = lora_grad.enable(block.proj.values(), self.device, {}, silent)
                actual = torch.autograd.grad(block(*inputs, **kwargs), targets, dy)
                self.assertGreater(plan.summary()["calls"], 0)
                self.assertGreater(plan.summary()["used"], 0)
                for got, expected in zip(actual, ref, strict=True):
                    torch.testing.assert_close(got, expected, atol=0, rtol=0)

    def test_split_skips_only_frozen_replay_and_keeps_all_adapter_gradients(self):
        self.enterContext(torch.random.fork_rng(devices=[self.device.index]))
        self.enterContext(sdpa_kernel(SDPBackend.MATH))  # avoid nondeterministic cuDNN backward here
        torch.manual_seed(61)
        block = self.block()
        self.assertTrue(moss_ffn.eligible(block))
        up, down = block.proj["ffn_up_gate"], block.proj["ffn_down"]
        with patch.object(down, "int8_up", None):
            self.assertFalse(moss_ffn.eligible(block))
        with patch.object(up, "dropout", .1):
            self.assertFalse(moss_ffn.eligible(block))
        params = tuple(p for p in block.parameters() if p.requires_grad)
        self.assertEqual(len(params), 12)
        for batch, rows, grad_input in ((1, 65, False), (2, 37, True)):
            def sample(*shape):
                return torch.randn(shape, device=self.device, dtype=torch.bfloat16)

            x = sample(batch, rows, 3072).requires_grad_(grad_input)
            args = (x, (sample(batch, rows, 1, 64), sample(batch, rows, 1, 64)), sample(batch, 6, 3072), None)
            dy = torch.randn_like(x)
            targets = params + ((x,) if grad_input else ())
            ref = checkpoint(block, *args, use_reentrant=False)
            expected = torch.autograd.grad(ref, targets, dy)
            split = block(*args, split_rng=False)
            self.assertTrue(torch.equal(split, ref))
            for actual, target in zip(torch.autograd.grad(split, targets, dy), expected, strict=True):
                torch.testing.assert_close(actual, target, atol=0, rtol=0)
            self.assertTrue(moss_ffn.can_retain_projections(block))
            with patch.object(block.proj["q"], "int8_up", None):
                self.assertFalse(moss_ffn.can_retain_projections(block))
            for cache, retain in ((True, False), (False, False), (True, True)):
                block.retain_projections = retain
                with patch.object(cuda_ops, "int8_operands", wraps=cuda_ops.int8_operands) as calls:
                    out = block(*args, cache_gate=cache)
                    gradients = torch.autograd.grad(out, targets, dy)
                forwards = [c.args[1] for c in calls.call_args_list if not c.args[2]]
                self.assertEqual(forwards.count(up.base), 1 if cache else 2)
                self.assertEqual(forwards.count(down.base), 1)
                if retain:
                    for key in "qkvo":
                        self.assertEqual(forwards.count(block.proj[key].base), 1)
                block.retain_projections = False
                self.assertTrue(torch.equal(out, ref))
                for actual, target in zip(gradients, expected, strict=True):
                    torch.testing.assert_close(actual, target, atol=0, rtol=0)
