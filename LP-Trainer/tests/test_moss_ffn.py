"""Check MOSS FFN recomputation without real weights, including both cache tiers."""

import os
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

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
            for cache in (True, False):
                with patch.object(cuda_ops, "int8_operands", wraps=cuda_ops.int8_operands) as calls:
                    out = block(*args, cache_gate=cache)
                    gradients = torch.autograd.grad(out, targets, dy)
                forwards = [c.args[1] for c in calls.call_args_list if not c.args[2]]
                self.assertEqual(forwards.count(up.base), 1 if cache else 2)
                self.assertEqual(forwards.count(down.base), 1)
                self.assertTrue(torch.equal(out, ref))
                for actual, target in zip(gradients, expected, strict=True):
                    torch.testing.assert_close(actual, target, atol=0, rtol=0)
