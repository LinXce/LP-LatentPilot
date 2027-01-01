import os
import unittest

import torch
from torch.utils.checkpoint import checkpoint

from lp_trainer.kernels.ffn import chunk_limit, partition
from lp_trainer.models.moss import JointBlock


class ChunkTests(unittest.TestCase):
    def test_policy_respects_accuracy_and_budget(self):
        cfg = dict(runtime=dict(compute_mode="fast_int8", low_vram=True),
                   components=dict(base_model="moss_image_sft", adapter="lora"),
                   training=dict(gradient_checkpointing=True), lora={})
        self.assertGreater(chunk_limit(cfg), 0)
        cfg["runtime"].update(ffn_chunk_rows=1024)
        self.assertEqual(chunk_limit(cfg), 1024)
        for part, name, value in (("runtime", "kernel_mode", "legacy"), ("runtime", "device", "cpu"),
                                  ("components", "base_model", "krea2"), ("components", "adapter", "lokr"),
                                  ("runtime", "compute_mode", "deterministic"), ("lora", "dropout", .1),
                                  ("lora", "mod_rank", 4), ("training", "gradient_checkpointing", False)):
            self.assertFalse(chunk_limit({**cfg, part: {**cfg[part], name: value}}))

    def test_partition_handles_odd_lengths_and_microbatches(self):
        self.assertEqual(partition(2, 16, 32), 0)
        self.assertEqual(partition(2, 17, 32), 9)
        self.assertEqual(partition(1, 4097, 0), 0)
        for rows in (1, 2, 4):
            for size in (193, 513, 4097, 8193):
                self.assertLessEqual(partition(rows, size, 192) * rows, 192)

    def test_forward_backward_and_padding_across_uneven_splits(self):
        torch.manual_seed(183)
        for batch in (1, 2):
            block = JointBlock(32, 4, 64)
            x = torch.randn(batch, 19, 32, requires_grad=True)
            mod = torch.randn(batch, 6, 32, requires_grad=True)
            a = torch.randn(batch, 19, 1, 4)
            mask = torch.rand(batch, 1, 1, 19) > .2
            dy = torch.randn_like(x)
            variables = x, mod, *block.parameters()
            ref = checkpoint(block, x, (a.cos(), a.sin()), mod, mask, use_reentrant=False)
            grads = torch.autograd.grad(ref, variables, dy)
            actual = block(x, (a.cos(), a.sin()), mod, mask, ffn_width=7)
            torch.testing.assert_close(actual, ref, atol=2.e-5, rtol=1.e-5)
            for got, expected in zip(torch.autograd.grad(actual, variables, dy), grads, strict=True):
                torch.testing.assert_close(got, expected, atol=4.e-5, rtol=1.e-4)

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
    def test_real_width_gate_with_bf16_and_lora_gradients(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from lp_trainer.methods.lora import LoRALinear
        from lp_trainer.models.cuda_ops import build_kernels
        from lp_trainer.runtime import training_math

        torch.manual_seed(905)
        with training_math(True), sdpa_kernel(SDPBackend.MATH):
            block = JointBlock(256, 2, 8192).bfloat16().cuda().requires_grad_(False)
            block.kernels = build_kernels(torch.device("cuda"), False, lambda *a, **k: None)
            variables = []
            for k in ("ffn_up_gate", "ffn_down"):
                p = LoRALinear(block.proj[k], 32, 32, "cuda", 0.)
                p.up.data.normal_(std=.01)
                p.fused_add = True
                variables.extend((p.down, p.up))
                block.proj[k] = p
            x = torch.randn(2, 237, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            mod = torch.randn(2, 6, 256, device=x.device, dtype=x.dtype)
            a = torch.randn(2, 237, 1, 64, device=x.device, dtype=x.dtype)
            args = x, (a.cos(), a.sin()), mod, None
            dy = torch.randn_like(x)
            variables.append(x)
            ref = block(*args)
            grads = torch.autograd.grad(ref, variables, dy)
            out = block(*args, ffn_width=128)
            def relative(actual, expected):
                return (actual.float()-expected.float()).norm() / expected.float().norm().clamp_min(1.e-6)
            self.assertLess(relative(out, ref).item(), 0.005)
            for got, expected in zip(torch.autograd.grad(out, variables, dy), grads, strict=True):
                self.assertLess(relative(got, expected).item(), .025)
