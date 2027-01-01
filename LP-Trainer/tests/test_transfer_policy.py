"""Verify resource-aware placement and ordering across producer and consumer streams."""
import os
import unittest
from unittest.mock import patch

import torch

from lp_trainer.components.moss_image.memory import balance, prefetch_budget
from lp_trainer.kernels import ema
from lp_trainer.kernels.attention import Attention, sdpa
from lp_trainer.kernels.transfer import ProjectionStream
from lp_trainer.models.attention import joint_scope, retain_joint_attention
from lp_trainer.models.paging import _TransferBuffers
from lp_trainer.optimization import Average
from lp_trainer.runtime import training_math

MIB = 2**20


class PolicyTests(unittest.TestCase):
    def test_balance_preserves_floor_and_reserve(self):
        plan = dict(microbatch_token_rows=4397, layer_bytes=[113373184] * 42, checkpoint_host_bytes=0)
        dit = dict(dim=3072, num_layers=42, ffn_dim=8192, num_heads=24)
        rt = dict(compute_mode="fast_int8", auto_offload=True, activation_offload=False)
        cfg = dict(components=dict(adapter="lora", base_model="moss_image_base"), runtime=rt,
                   training=dict(gradient_checkpointing=True), lora=dict(rank=32, dropout=0., blocks=list(range(10, 42))))

        def choose(initial=0, budget=13, host=24):
            need = (622 + (4608 if not initial else 2816)) * MIB + sum(plan["layer_bytes"][initial:])
            free = budget * 1024 * MIB
            count, live = balance(plan, cfg, dit, free, host*1024*MIB, initial, need)
            self.assertGreaterEqual(count, initial)
            self.assertEqual(live, need - sum(plan["layer_bytes"][initial:count]))
            if count > initial:
                window, pinned, staging = prefetch_budget(plan, dit, free, live, count, host*1024*MIB)
                self.assertFalse(staging)
                self.assertGreater(pinned, 0)
                self.assertLessEqual(live + window, free)
            return count

        self.assertGreater(choose(), 0)
        self.assertGreater(choose(32, 6), 32)
        self.assertEqual(choose(32, 6, 2), 32)
        for key, value in (("auto_offload", False), ("weight_prefetch", "off"), ("activation_offload", True),
                           ("activation_cache_mib", 0), ("ffn_chunk_rows", 512), ("kernel_mode", "legacy")):
            with patch.dict(rt, {key: value}):
                self.assertEqual(choose(), 0)
        with patch.dict(cfg["lora"], blocks=[1, 2, 31]):
            self.assertEqual(choose(), 0)

    def test_preference_is_local_and_fallbacks_stay_available(self):
        from torch.nn.attention import SDPBackend

        original = torch.are_deterministic_algorithms_enabled()
        for name, selected in (("flash", SDPBackend.FLASH_ATTENTION), ("math", SDPBackend.MATH),
                               ("efficient", SDPBackend.EFFICIENT_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION)):
            policy = Attention(name)
            self.assertEqual(policy.priority()[0], selected)
            self.assertEqual(len(set(policy.priority())), 4)
            with self.assertRaises(ValueError), training_math(True, policy):
                raise ValueError("interrupted")
            self.assertEqual(torch.are_deterministic_algorithms_enabled(), original)

    def test_selective_context_never_leaks_out_of_residual(self):
        from contextlib import nullcontext
        record, replay = retain_joint_attention()
        for mode in (record, replay):
            with self.assertRaises(ValueError), mode:
                self.assertNotIsInstance(joint_scope(), nullcontext)
                raise ValueError("cancel")
            self.assertIsInstance(joint_scope(), nullcontext)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda", torch.cuda.current_device())

    def test_prefetch_irregular_backward_misses_tail_and_abort(self):
        weights = [torch.full((n, 256), i+1, dtype=torch.int8) for i, n in enumerate((192, 256, 128, 64))]
        pool = _TransferBuffers(256 * 256, 3)
        stream = ProjectionStream(weights, pool, self.device)
        actual, expected = [], []
        order = (0, 1, 2, 3, 3, 2, 1, 0)
        for seq in (order, order, order[:4], (3, 1, 0, 2, 2), order):
            with stream.batch():
                for i in seq:
                    actual.append(stream.resolve(i, 0, weights[i], self.device).clone())
                    expected.append(weights[i])
        self.assertGreater(stream.summary()["hits"], 0)
        self.assertGreater(stream.summary()["reused"], 0)
        self.assertGreater(stream.summary()["discarded"], 0)
        with self.assertRaises(RuntimeError), stream.batch():
            stream.resolve(0, 0, weights[0], self.device)
            raise RuntimeError("stop")
        self.assertIsNone(stream.pending)
        self.assertIsNone(stream.trace)
        side = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(side), stream.batch():
            self.assertTrue(torch.equal(stream.resolve(2, 0, weights[2], self.device).cpu(), weights[2]))
        for x, y in zip(actual, expected, strict=True):
            self.assertTrue(torch.equal(x.cpu(), y))

    def test_ema_cpu_device_restore_and_low_host_memory(self):
        params = {str(i): torch.randn(513, 2048, device=self.device) for i in range(4)}
        params["tail"] = torch.ones(3, device=self.device)
        for target in ("cpu", "device"):
            args = dict(ema_device=target, ema_window=.35)
            ref = Average(args, 97, self.device)
            fast = Average(args, 97, self.device, accelerated=True)
            for step in range(4):
                for tensor in params.values():
                    tensor.mul_(.81).add_(step/3)
                ref.update(params)
                fast.update(params)
                for k, value in ref.shadow.items():
                    torch.testing.assert_close(fast.shadow[k], value, atol=0, rtol=0)
                if step == 1:
                    fast.shadow = {k: v.clone() for k, v in ref.shadow.items()}
        with patch("lp_trainer.models.paging.available_host_bytes", return_value=1):
            self.assertIsNone(ema.build(params, self.device))

    def test_attention_probe_and_gradient_rematerialization(self):
        from torch.utils.checkpoint import checkpoint
        policy = Attention("auto")
        x = torch.randn((1, 4, 64, 128), device=self.device, dtype=torch.bfloat16, requires_grad=True)
        def f(q):
            with joint_scope():
                return sdpa(q, q, q)
        with training_math(True, policy):
            out = checkpoint(f, x, use_reentrant=False, context_fn=retain_joint_attention)
            grad, = torch.autograd.grad(out.float().sum(), x)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(policy.summary()["probes"], 1)
        self.assertNotIn("unknown", policy.summary()["observed"])
