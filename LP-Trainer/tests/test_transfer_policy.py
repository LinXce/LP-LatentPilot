"""Verify resource-aware placement and ordering across producer and consumer streams."""
import os
import unittest
from unittest.mock import patch

import torch

from lp_trainer.components.moss_image.memory import balance, prefetch_budget, projection_retention
from lp_trainer.kernels import ema
from lp_trainer.kernels.attention import Attention, _aligned, sdpa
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

    def test_projection_cache_uses_only_the_remainder(self):
        cfg = dict(components=dict(adapter="lora"), lora=dict(blocks=list(range(10, 42)), rank=32))
        plan = dict(microbatch_token_rows=4397)
        dit = dict(dim=3072, num_layers=42)
        for gates, used, budget in ((32, 1024, 1024), (9, 512, 4096), (0, 0, 512)):
            self.assertEqual(projection_retention(plan, cfg, dit, gates, used, budget), (0, used))
        saved = 5290 * MIB
        allowance = 7431 * MIB
        count, cost = projection_retention(plan, cfg, dit, 32, saved, allowance)
        self.assertGreater(count, 0)
        self.assertLessEqual(cost, allowance)
        self.assertGreaterEqual(cost - saved, count * 4 * 2 * 4397 * dit["dim"])
        for change in (dict(rank=128), dict(targets="ffn"), dict(blocks=[1, 2, 5]),
                       dict(projections=["q"]), dict(groups=[{"rank": 32}])):
            with patch.dict(cfg["lora"], change):
                self.assertEqual(projection_retention(plan, cfg, dit, 32, saved, allowance), (0, saved))
        cfg["components"]["adapter"] = "lokr"
        self.assertEqual(projection_retention(plan, cfg, dit, 32, saved, allowance), (0, saved))

    def test_retention_includes_the_cropped_output_and_padded_query(self):
        from lp_trainer.components.moss_image.memory import retention

        policy = Attention("auto", optimize_moss=True)
        self.assertEqual([policy.query_rows(n) for n in (512, 2048, 4097, 65535, 65537)],
                         [512, 2048, 4160, 65536, 65537])
        self.assertEqual(Attention("auto").query_rows(4097), 4097)
        cfg = dict(components=dict(adapter="lora"), lora=dict(blocks=[0], rank=32),
                   runtime=dict(compute_mode="fast_int8", activation_offload=False),
                   training=dict(gradient_checkpointing=True))
        dit = dict(num_layers=1, dim=3072, num_heads=24)
        plan = dict(microbatch_token_rows=4097, attention_rows=4160)
        expected = 4160 * (2 * 3072 + 4 * 24)
        self.assertEqual(retention(plan, cfg, dit, 256 * MIB + expected, 0, fused=False), (True, 0, expected))
        self.assertEqual(retention(plan, cfg, dit, 256 * MIB + expected - 1, 0, fused=False), (False, 0, 0))
        _, cost = projection_retention(plan, cfg, dit, 1, expected, 1024 * MIB)
        del plan["attention_rows"]
        _, original = projection_retention(plan, cfg, dit, 1, expected, 1024 * MIB)
        self.assertEqual(cost - original, 63 * 2 * 3072)

    def test_query_padding_keeps_all_tokens_and_crops_the_gradient(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        policy = Attention("auto", optimize_moss=True)
        with sdpa_kernel(SDPBackend.MATH), torch.random.fork_rng(devices=[]):
            torch.manual_seed(67)
            for length in (63, 64, 65):
                tensors = tuple(torch.randn(1, 2, length, 8, dtype=torch.float64, requires_grad=True)
                                for _ in range(3))
                out = _aligned(policy, *tensors, False)
                ref = torch.nn.functional.scaled_dot_product_attention(*tensors)
                torch.testing.assert_close(out, ref)
                grad = torch.randn_like(ref)
                for x, y in zip(torch.autograd.grad(out, tensors, grad),
                                torch.autograd.grad(ref, tensors, grad), strict=True):
                    torch.testing.assert_close(x, y)
                frozen = tuple(t.detach() for t in tensors)
                result = _aligned(policy, *frozen, True)
                self.assertFalse(result.requires_grad)
                self.assertFalse(any(t.requires_grad for t in frozen))
                torch.testing.assert_close(result, ref.detach())
        self.assertEqual(policy.aligned, 4)
        self.assertFalse(Attention("cudnn", optimize_moss=True).optimize_moss)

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

    def test_ema_overlap_fences_updates_and_drains_on_sampling_or_checkpoint(self):
        args = {"ema_device": "cpu", "ema_window": .3}
        params = {str(i): torch.randn(513, 2048, device=self.device) for i in range(3)}
        ref = Average(args, 64, self.device)
        fast = Average(args, 64, self.device, accelerated=True)
        ref.update(params)
        fast.update(params)
        for i in range(4):
            for p in params.values():
                p.add_(i + .5)
            ref.update(params)
            fast.update(params, defer=True)
            self.assertIsNotNone(fast.transfer.pending)
            if i == 0:
                # This operation reads parameters while the dedicated copy
                # stream updates the CPU shadow. No source mutation is legal yet.
                original = params["1"] @ params["1"].T
                fast.finish(during_forward=True)
                self.assertTrue(torch.isfinite(original).all())
            elif i == 1:
                saved = {k: v.clone() for k, v in params.items()}
                with fast.for_sampling(params, True):
                    for key, p in params.items():
                        self.assertTrue(torch.equal(p.cpu(), ref.shadow[key]))
                for key, p in params.items():
                    self.assertTrue(torch.equal(p, saved[key]))
            for key, value in ref.shadow.items():
                self.assertTrue(torch.equal(fast.shadow[key], value))
            self.assertIsNone(fast.transfer.pending)
        self.assertEqual(fast.transfer.overlaps, 1)

    def test_odd_length_block_replays_on_cuda_without_thread_local_policy(self):
        from torch.utils.checkpoint import checkpoint

        from lp_trainer.models.moss import AttentionBlock

        if not torch.backends.cudnn.is_available():
            self.skipTest("cuDNN required")
        block = AttentionBlock(3072, 24).to(device=self.device, dtype=torch.bfloat16).requires_grad_(False)
        block.attention_plan = Attention("auto", optimize_moss=True)
        inputs = tuple(torch.randn(1, 2049, 3072, device=self.device, dtype=torch.bfloat16,
                                   requires_grad=True) for _ in range(3))
        angles = torch.randn(1, 2049, 1, 64, device=self.device, dtype=torch.bfloat16)

        def run(q, k, v):
            # Force a full attention replay with the original residual shape.
            return (q + block.attend(q, k, v, (angles.cos(), angles.sin()))).square()

        with training_math(True):
            out = checkpoint(run, *inputs, use_reentrant=False, context_fn=retain_joint_attention)
            grads = torch.autograd.grad(out.float().mean(), inputs)
        self.assertEqual(out.shape, inputs[0].shape)
        self.assertEqual(block.attention_plan.aligned, 2)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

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
