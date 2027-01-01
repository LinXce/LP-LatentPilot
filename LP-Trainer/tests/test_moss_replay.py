"""Check adaptive MOSS replay costs, graph lifetimes and numerical parity on CPU."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from lp_trainer.components.moss_image.memory import gate_retention, projection_retention, retention
from lp_trainer.components.moss_image.replay import Layout, ReplayBudget
from lp_trainer.components.moss_image.training import MossSession
from lp_trainer.kernels.lora_down import Plan
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.models.moss import JointBlock, gated
from lp_trainer.models.moss_ffn import compact_qkv


class ReplayPolicy(unittest.TestCase):
    def setUp(self):
        self.dit = dict(dim=3072, num_heads=24, ffn_dim=8192, num_layers=42)
        self.cfg = dict(components=dict(adapter="lora"),
                        runtime=dict(activation_cache_mib=7850, compute_mode="fast_int8", kernel_mode="experimental",
                                     activation_offload=False, adaptive_cache=True),
                        training=dict(gradient_checkpointing=True),
                        lora=dict(blocks=list(range(10, 42)), rank=32))
        self.plan = dict(microbatch_token_rows=4257, attention_rows=4288)
        _, self.keep, self.limit = retention(self.plan, self.cfg, self.dit, 12000 * 2**20, 0, fused=True)

    def test_same_budget_and_dynamic_controls(self):
        gates, cost = gate_retention(self.plan, self.cfg, self.dit, self.keep, self.limit)
        groups, old = projection_retention(self.plan, self.cfg, self.dit, gates, cost, self.limit)
        self.assertEqual((gates, groups), (32, 21))
        policy = ReplayBudget(self.plan, self.dit, 32, 32, 1, self.limit, compact=True)
        self.assertEqual(policy.full[:2], (32, 26))
        self.assertLessEqual(policy.full.size, old)
        self.assertEqual(policy.select(4257, 4288), policy.full)
        self.assertEqual(policy.summary()["expected_replays"], 24)
        self.assertGreater(policy.select(4217, 4224).projections, policy.full.projections)
        layers = [NS(proj={"ffn_up_gate": NS(cache_rows=4257)}, retain_projections=10 <= i < 36)
                  for i in range(42)]
        model = NS(layers=layers, cached_gates=32, uncheckpointed_prefix=10, retain_attention=True)
        controls = MossSession.activation_controls(NS(
            model=model, replay_budget=policy, reduced_bytes=policy.reduced.size,
            _acceleration=dict(retention_bytes=policy.full.size, retained_projections=26)))
        controls.apply(1)
        self.assertEqual(policy.select(4257, 4288), policy.reduced)
        self.assertEqual(model.cached_gates, policy.reduced.gates)
        self.assertGreater(policy.reduced.projections, 0)
        self.assertEqual(sum(x.retain_projections for x in layers), policy.reduced.projections)
        self.assertEqual(controls.increment(1, 2), policy.full.size - policy.reduced.size)
        controls.apply(0)
        self.assertEqual(policy.select(4257, 4288), Layout(0, 0, 0))
        self.assertFalse(model.retain_attention)
        controls.apply(2)
        self.assertTrue(model.retain_attention)
        self.assertEqual(policy.select(4257, 4288), policy.full)
        self.assertEqual(policy.select(4258, 4288), Layout(0, 0, 0))
        self.assertEqual(policy.select(4257, 4352), Layout(0, 0, 0))
        self.assertEqual(policy.summary()["oversize"], 2)
        self.assertEqual(policy.summary()["disabled"], 1)
        self.assertEqual(policy.summary()["microbatches"], 7)

    def test_late_hook_replays_group_instead_of_overrunning_the_compact_budget(self):
        policy = ReplayBudget(self.plan, self.dit, 32, 32, 1, self.limit, compact=True)
        policy.select(4257, 4288)
        block = JointBlock(64, 2, 128)
        block.qkv_plan = Plan("packed_qkv")
        with block.norm1.register_forward_hook(lambda *args: None):
            self.assertFalse(policy.retain_group(block, torch.empty(1, 64, 64)))
        self.assertEqual(policy.summary()["rejected_groups"], 1)
        self.assertEqual(policy.summary()["expected_replays"], 28)

    def test_multibatch_and_tail_account_for_backing_storage(self):
        plan = dict(microbatch_token_rows=8514, attention_rows=8576, microbatch_items=2)
        for factor, compact, segmented in ((1, True, False), (1, False, False), (8, False, False),
                                           (1, True, True), (1, False, True), (8, False, True)):
            plan["segmented_attention"] = segmented
            policy = ReplayBudget(plan, self.dit, 32, 32, factor, self.limit, compact=compact)
            self.assertLess(policy.full.gates, 32)
            self.assertGreater(policy.select(4097, 4160).projections, 0)
            for level, cap in ((1, policy.reduced.size), (2, policy.full.size)):
                policy.level = level
                for length in (2048, 3651, 3784, 4097, 4217, 4257):
                    for batch in (1, 2):
                        rows, padded = length * batch, ((length + 63) // 64) * 64 * batch
                        gates, groups, used = policy.select(rows, padded, batch=batch)
                        capacity = 8514 if rows <= 8514 <= rows + rows // 8 else rows
                        fixed = (padded * 6240 + 64 * (2 * rows * factor + 19456 // factor)) * 32
                        extra = 32 * (2 * rows * factor + 6144 // factor) + 64 if factor == 8 else 32 * (rows + 6144)
                        copies = (3 if compact else 4) + int(batch > 1 and (padded > rows or segmented))
                        group = 2 * ((copies * rows + padded) * 3072 + 4 * extra)
                        self.assertEqual(used, fixed + gates * capacity * 32768 + groups * group)
                        self.assertLessEqual(used, cap)
                        if batch == 1:
                            fixed_full = (8576 * 6240 + 64 * (2 * 8514 * factor + 19456 // factor)) * 32
                            self.assertLessEqual(used - fixed, cap - fixed_full)
                        self.assertGreaterEqual(gates, 1)
                        self.assertLessEqual(max(gates, groups), 32)

    def test_switching_to_a_tail_does_not_spend_released_attention_blocks_on_large_gates(self):
        plan = dict(microbatch_token_rows=8514, attention_rows=8576, microbatch_items=2,
                    segmented_attention=True)
        policy = ReplayBudget(plan, self.dit, 32, 32, 1, 5147795456, compact=True)
        for tier, level in ((policy.full, 2), (policy.reduced, 1)):
            policy.level = level
            self.assertEqual(policy.select(8514, 8576, batch=2), tier)
            tail = policy.select(4257, 4288, batch=1)
            self.assertEqual(tail.gates, 2 * tier.gates)
            self.assertEqual(tail.projections, 0)
            self.assertEqual(policy.select(8514, 8576, batch=2), tier)
        self.assertEqual(policy.summary()["microbatches"], 6)
        self.assertLessEqual(policy.peak, policy.full.size)

    def test_factor16_rank_zero_accounts_for_both_full_w2_projections(self):
        rows, padded = 4257, 4288
        for rank in (0, 16, 32, 64, 192):
            policy = ReplayBudget(self.plan, self.dit, 32, rank, 16, self.limit)
            pair = (rank * (32 * rows + 1216) if rank
                    else rows * (3072 + 8192) + 3 * 192 * 512)
            fixed = 32 * (padded * 6240 + 2 * pair)
            adapter = 256 + (rank * (32 * rows + 384) if rank else 2 * rows * 3072 + 192 ** 2)
            group = 2 * ((4 * rows + padded) * 3072 + 4 * adapter)
            for level, cap in ((1, policy.reduced.size), (2, policy.full.size)):
                policy.level = level
                gates, groups, used = policy.select(rows, padded)
                self.assertEqual(used, fixed + gates * rows * 32768 + groups * group)
                self.assertLessEqual(used, min(self.limit, cap))
            if not rank:
                self.assertGreater(fixed, 3500 * 2**20)
                self.assertLess(gates, 32)

    def test_scope_and_sparse_or_hooked_fallback(self):
        run = NS(cfg=self.cfg, adapter=NS(id="lora"))
        obj = NS(run=run, model=NS(layers=[None] * 42), retention_plan=self.plan)
        with patch("lp_trainer.models.moss_ffn.can_retain_projections", return_value=True), \
                patch("lp_trainer.models.moss_ffn.compact_qkv", return_value=False):
            plan = MossSession._replay_budget(obj, 10, self.dit, self.limit)
            self.assertFalse(plan.compact)
            self.assertEqual(plan.full[:2], (32, 21))
            for changes in (dict(kernel_mode="auto"), dict(adaptive_cache=False), dict(low_vram=True)):
                with patch.dict(self.cfg["runtime"], changes):
                    self.assertIsNone(MossSession._replay_budget(obj, 10, self.dit, self.limit))
            with patch.dict(self.cfg["lora"], blocks=[10, 12, 41]):
                self.assertIsNone(MossSession._replay_budget(obj, 10, self.dit, self.limit))


class ReplayGradients(unittest.TestCase):
    def test_packed_reduction_releases_input_and_preserves_deltas(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(sdpa_kernel(SDPBackend.MATH))
        self.enterContext(patch("lp_trainer.models.moss_ffn.PackedGate.apply", lambda x, k: gated(*x.chunk(2, -1))))
        torch.manual_seed(412)
        for mode in ("packed_qkv", "shared_int8"):
            block = JointBlock(64, 2, 128).bfloat16().requires_grad_(False)
            block.qkv_plan = Plan(mode)
            # Use the real BF16 and quantized-surrogate math without making a
            # CUDA device mandatory. Only the dispatch guard is substituted.
            block.qkv_plan._can_run = lambda x, layers: True
            for key, base in block.proj.items():
                base.scale, base.kernels, base.rotation = torch.ones(1, 1), None, 0
                layer = LoRALinear(base, 16, 32, "cpu", 0.)
                layer.fused_add = True
                if mode == "shared_int8" and key in "qkv":
                    layer.down_plan = block.qkv_plan
                with torch.no_grad():
                    layer.up.normal_(std=.013)
                block.proj[key] = layer
            self.assertTrue(compact_qkv(block))
            with block.proj["q"].register_forward_hook(lambda *args: None):
                self.assertFalse(compact_qkv(block))
            for requires_grad in (False, True):
                x = torch.randn(1, 71, 64, dtype=torch.bfloat16, requires_grad=requires_grad)
                mod = torch.randn(1, 6, 64, dtype=x.dtype)
                phase = torch.randn(1, 71, 1, 16, dtype=x.dtype)
                args = x, (phase.cos(), phase.sin()), mod
                params = tuple(p for p in (x, *block.parameters()) if p.requires_grad)
                ref, baseline = self.measure(block, args, params, False)
                actual, compact = self.measure(block, args, params, True)
                self.assertGreaterEqual(baseline - compact, x.nbytes)
                for a, b in zip(actual, ref, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    @staticmethod
    def measure(block, args, params, compact):
        held = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            held[storage.data_ptr()] = storage.nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = block(*args, cache_gate=True, cache_projection=True, compact_qkv=compact)
        grads = torch.autograd.grad(out.float().square().mean(), params)
        return (out, *grads), sum(held.values())
