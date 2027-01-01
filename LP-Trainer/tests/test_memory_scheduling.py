"""No model or driver access. Check placement, memory pressure and policy invariants."""

import copy
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from lp_trainer.components import checkpointing
from lp_trainer.components.adaptive import AdaptiveCache, Retention, controller
from lp_trainer.components.memory import estimate_flow, place, planning_space, preview_schedule
from lp_trainer.components.memory_pressure import BatchDemand, Reading
from lp_trainer.components.moss_image.memory import estimate as moss_estimate
from lp_trainer.components.residency import Residency
from lp_trainer.components.scheduling import (
    MIB,
    checkpoint_mode,
    checkpoint_stats,
    dynamic_offload,
    partial_attention,
)


def config(**runtime):
    return {
        "training": dict(gradient_checkpointing=True, precision="bf16", optimizer="muon",
                         batch_size=2, ema_window=0, ema_device="cpu", gradient_accumulation_steps=1),
        "runtime": {**dict(device="cuda", auto_offload=True, offload_blocks=1, activation_offload=False,
                            adaptive_cache=True, train_reserve_gib=1., compute_mode="fast_bf16"), **runtime},
    }


def estimate(cfg):
    # Integer dimensions only. The largest bucket may not appear until late.
    data = [dict(bucket=(512, 512), repeats=1), dict(bucket=(1024, 1024), repeats=4)]
    return estimate_flow(cfg, data, 100_000, 128, 16, 3072, 12,
                         [256 * MIB] * 12, 300 * MIB, 768 * MIB, eager_per_row=20 * 3072 * 2)


class PlacementTests(unittest.TestCase):
    def test_preview_staging_respects_optional_host_budget(self):
        cfg = config(offload_blocks=4, weight_prefetch="overlap")
        plan = estimate(cfg)
        card = dict(name="Fixture", free_mib=48000)
        def run(host):
            return preview_schedule(cfg, plan, card, host=host*MIB)
        before = copy.deepcopy(plan)
        self.assertNotIn("prefetch_host_limited", preview_schedule(cfg, plan, card))
        self.assertTrue(run(3583)["prefetch_host_limited"])
        self.assertEqual(run(3584)["prefetch_host_bytes"], 512*MIB)
        self.assertTrue(run(3584)["prefetch_staging"])
        self.assertFalse(run(4096)["prefetch_staging"])
        self.assertEqual(run(4096)["prefetch_host_bytes"], 1024*MIB)
        self.assertEqual(before, plan)
        cfg["runtime"]["weight_prefetch"] = "off"
        self.assertNotIn("prefetch_host_limited", run(1024))

    def test_modes_obey_explicit_switches(self):
        for change, expected in [
            ({}, "adaptive"), ({"device": "cpu"}, "fixed"),
            ({"compute_mode": "deterministic"}, "fixed"), ({"low_vram": True}, "compact"),
            ({"activation_offload": True}, "host"), ({"adaptive_cache": False}, "selective"),
            ({"activation_cache_mib": 0}, "fixed"),
        ]:
            cfg = config(**change)
            self.assertEqual(checkpoint_mode(cfg), expected)
            self.assertEqual(dynamic_offload(cfg), expected == "adaptive" or "activation_cache_mib" in change)
        cfg = config()
        cfg["training"]["gradient_checkpointing"] = False
        self.assertEqual(checkpoint_mode(cfg), "off")
        self.assertFalse(dynamic_offload(cfg))
        self.assertEqual(estimate(cfg)["schedule"]["margin_bytes"], 0)

    def test_free_budget_and_preview_share_minimum_without_overwriting_parameters(self):
        cfg = config(vram_budget_gib=4)
        before = copy.deepcopy(cfg)
        plan = estimate(cfg)
        self.assertGreater(plan["schedule"]["margin_bytes"], 0)
        self.assertGreater(plan["offloaded_blocks"], 1)
        self.assertEqual(plan["microbatch_token_rows"], 2 * (4096 + 128))
        original = copy.deepcopy(plan)
        for free in (0, 2400, 3400, 6000, 48000):
            card = dict(name="Fixture", free_mib=free)
            result = preview_schedule(cfg, plan, card)
            available = planning_space(cfg["runtime"], free * MIB)
            self.assertEqual(result["available_bytes"], available)
            count, need = place(plan, cfg["runtime"], available)
            self.assertEqual((result["planned_blocks"], result["planned_bytes"]), (count, need))
            self.assertGreaterEqual(count, plan["offloaded_blocks"])
            self.assertEqual(result["shortfall_bytes"], max(0, need - available))
            self.assertTrue(need <= available or count == 12)
        self.assertEqual(planning_space(cfg["runtime"], 8000*MIB, 512*MIB), 3584*MIB)
        self.assertEqual(planning_space(cfg["runtime"], 8000*MIB, 6000*MIB), 0)
        self.assertEqual(cfg, before)
        self.assertEqual(plan, original)

    def test_manual_floor_unknown_device_and_slack(self):
        for blocks in (0, 3, 12):
            cfg = config(auto_offload=False, offload_blocks=blocks)
            plan = estimate(cfg)
            snap = preview_schedule(cfg, plan, dict(name="Fixture", free_mib=512))
            self.assertEqual(snap["planned_blocks"], blocks)
            self.assertFalse(snap["dynamic_offload"])
            self.assertEqual(snap["margin_bytes"], 0)
        cfg = config(train_reserve_gib=6.)
        plan = estimate(cfg)
        self.assertNotIn("planned_blocks", preview_schedule(cfg, plan, None))
        self.assertEqual(plan["schedule"]["margin_bytes"], 0)
        cfg["training"]["gradient_accumulation_steps"] = 8
        self.assertEqual(estimate(cfg), plan)
        compact = config(low_vram=True, activation_offload=True)
        self.assertEqual(preview_schedule(compact, estimate(compact), None)["planned_blocks"], 12)

    def test_partial_attention_never_exceeds_cache_or_changes_the_full_path(self):
        cfg = config()
        for budget, expected in ((-1, 0), (0, 0), (7, 0), (8, 1), (35, 4), (39, 4), (40, 0), (54, 0)):
            self.assertEqual(partial_attention(cfg, 5, 8, budget), expected)
        for change in (dict(adaptive_cache=False), dict(low_vram=True), dict(activation_offload=True),
                       dict(activation_cache_mib=0), dict(compute_mode="deterministic")):
            self.assertEqual(partial_attention(config(**change), 10, 2, 5), 0)

    def test_attention_only_reduces_to_a_prefix_without_changing_checkpoint_count(self):
        for blocks, full in ((31, True), (9, False)):
            model = NS(gradient_checkpointing=True, uncheckpointed_prefix=11, retain_attention=full,
                       retained_attention_blocks=0 if full else blocks)
            plan = Retention(100 * blocks + 32, reduced_bytes=100 * (blocks if full else blocks // 2))
            plan.track_attention(model, full_blocks=31)
            self.assertEqual(plan.levels(), (0, 1, 2))
            self.assertEqual(plan.increment(0, 1), 100 * (blocks // 2))
            for level, count in ((1, blocks // 2), (0, 0), (2, blocks)):
                plan.apply(level)
                stats = checkpoint_stats(model, 42)
                self.assertEqual(stats["checkpoint_blocks"], 31)
                self.assertEqual(stats["checkpoint_attention_blocks"], count)
            self.assertEqual(model.retain_attention, full)
            self.assertEqual(model.retained_attention_blocks, 0 if full else blocks)

    def test_actual_checkpoint_scope_respects_first_trainable_block(self):
        self.assertEqual(checkpoint_stats(None, 32), {})
        manual = NS(gradient_checkpointing=False, retain_attention=True, first_adapted=10)
        self.assertEqual(checkpoint_stats(manual, 42), dict(
            checkpoint_total_blocks=42, checkpoint_blocks=0, checkpoint_attention_blocks=0))
        manual.gradient_checkpointing = True
        self.assertEqual(checkpoint_stats(manual, 42), dict(
            checkpoint_total_blocks=42, checkpoint_blocks=32, checkpoint_attention_blocks=32))
        for prefix in ("first_adapted", "uncheckpointed_prefix"):
            model = NS(gradient_checkpointing=True, retained_attention_blocks=7)
            setattr(model, prefix, 10)
            retention = Retention(700, reduced_bytes=300)
            retention.track(model, "retained_attention_blocks", 0, 3)
            policy = AdaptiveCache(retention, 0, resources=dict(layer_bytes=[10]*42), model=model)
            for level, count in ((2, 7), (1, 3), (0, 0), (2, 7)):
                retention.apply(level)
                self.assertEqual(policy.checkpoint_stats(), dict(
                    checkpoint_total_blocks=42, checkpoint_blocks=32, checkpoint_attention_blocks=count))


class AutoCheckpointTests(unittest.TestCase):
    @staticmethod
    def config(model="moss_image_base", **runtime):
        cfg = config(auto_checkpoint=True, **runtime)
        cfg.update(components=dict(base_model=model, adapter="lora"), lora=dict(blocks=[3, 8], rank=32))
        return cfg

    def test_preview_respects_suffix_budget_and_live_recheck(self):
        for model in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            cfg = self.config(model)
            cfg["lora"]["groups"] = [dict(blocks=[8]), dict(blocks=[5, 9])]
            plan = estimate(cfg)
            runtime = cfg["runtime"]
            snap = preview_schedule(cfg, plan, dict(name="Large", free_mib=48000))
            self.assertEqual(snap["checkpoint_span"], 7)
            self.assertTrue(snap["checkpoint_eager"])
            self.assertNotIn("checkpoint_eager", plan["schedule"])
            self.assertNotIn("checkpoint_eager", preview_schedule(cfg, plan, None))
            cfg["training"]["gradient_accumulation_steps"] = 8
            self.assertEqual(estimate(cfg), plan)
            need = snap["planned_bytes"]
            edge = need + snap["eager_bytes"] + snap["eager_headroom_bytes"]
            self.assertEqual(checkpointing.resolve(plan, runtime, edge, need, 1), 0)
            self.assertEqual(checkpointing.resolve(plan, runtime, edge, need, 0), snap["eager_bytes"])
            self.assertEqual(checkpointing.resolve(plan, runtime, edge - 1, need, 0), 0)
            self.assertFalse(plan["schedule"].get("checkpoint_eager"))
        cfg = self.config(vram_budget_gib=4.)
        self.assertFalse(preview_schedule(cfg, estimate(cfg), dict(name="Large", free_mib=48000)).get("checkpoint_eager"))
        cfg["lora"]["mod_rank"] = 4
        self.assertEqual(estimate(cfg)["schedule"]["checkpoint_span"], 12)

    def test_constraints_cannot_be_bypassed_by_free_memory(self):
        for runtime in (dict(device="cpu"), dict(low_vram=True), dict(activation_offload=True),
                        dict(activation_cache_mib=0), dict(activation_cache_mib=64),
                        dict(ffn_chunk_rows=4096), dict(adaptive_cache_policy="memory"),
                        dict(compute_mode="deterministic")):
            cfg = self.config(**runtime)
            snap = preview_schedule(cfg, estimate(cfg), dict(name="Large", free_mib=48000))
            self.assertFalse(snap.get("checkpoint_eager"), runtime)
            self.assertTrue(snap["checkpoint_reason"], runtime)
        for extra in (dict(dropout=0.1), dict(dora=True), dict(rank=128), dict(block_ranks=[0, 0, 0, 256])):
            cfg = self.config()
            cfg["lora"].update(extra)
            self.assertNotIn("eager_bytes", estimate(cfg)["schedule"])
        cfg = self.config()
        cfg["lora"]["block_ranks"] = [256]  # Outside the active suffix.
        self.assertIn("eager_bytes", estimate(cfg)["schedule"])
        cfg["components"]["adapter"] = "lokr"
        self.assertNotIn("eager_bytes", estimate(cfg)["schedule"])

    def test_moss_int8_measured_suffix_needs_fusion_and_space_for_largest_bucket(self):
        cfg = self.config(compute_mode="fast_int8", base_storage="int8", adaptive_cache_policy="speed",
                          activation_cache_mib=7850, offload_blocks=36, train_reserve_gib=4.5)
        cfg["lora"] = dict(rank=32, blocks=list(range(10, 42)))
        cfg["training"].update(ema_window=0.1, ema_device="device", gradient_accumulation_steps=2)
        part = dict(config=dict(dim=3072, ffn_dim=8192, num_layers=42, num_heads=24, latent_channels=128,
                                freq_dim=256, text_dim=4096))
        for edge in (512, 1024):
            batches = [dict(bucket=(512, 512), repeats=4), dict(bucket=(edge, edge), repeats=4)]
            plan = moss_estimate(cfg, part, batches, 56_623_104, 161, 16)
            snap = preview_schedule(cfg, plan, dict(name="Fixture", free_mib=14100))
            self.assertEqual(bool(snap.get("checkpoint_eager")), edge == 512)
            self.assertEqual(snap["checkpoint_span"], 32)
            args = plan, cfg["runtime"], 14913 * MIB, plan["estimated_device_bytes"], 221 * MIB
            self.assertEqual(checkpointing.resolve(*args, fused=True), snap["eager_bytes"] if edge == 512 else 0)
            self.assertEqual(checkpointing.resolve(*args, fused=False), 0)
            self.assertNotIn("checkpoint_eager", plan["schedule"])
            self.assertNotIn("eager_planned_bytes", plan["schedule"])

    def test_speed_does_not_introduce_recomputation_for_a_trial_but_reacts_to_pressure(self):
        for policy in ("speed", "balanced"):
            cfg = self.config(auto_offload=False, adaptive_cache_policy=policy)
            plan = estimate(cfg)
            self.assertEqual(plan["microbatch_items"], 2)
            self.assertGreater(checkpointing.resolve(plan, cfg["runtime"], 48000 * MIB, 5000 * MIB, 0), 0)
            model = NS(gradient_checkpointing=False, uncheckpointed_prefix=3)
            run = NS(resources=plan, cfg=cfg, inputs=dict(samples=[]), emit=Mock())
            control = controller(run, NS(model=model), NS(type="cuda"))
            self.assertEqual(control.trial is None, policy == "speed")
            self.assertEqual(control.decide(Reading(256 * MIB, 1024 * MIB)), 1)
            control.retention.apply(1)
            self.assertEqual(control.checkpoint_stats()["checkpoint_blocks"], 5)

    def test_pressure_restores_only_live_checkpoint_span(self):
        for attr in ("uncheckpointed_prefix", "first_adapted"):
            cfg = self.config(auto_offload=False)
            plan = estimate(cfg)
            self.assertGreater(checkpointing.resolve(plan, cfg["runtime"], 48000 * MIB, 5000 * MIB, 0), 0)
            model = NS(gradient_checkpointing=False, **{attr: 3})
            run = NS(resources=plan, cfg=cfg, inputs=dict(samples=[]), emit=Mock())
            policy = controller(run, NS(model=model), NS(type="cuda"))
            self.assertEqual(policy.levels, (0, 1, 2))
            self.assertEqual(policy.checkpoint_stats()["checkpoint_blocks"], 0)
            for level, count in ((1, 5), (0, 9), (2, 0)):
                policy.retention.apply(level)
                self.assertEqual(policy.checkpoint_stats()["checkpoint_blocks"], count)
            self.assertTrue(cfg["training"]["gradient_checkpointing"])
            self.assertFalse(model.gradient_checkpointing)


class PressureTests(unittest.TestCase):
    def test_group_scales_are_copied_before_committing_a_four_bit_move(self):
        for name in ("block", "relative"):
            weight, side, small = Mock(), Mock(), Mock()
            side.to.side_effect = RuntimeError("insufficient memory")
            projection = NS(weight=weight, **{name: side}, factor=small)
            residency = Residency([(3, (projection,), 2304)])
            host = NS(available_host_bytes=lambda: 5 * 2**30)
            with patch.dict("sys.modules", {"lp_trainer.models.paging": host}):
                self.assertIsNone(residency.adjust(Reading(0, 0), 0, None))
                self.assertIs(projection.weight, weight)
                self.assertIs(getattr(projection, name), side)
                self.assertEqual((residency.count, residency.moves), (0, 0))
                side.to.side_effect = None
                self.assertEqual(residency.adjust(Reading(0, 0), 0, None), (3, 2304, True))
                self.assertIs(projection.weight, weight.to.return_value)
                self.assertIs(getattr(projection, name), side.to.return_value)
                self.assertEqual((residency.count, residency.moves), (1, 1))
                small.to.assert_not_called()

    def test_first_large_bucket_capacity_selects_only_the_required_recomputation(self):
        resources = dict(microbatch_token_rows=1024, activation_device_bytes=512*MIB)
        demand = BatchDemand([dict(bucket=(512, 512))], resources, 16)
        self.assertTrue(demand.upcoming([[0]]))
        for free, result in ((1260, 1), (1100, 0)):
            cache = Retention(1024*MIB, reduced_bytes=256*MIB)
            cache.track(NS(blocks=4), "blocks", 0, 1)
            controller = AdaptiveCache(cache, 0)
            now = Reading(free*MIB, 2048*MIB)
            full = now.project(now.reserved, demand.required(cache, 2))
            reduced = now.project(now.reserved, demand.required(cache, 1))
            self.assertEqual(controller.decide(full, reduced), result)
        # Paid-for allocator space isn't charged twice.
        self.assertEqual(now.project(256*MIB, demand.required(cache, 2)), now)

    def test_projected_vs_live_deficit_and_slow_recovery(self):
        for forecast, count in ((False, 1), (True, 3)):
            residence = Residency([(idx, (), 128*MIB) for idx in range(4)])
            # No torch import. Replace just the host-memory query used by adjust.
            host = NS(available_host_bytes=lambda: 12*2**30)
            with patch.dict("sys.modules", {"lp_trainer.models.paging": host}):
                changes = residence.rebalance(Reading(100*MIB, 0), 0, None, forecast=forecast)
                self.assertEqual(len(changes), count)
                self.assertEqual(residence.count, count)
                for i in range(3):
                    changes = residence.rebalance(Reading(4096*MIB, 0), 0, None, forecast=False)
                    self.assertEqual(len(changes), int(i == 2))
                self.assertEqual(residence.count, count - 1)
                host.available_host_bytes = lambda: 128*MIB
                self.assertFalse(residence.rebalance(Reading(0, 0), 0, None, forecast=True))

    def test_failed_block_copy_preserves_prior_state(self):
        weights = [Mock(), Mock()]
        weights[-1].to.side_effect = MemoryError
        modules = tuple(NS(weight=w) for w in weights)
        residence = Residency([(2, modules, 1024)])
        host = NS(available_host_bytes=lambda: 12*2**30)
        with patch.dict("sys.modules", {"lp_trainer.models.paging": host}):
            self.assertFalse(residence.rebalance(Reading(0, 0), 0, None, forecast=True))
        self.assertEqual([m.weight for m in modules], weights)
        self.assertEqual(residence.count, 0)
