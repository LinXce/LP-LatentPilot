import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from lp_trainer.components.adaptive import AdaptiveCache, BatchDemand, Reading, Retention, controller

MIB = 2**20


class TestAdaptive(unittest.TestCase):
    def setUp(self):
        self.model = NS(retain=10)
        self.plan = Retention(256 * MIB)
        self.plan.track(self.model, "retain", 0, 4)
        self.policy = AdaptiveCache(self.plan, 4096 * MIB)
        self.run = NS(cfg={"runtime": {"adaptive_cache": True, "compute_mode": "fast_int8",
                                      "device": "cuda", "vram_budget_gib": 4},
                           "training": {"gradient_checkpointing": True}}, emit=Mock())
        self.session = NS(activation_controls=Mock(return_value=self.plan))

    def test_hysteresis_budget_and_pressure(self):
        roomy = Reading(2**31, 2**31)
        pressure = Reading(280 * MIB, 2**31)
        self.assertIsNone(self.policy.decide(roomy))
        self.assertEqual(self.policy.decide(pressure), 1)
        self.assertIsNone(self.policy.decide(roomy))
        self.assertEqual(self.policy.decide(Reading(2**31, 4200 * MIB)), 0)
        self.assertIsNone(self.policy.decide(pressure))
        for restricted in (Reading(1200 * MIB, 2**31), Reading(2**31, 3730 * MIB)):
            for reading in (roomy, roomy, restricted):
                self.assertIsNone(self.policy.decide(reading))
        self.assertEqual([self.policy.decide(roomy) for _ in range(8)], [None, None, 1, None, None, 2, None, None])
        self.assertEqual(self.policy.decide(Reading(125 * MIB, 2**31)), 0)
        self.assertEqual(self.policy.stats(), {"activation_reductions": 3, "activation_restores": 2,
                                                "activation_final_level": 0})

    def test_backoff_is_per_tier_bounded_and_only_after_a_failed_restore(self):
        plenty = Reading(4 * 2**30, 1024 * MIB)
        critical = Reading(0, 5000 * MIB)
        decide = self.policy.decide
        self.assertEqual(decide(critical, updated=1), 0)
        at = 2
        for delay in (32, 64, 128, 256, 256):
            self.assertEqual([decide(plenty, updated=at+i) for i in range(3)], [None, None, 1])
            at += 3
            self.assertEqual(decide(critical, updated=at), 0)
            for step in range(at + 1, at + delay):
                self.assertIsNone(decide(plenty, updated=step))
            at += delay
        self.assertEqual([decide(plenty, updated=at+i) for i in range(3)], [None, None, 1])
        # Pressure on a higher tier cannot prevent a safe return to the middle one.
        self.assertEqual([decide(plenty, updated=at+i) for i in range(3, 6)], [None, None, 2])
        self.assertEqual(decide(critical, updated=at+6), 0)
        self.assertEqual([decide(plenty, updated=at+i) for i in range(7, 10)], [None, None, 1])
        self.assertEqual(decide(critical, updated=at+100), 0)
        self.assertEqual([decide(plenty, updated=at+i) for i in range(101, 104)], [None, None, 1])

    def test_first_post_restore_update_is_checked_and_retry_is_reported(self):
        with (patch("torch.cuda.mem_get_info", side_effect=[(0, 0)] + [(2**31, 0)] * 3 + [(0, 0)]),
              patch("torch.cuda.memory_reserved", return_value=2**31),
              patch("torch.cuda.device"), patch("torch.cuda.empty_cache") as trim):
            for updated in range(27):
                self.policy.poll(self.run, "cuda", updated, updated + 1000)
        rows = [c.kwargs for c in self.run.emit.call_args_list]
        self.assertEqual([(r["step"], r["level"]) for r in rows], [(1001, 0), (1025, 1), (1026, 0)])
        self.assertNotIn("retry_after_steps", rows[0])
        self.assertEqual(rows[-1]["retry_after_steps"], 32)
        self.assertEqual(trim.call_count, 2)

    def test_skip_when_inactive(self):
        cuda = NS(type="cuda")
        self.assertIsNone(controller(self.run, self.session, NS(type="cpu")))
        for override in (dict(adaptive_cache=False), dict(low_vram=True), dict(compute_mode="deterministic"),
                      dict(activation_offload=True), dict(activation_cache_mib=0)):
            cfg = self.run.cfg
            run = NS(emit=Mock(), cfg={**cfg, "runtime": {**cfg["runtime"], **override}})
            self.assertIsNone(controller(run, self.session, cuda))
        self.session.activation_controls.assert_not_called()
        self.plan.ceiling = 0
        self.assertIsNone(controller(self.run, self.session, cuda))
        self.plan.ceiling = 256 * MIB
        self.assertEqual(controller(self.run, self.session, cuda).budget, 4 * 2**30)

    def test_restore_uses_incremental_cost_with_physical_and_preset_limits(self):
        # Full plan would require 8848 MiB. A smaller plan fits after the
        # emergency release even when the device has only 7991 MiB free.
        plan = Retention(7824 * MIB, reduced_bytes=4600 * MIB)
        plan.track(self.model, "retain", 0, 4)
        cache = AdaptiveCache(plan, 14000 * MIB)
        self.assertEqual(cache.decide(Reading(0, 14894 * MIB)), 0)
        physical = Reading(5300 * MIB, 6600 * MIB)
        limited = Reading(7991 * MIB, 9250 * MIB)
        enough = Reading(7991 * MIB, 6600 * MIB)
        for r in (enough, enough, physical, enough, enough, limited):
            self.assertIsNone(cache.decide(r))
        self.assertEqual([cache.decide(enough) for _ in range(3)], [None, None, 1])
        for _ in range(4):
            self.assertIsNone(cache.decide(Reading(3500 * MIB, 11000 * MIB)))
        # Restoring the rest costs 3224 MiB, not a second copy of 7824 MiB.
        last = Reading(4250 * MIB, 10000 * MIB)
        self.assertEqual([cache.decide(last) for _ in range(3)], [None, None, 2])

    def test_first_larger_microbatch_triggers_early_read(self):
        self.policy.observe(1, [[0]])
        self.policy.next_check = 9
        self.policy.observe(2, [[1], [2]])
        self.assertEqual(self.policy.next_check, 9)
        self.policy.observe(3, [[3, 4], [5]])
        self.assertEqual(self.policy.next_check, 3)

    def test_upcoming_token_peak_and_return_to_large_bucket(self):
        samples = [dict(image_tokens=100, budget_text=n) for n in (12, 28, 60)]
        demand = BatchDemand(samples, dict(microbatch_token_rows=320, activation_device_bytes=640), 16)
        self.assertTrue(demand.upcoming([[0, 1], [2]]))
        self.assertEqual(demand.required(self.plan, 0), 512)
        self.assertFalse(demand.upcoming([[0]]))
        self.assertEqual(demand.required(self.plan, 0), 224)
        self.assertTrue(demand.upcoming([[2]]))
        self.assertEqual(demand.required(self.plan, 0), 320)
        self.assertTrue(demand.upcoming([[2, 0]]))
        self.assertEqual(demand.required(self.plan, 2), 640 + self.plan.ceiling)

    def test_forecast_before_first_step_uses_reusable_memory(self):
        policy = AdaptiveCache(self.plan, 4096 * MIB, samples=[{"bucket": (256, 256)}], stride=16,
                               resources=dict(microbatch_token_rows=256, activation_device_bytes=512 * MIB))
        with (patch("torch.cuda.mem_get_info", return_value=(4096 * MIB, 0)),
              patch("torch.cuda.memory_reserved", return_value=3800 * MIB),
              patch("torch.cuda.memory_allocated", side_effect=[2800 * MIB, 3700 * MIB]),
              patch("torch.cuda.device"), patch("torch.cuda.empty_cache") as trim):
            policy.upcoming(0, [[0]])
            policy.poll(self.run, "cuda", 0, 40)
            trim.assert_not_called()
            self.run.emit.assert_not_called()
            policy.poll(self.run, "cuda", 8, 48)
            trim.assert_called_once()
            details = self.run.emit.call_args.kwargs
            self.assertEqual(details["trigger"], "forecast")
            self.assertEqual(details["projected_growth_bytes"], 668 * MIB)
            self.assertEqual(details["free_bytes"], 4096 * MIB)
            self.assertEqual(policy.stats()["adaptive_predicted_checks"], 1)
            self.assertEqual(policy.stats()["adaptive_checks"], 2)
            self.assertEqual(policy.next_check, 9)

    def test_residency_runs_without_optional_cache_but_honors_offload_switch(self):
        self.run.cfg["runtime"].update(activation_cache_mib=0, auto_offload=True)
        self.session.model = NS()
        with patch("lp_trainer.components.residency.groups", return_value=[(1, (), 1024)]):
            policy = controller(self.run, self.session, NS(type="cuda"))
            self.assertTrue(policy.residency)
            self.assertEqual(policy.levels, (0,))
            self.session.activation_controls.assert_not_called()
            self.run.cfg["runtime"]["auto_offload"] = False
            self.assertIsNone(controller(self.run, self.session, NS(type="cuda")))

    def test_moss_partial_cache_excludes_projections_and_half_the_gates(self):
        from lp_trainer.components.moss_image.training import MossSession

        layers = [NS(proj={"ffn_up_gate": NS(cache_rows=8514)}, retain_projections=i == 0)
                  for i in range(5)]
        model = NS(uncheckpointed_prefix=0, cached_gates=5, retain_attention=True, layers=layers)
        plan = MossSession.activation_controls(NS(_acceleration={"retention_bytes": 2400 * MIB},
                                                  model=model, reduced_bytes=1350 * MIB))
        self.assertEqual(plan.increment(0, 1), 1350 * MIB)
        self.assertEqual(plan.increment(1, 2), 1050 * MIB)
        plan.apply(1)
        self.assertEqual([layer.proj["ffn_up_gate"].cache_rows for layer in layers], [8514, 8514, 0, 0, 0])
        self.assertFalse(any(layer.retain_projections for layer in layers))
        plan.apply(2)
        self.assertTrue(layers[0].retain_projections)

    def test_poll_uses_update_boundaries_and_releases_only_when_reduced(self):
        with (patch("torch.cuda.mem_get_info", side_effect=[(90 * MIB, 0)] + [(2**31, 0)] * 3) as read,
              patch("torch.cuda.memory_reserved", return_value=2**31),
              patch("torch.cuda.device"), patch("torch.cuda.empty_cache") as trim):
            for updated in range(25):
                self.policy.poll(self.run, "cuda", updated, updated + 40)
            self.assertEqual(self.model.retain, 0)
            self.policy.poll(self.run, "cuda", 25, 65)
            self.assertEqual(self.model.retain, 4)
            self.assertEqual(read.call_count, 4)
            trim.assert_called_once()
            self.assertEqual([call.kwargs["step"] for call in self.run.emit.call_args_list], [41, 65])

    def test_model_controls_respect_original_plan(self):
        from lp_trainer.components.anima.training import AnimaSession
        from lp_trainer.components.krea2.training import KreaSession
        from lp_trainer.components.moss_image.training import MossSession

        model = NS(uncheckpointed_prefix=3, cached_gates=4, retain_attention=True,
                   layers=[NS(proj={"ffn_up_gate": NS(cache_rows=32)}, retain_projections=i in (3, 4))
                           for i in range(7)])
        plan = MossSession.activation_controls(NS(_acceleration={"retention_bytes": 1024}, model=model))

        def rows():
            return [x.proj["ffn_up_gate"].cache_rows for x in model.layers[3:]]

        plan.apply(1)
        self.assertEqual(rows(), [32, 32, 0, 0])
        self.assertFalse(any(x.retain_projections for x in model.layers))
        plan.apply(0)
        self.assertEqual((model.uncheckpointed_prefix, model.retain_attention, model.cached_gates), (3, False, 0))
        plan.apply(2)
        self.assertEqual((model.retain_attention, model.cached_gates), (True, 4))
        self.assertEqual(rows(), [32] * 4)
        self.assertEqual(sum(x.retain_projections for x in model.layers), 2)
        model = NS(uncheckpointed_prefix=10, retain_attention=True, precompute_modulation=True)
        plan = AnimaSession.activation_controls(NS(model=model, activation_bytes=256, reduced_bytes=144, first_adapted=4))
        self.assertEqual(plan.increment(1, 2), 112)
        for level, expected in ((1, 7), (0, 4), (2, 10)):
            plan.apply(level)
            self.assertEqual(model.uncheckpointed_prefix, expected)
            self.assertEqual(model.precompute_modulation, level == 2)
        model = NS(retained_attention_blocks=1)
        plan = KreaSession.activation_controls(NS(model=model, activation_bytes=512))
        self.assertEqual(plan.levels(), (0, 2))
        plan.apply(0)
        self.assertEqual(model.retained_attention_blocks, 0)
        plan.apply(2)
        self.assertEqual(model.retained_attention_blocks, 1)
        model.retained_attention_blocks = 5
        plan = KreaSession.activation_controls(NS(model=model, activation_bytes=5 * 512))
        self.assertEqual(plan.increment(0, 1), 2 * 512)
        self.assertEqual(plan.increment(1, 2), 3 * 512)
