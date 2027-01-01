import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from lp_trainer.components.adaptive import AdaptiveCache, Reading, Retention, controller
from lp_trainer.components.cache_speed import CacheTrial

MIB = 2**20


class CacheTrialTests(unittest.TestCase):
    def setUp(self):
        self.samples = [{"bucket": (1024, 1024)}, {"bucket": (512, 512)}]
        self.trial = CacheTrial(self.samples)
        self.plan = Retention(5500 * MIB, reduced_bytes=3200 * MIB)
        self.target = NS(gates=12)
        self.plan.track(self.target, "gates", 0, 6)
        self.run = NS(emit=Mock(), resources={"microbatch_items": 2}, inputs={"samples": self.samples},
                      cfg={"runtime": {"adaptive_cache": True, "compute_mode": "fast_int8", "device": "cuda"},
                           "training": {"gradient_checkpointing": True}})

    def test_opt_in_only_for_a_sized_partial_plan_and_multiple_images(self):
        session = NS(activation_controls=lambda: self.plan)
        cuda = NS(type="cuda")
        self.assertIsInstance(controller(self.run, session, cuda).trial, CacheTrial)
        self.run.resources["microbatch_items"] = 1
        self.assertIsNone(controller(self.run, session, cuda).trial)
        self.run.cfg["runtime"]["adaptive_cache_policy"] = "memory"
        trial = controller(self.run, session, cuda).trial
        self.assertTrue(trial.memory_first)
        for _ in range(24):
            trial.record([[0]], 1.)
        self.assertTrue(trial.ready(27))
        self.assertFalse(trial.ready(26))
        self.run.resources["microbatch_items"] = 2
        self.plan.reduced = self.plan.ceiling
        self.assertIsNone(controller(self.run, session, cuda).trial)
        self.plan.reduced = None
        self.assertIsNone(controller(self.run, session, cuda).trial)
        self.run.cfg["runtime"]["adaptive_cache"] = False
        self.assertIsNone(controller(self.run, session, cuda))

    def test_relative_throughput_mixed_buckets_short_tails_and_outlier(self):
        for _ in range(8):
            self.trial.record([[0, 0]], 20.)
        for i in range(16):
            self.trial.record([[0, 0], [1]], 2. if i < 12 else 20.)
        self.assertFalse(self.trial.ready(10))
        self.assertTrue(self.trial.ready(300))
        self.trial.start()
        for i in range(18):
            self.trial.record([[1], [0, 0]], 100. if i < 3 else 1.8)
        first, second = self.trial.compare()
        self.assertAlmostEqual(first, 1.5)
        self.assertAlmostEqual(second, 3 / 1.8)
        self.assertTrue(self.trial.prefer_reduced)
        self.assertFalse(self.trial.ready(300))

    def test_different_sizes_or_grouping_cannot_win_with_shorter_updates(self):
        for group in ([[1, 1]], [[0], [0]], [[0]]):
            trial = CacheTrial(self.samples)
            for _ in range(24):
                trial.record([[0, 0]], 1.)
            trial.start()
            for _ in range(18):
                trial.record(group, 0.1)
            self.assertEqual(trial.compare(), ())
            self.assertFalse(trial.prefer_reduced)

    def test_exact_images_per_second_boundaries_not_latency_or_rounded_rates(self):
        for mode, minimum in (("speed", 1.03), ("balanced", .98), ("memory", .90)):
            for rate, prefer in ((minimum - .00001, False), (minimum, True), (minimum + .00001, True)):
                with self.subTest(mode=mode, rate=rate):
                    trial = CacheTrial(self.samples, mode)
                    for _ in range(24):
                        trial.record([[0, 0]], 2.)
                    trial.start()
                    for _ in range(18):
                        trial.record([[0, 0]], 2. / rate)
                    trial.compare()
                    self.assertEqual(trial.prefer_reduced, prefer)
                    self.assertEqual(trial.metrics["adaptive_matched_pairs"], 16)
                    self.assertAlmostEqual(trial.metrics["adaptive_reduced_images_per_sec"], rate)
                    self.assertEqual(trial.metrics["adaptive_prefer_reduced"], int(prefer))

    def test_default_keeps_previous_moss_measurement_and_respects_pressure(self):
        session = NS(activation_controls=lambda: self.plan)
        cache = controller(self.run, session, NS(type="cuda"))
        self.assertEqual(cache.trial.policy.min_throughput, .98)
        with (patch("torch.cuda.mem_get_info", return_value=(5000 * MIB, 0)),
              patch("torch.cuda.memory_reserved", return_value=9000 * MIB),
              patch("torch.cuda.memory_allocated", return_value=4000 * MIB),
              patch("torch.cuda.device"), patch("torch.cuda.empty_cache") as trim):
            for step in range(75):
                cache.upcoming(step, [[0, 0]])
                cache.poll(self.run, "cuda", step, step)
                speed = 1.207 if self.target.gates == 12 else 1.200
                cache.observe(step + 1, [[0, 0]], 2. / speed, 74 - step)
            trim.assert_called_once()
        self.assertEqual(self.target.gates, 6)
        self.assertEqual(cache.stats()["activation_final_level"], 1)
        self.assertEqual(cache.stats()["adaptive_min_throughput_pct"], 98)
        self.assertEqual(cache.stats()["adaptive_prefer_reduced"], 1)
        self.assertEqual(cache.stats()["activation_restores"], 0)
        self.assertEqual(cache.decide(Reading(90 * MIB, 14000 * MIB)), 0)
        for _ in range(8):
            cache.decide(Reading(10000 * MIB, 2000 * MIB))
        self.assertEqual(cache.levels[cache.index], 1)

    def test_speed_policy_restores_without_three_percent_gain(self):
        for reduced_time, winner in ((2.2, 12), (1.98, 12), (1.8, 6)):
            cache = AdaptiveCache(self.plan, 0, CacheTrial(self.samples, "speed"))
            self.plan.apply(2)
            self.run.emit.reset_mock()
            with (patch("torch.cuda.mem_get_info", return_value=(5000 * MIB, 0)),
                  patch("torch.cuda.memory_reserved", return_value=9000 * MIB),
                  patch("torch.cuda.device"), patch("torch.cuda.empty_cache") as trim):
                for step in range(1, 130):
                    cache.observe(step, [[0, 0]], 2. if self.target.gates == 12 else reduced_time, 200 - step)
                    cache.poll(self.run, "cuda", step, step)
                trim.assert_called_once()
            self.assertEqual(self.target.gates, winner)
            self.assertEqual(cache.reductions, 1)
            self.assertEqual(cache.restores, int(winner == 12))
            self.assertTrue(cache.trial.finished)
            self.assertEqual(sum("同类批次" in call.kwargs["message"]
                                 for call in self.run.emit.call_args_list), 1)
            self.assertEqual(cache.decide(Reading(90 * MIB, 14000 * MIB)), 0)
            for _ in range(6):
                cache.decide(Reading(10000 * MIB, 2000 * MIB))
            self.assertEqual(cache.levels[cache.index], 1 if winner == 6 else 2)

    def test_memory_pressure_cancels_trial_and_blocks_early_restore(self):
        cache = AdaptiveCache(self.plan, 15000 * MIB, self.trial)
        for step in range(1, 26):
            cache.observe(step, [[0, 0]], 1., 500)
        self.assertIsNone(cache.decide(Reading(1000 * MIB, 12000 * MIB)))
        self.assertIsNone(cache.decide(Reading(1300 * MIB, 14900 * MIB)))
        self.assertEqual(cache.decide(Reading(1300 * MIB, 12000 * MIB)), 1)
        self.assertTrue(self.trial.active)
        self.assertEqual(cache.decide(Reading(100 * MIB, 14000 * MIB)), 0)
        self.assertTrue(self.trial.finished)
        for _ in range(4):
            self.assertIsNone(cache.decide(Reading(4000 * MIB, 6500 * MIB)))

    def test_invalid_timing_cannot_hold_a_partial_plan(self):
        cache = AdaptiveCache(self.plan, 0, self.trial)
        for step in range(1, 26):
            cache.observe(step, [[0, 0]], 2., 100)
        plenty = Reading(5000 * MIB, 9000 * MIB)
        self.assertEqual(cache.decide(plenty), 1)
        cache.observe(26, [[0, 0]], float("nan"), 100)
        self.assertTrue(self.trial.finished)
        self.assertFalse(self.trial.active)
        self.assertEqual([cache.decide(plenty) for _ in range(3)], [None, None, 2])

    def test_pressure_wins_even_on_last_measurement(self):
        cache = AdaptiveCache(self.plan, 0, self.trial)
        for step in range(1, 26):
            cache.observe(step, [[0, 0]], 2., 100)
        self.assertEqual(cache.decide(Reading(5000 * MIB, 9000 * MIB)), 1)
        for step in range(26, 50):
            cache.observe(step, [[0, 0]], 1., 100)
        with (patch("torch.cuda.mem_get_info", return_value=(70 * MIB, 0)),
              patch("torch.cuda.memory_reserved", return_value=14000 * MIB),
              patch("torch.cuda.device"), patch("torch.cuda.empty_cache")):
            cache.poll(self.run, "cuda", 50, 50)
        self.assertFalse(self.trial.prefer_reduced)
        self.assertTrue(self.trial.finished)
        self.assertEqual(self.target.gates, 0)
        self.run.emit.assert_called_once()

    def test_large_batches_recheck_pressure_without_waiting_for_the_interval(self):
        cache = AdaptiveCache(self.plan, 0)
        cache.observe(1, [[0, 0]])
        with (patch("torch.cuda.mem_get_info", side_effect=[(700 * MIB, 0), (250 * MIB, 0)]),
              patch("torch.cuda.memory_reserved", return_value=9000 * MIB),
              patch("torch.cuda.device"), patch("torch.cuda.empty_cache")):
            cache.poll(self.run, "cuda", 1, 1)
            self.assertEqual(cache.next_check, 2)
            cache.poll(self.run, "cuda", 2, 2)
        self.assertEqual(self.target.gates, 6)
