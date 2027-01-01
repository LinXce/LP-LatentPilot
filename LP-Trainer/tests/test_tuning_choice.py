"""Short, synthetic evidence. These tests never construct a worker or a model."""
import copy
from unittest import TestCase

from lp_service.acceleration_history import rate_probe
from lp_trainer.tuning import recommend
from lp_trainer.tuning_choice import best


def choice(speed=1., peak=8000, typical=None, key="current", **changes):
    return {"id": key, "it_per_sec": speed, "median_it_per_sec": speed if typical is None else typical,
            "peak_reserved_mib": peak, "changes": changes}


def lighter(speed=.98, peak=7520, typical=None, cap=128):
    return choice(speed, peak, typical, "midpoint", activation_cache_mib=cap)


class TuningChoice(TestCase):
    def test_auto_needs_both_rates_and_material_savings(self):
        base = choice()
        for alternative, wins in (
            (lighter(.98, 7872), True), (lighter(.9799), False), (lighter(1.06, 7900, .99), False),
            (lighter(1.01, 7873), False), (lighter(1.01, typical=.979), False),
            (lighter(.98, 7872, .98001), True), (dict(lighter(), error="oom"), False),
            (dict(lighter(), inactive="fallback"), False), (lighter(float("inf")), False),
            (lighter(True), False), (lighter(peak=float("nan")), False),
            (choice(.995, 7340, key="fp4", nvfp4_backward=True), False),
        ):
            with self.subTest(row=alternative):
                result = best([[base, alternative]], 8192, "auto")
                self.assertEqual(result["id"] == alternative["id"], wins)
                self.assertEqual("saving" in result, wins)

    def test_reference_is_the_proven_faster_candidate_not_a_slow_baseline(self):
        base = choice()
        fast = choice(1.2, 7500, key="flash", attention_backend="flash")
        slow = lighter(1.13, 4300)
        close = lighter(1.18, 7200, cap=256)
        rows = [base, fast, slow, close]
        result = best([rows], 8192, "auto")
        self.assertEqual(result["changes"], {"activation_cache_mib": 256})
        self.assertEqual(result["saving"]["reference"], "flash")
        self.assertEqual(result["saving"]["saved_mib"], 300)
        self.assertAlmostEqual(result["saving"]["rate_ratio"], 1.18 / 1.2)
        self.assertEqual(best([rows], 8192, "memory")["changes"], slow["changes"])
        self.assertEqual(best([rows], 8192, "speed")["changes"], fast["changes"])

    def test_lighter_than_speed_candidate_still_needs_an_advantage_over_current(self):
        base = choice(1., 6500)
        fast = choice(1.04, 8080, key="flash", attention_backend="flash")
        # This change is barely faster than current and uses more memory.
        rows = [base, fast, lighter(1.025, 6900)]
        self.assertEqual(best([rows], 8192, "auto")["id"], "flash")
        rows[2] = lighter(1.025, 5900)
        self.assertEqual(best([rows], 8192, "auto")["id"], "midpoint")

    def test_cannot_compare_unrelated_patches_across_repetitions(self):
        good = [choice(), lighter(.989)]
        bad = [choice(), lighter(.97)]
        other = [choice(), lighter(.84, cap=64)]
        self.assertEqual(best([good, bad], 8192, "auto")["id"], "current")
        self.assertEqual(best([bad, good, good], 8192, "auto")["id"], "current")
        self.assertEqual(best([good, bad, good], 8192, "auto")["repeats"], 3)
        self.assertEqual(best([good, other], 8192, "auto")["repeats"], 1)
        self.assertEqual(best([[choice()], good, good], 8192, "auto")["id"], "current")
        self.assertEqual(best([good, [choice(), lighter(peak=8200)]], 8192, "auto")["id"], "current")

    def test_old_overrun_keeps_a_slower_option_instead_of_discarding_everything(self):
        sweeps = [[choice(), lighter(.75)], [choice(peak=8480), lighter(.8)]]
        self.assertEqual(best(sweeps, 8192, "speed")["id"], "midpoint")
        self.assertEqual(best(sweeps, 8192, "auto")["peak_reserved_mib"], 7520)
        self.assertIsNone(best(sweeps, 7420, "auto"))
        self.assertEqual(recommend([dict(choice(), error="oom"), lighter(.75)], 8, "auto"), "midpoint")

    def test_no_peak_no_memory_decision(self):
        cpu = {"id": "current", "it_per_sec": 1}
        self.assertEqual(recommend([cpu], 0, "auto"), "current")
        self.assertIsNone(recommend([cpu], 8, "auto"))
        self.assertEqual(recommend([choice(), lighter(.95)], 8, "auto"), "current")
        self.assertEqual(recommend([choice(), lighter(.95)], 8, "memory"), "midpoint")
        self.assertEqual(recommend([choice(), lighter(.9)], 8, "memory"), "midpoint")
        self.assertEqual(recommend([choice(), lighter(.8999)], 8, "memory"), "current")

    def test_policy_recomputed_without_changing_cached_results_or_batch_search(self):
        report = {"results": [choice(), lighter()], "budget_gib": 8, "recommended": "current"}
        original = copy.deepcopy(report)
        auto = {"strategy": "auto", "budget_mib": 8800}
        selected = rate_probe(report, auto)
        self.assertEqual(selected["recommended"], "midpoint")
        self.assertEqual(selected["selection_budget_mib"], 8192)
        self.assertEqual(selected["saving"]["threshold"], .98)
        self.assertEqual(rate_probe(report, dict(auto, strategy="speed"))["recommended"], "current")
        self.assertIsNone(rate_probe(report, dict(auto, budget_mib=6000))["recommended"])
        self.assertEqual(report, original)
        for policy in ("precision", "compatible", "custom"):
            self.assertIs(rate_probe(report, dict(auto, strategy=policy)), report)
        batch = dict(report, work={"effective_batch": 2})
        self.assertIs(rate_probe(batch, auto), batch)

    def test_memory_policy_keeps_disallowed_caches_and_larger_plans_out(self):
        report = {"results": [
            choice(), lighter(1.2), choice(1.12, 8050, key="flash", attention_backend="flash"),
            choice(1.15, 7540, key="overlap", weight_prefetch="overlap"),
            choice(1.1, 7410, key="gates", ffn_gate_cache=True),
        ]}
        decision = {"strategy": "memory", "budget_mib": 8192}
        self.assertEqual(rate_probe(report, decision)["recommended"], "current")
        report["results"].append(choice(.92, 6780, key="native", lora_backward="legacy"))
        self.assertEqual(rate_probe(report, decision)["recommended"], "native")
