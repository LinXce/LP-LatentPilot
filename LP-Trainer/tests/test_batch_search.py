import unittest
from types import SimpleNamespace

from lp_trainer import batch_search as search
from lp_trainer.files import UserError
from lp_trainer.plan import training_plan
from lp_trainer.tuning import probe_batches


def setup(**settings):
    args = {"batch_size": 1, "gradient_accumulation_steps": 4, "warmup_steps": 0,
            "max_epochs": 1, "max_steps": 0, **settings}
    cfg = dict(training=args, runtime=dict(device="cuda"), data={})
    rows = [dict(prompt=str(i), repeats=1, bucket=[96, 64], image_tokens=48, budget_text=20) for i in range(4)]
    rows.extend([dict(prompt="x", repeats=5, bucket=[64, 64], image_tokens=32, budget_text=17),
                 dict(prompt="holdout", repeats=9, bucket=[96, 64], validation=True, image_hash="test",
                      image_tokens=48, budget_text=17)])
    return SimpleNamespace(samples=rows, plan=training_plan(args, rows)), cfg


class BatchSearch(unittest.TestCase):
    def test_short_preservation_captions_still_time_the_teacher(self):
        from lp_trainer.tuning import workload

        checked, cfg = setup()
        checked.samples[0].update(prompt="long" * 100, repeats=6)
        checked.samples[1].update(regularization="preserve", repeats=3)
        samples, work, _ = search.search(checked, cfg, 4, "balanced", False)
        self.assertEqual(sum(s.get("regularization") == "preserve" for s in samples), 1)
        self.assertTrue(work["segments"][0]["preservation"])
        samples, work = workload(checked, cfg)
        self.assertEqual(samples[0]["regularization"], "preserve")
        self.assertTrue(work["segments"][0]["preservation"])

    def test_divisors_cover_the_same_four_inputs_and_repeats(self):
        check, cfg = setup()
        samples, work, choices = search.search(check, cfg, 4, "balanced", True)
        self.assertEqual([s["prompt"] for s in samples], list("0123xxxx"))
        self.assertEqual(work["covered_batches"], 9)
        self.assertEqual(work["source_plan"], dict(batch=1, accumulation=4, examples=9, dropped=0,
                                                   steps_per_epoch=3, total_steps=3, partial=True))
        self.assertEqual([c["id"] for c in choices], ["current", "batch_2", "batch_4"])
        self.assertEqual([c["partial"] for c in choices], [True] * 3)
        for opt in choices:
            case = search.workload(work, opt)
            batches = list(probe_batches(case))
            n = opt["accumulation"]
            self.assertEqual(len(batches), 14 * n)
            self.assertEqual([i for row in batches[:n] for i in row], [0, 1, 2, 3])
            self.assertEqual([i for row in batches[-n:] for i in row], [4, 5, 6, 7])
        self.assertEqual(work["segments"][0]["batch"], 4)
        self.assertEqual(cfg["training"]["batch_size"], 1)

    def test_dataset_schedule_preserves_partial_groups_per_stage(self):
        checked, cfg = setup(max_epochs=0, max_steps=6, gradient_accumulation_steps=2)
        rows = checked.samples[:4]
        checked.samples = [dict(rows[0], data_end=1)] + [dict(row, data_end=6) for row in rows[1:]]
        checked.plan = training_plan(cfg["training"], checked.samples)
        details = search.summary(checked.plan, 1, 2)
        self.assertEqual(details["dataset_stage_count"], 2)
        self.assertEqual(details["total_epochs"], 4)
        # 1+3 microbatches can only form two *partial* tails, never a joined group.
        self.assertTrue(details["partial"])
        samples, _, options = search.search(checked, cfg, 2, "balanced", False)
        self.assertEqual([row["batch"] for row in options], [2])
        self.assertTrue(all("data_end" not in row for row in samples))
        self.assertTrue(all("data_end" in row for row in checked.samples))

    def test_dynamic_limits_tail_and_empty_input(self):
        for dynamic in [True, False]:
            checked, cfg = setup(dynamic_batch_size=dynamic, max_batch_tokens=145)
            _, work, choices = search.search(checked, cfg, 4, "memory", False)
            self.assertEqual([c["batch"] for c in choices], [1, 2])
            self.assertIn("Token", work["skipped"][0]["reason"])
        checked, cfg = setup(drop_last=True)
        self.assertEqual(len(search.search(checked, cfg, 4, "memory", False)[2]), 1)
        with self.assertRaises(UserError):
            search.search(checked, cfg, 12, "memory", False)
        with self.assertRaises(UserError):
            search.search(checked, cfg, 8, "balanced", True)

    def test_memory_guard_and_noisy_rate(self):
        rows = [dict(id=str(n), batch=2, accumulation=2, it_per_sec=s, median_it_per_sec=m,
                     peak_reserved_mib=v) for n, (s, m, v) in enumerate(
                     ((12, 9, 500), (10, 10, 960), (9.7, 10, 680), (15, 15, 1025)))]
        rows.append(dict(rows[0], id="invalid", it_per_sec=100, inactive="fallback", peak_reserved_mib=1))
        self.assertEqual(search.recommend(rows, 1, "throughput"), "1")
        self.assertEqual(search.recommend(rows, 1, "memory"), "0")
        self.assertEqual(search.recommend(rows, 1, "balanced"), "1")
        rows[2]["it_per_sec"] = 9.8
        self.assertEqual(search.recommend(rows, 1, "balanced"), "2")
        self.assertEqual(search.recommend(rows, 0, "balanced"), "3")
        self.assertIsNone(search.recommend(rows, .25, "throughput"))
        self.assertEqual(search.request(64, "throughput", "cpu"), [(8, 8), (16, 4), (32, 2), (64, 1)])

    def test_same_windows_rerank_on_free_memory_without_mutating_measured_report(self):
        rows = [dict(id="current" if b == 1 else f"batch_{b}", batch=b, accumulation=4 // b, it_per_sec=s,
                     median_it_per_sec=m, peak_reserved_mib=p, images_per_sec=4*s)
                for b, s, m, p in [(1, 10, 10, 960), (2, 9.8, 10.2, 832), (4, 10, 9.79, 400)]]
        raw = dict(results=rows, work={"effective_batch": 4, "goal": "memory"}, budget_gib=1,
                   machine={"device": "cuda", "total_mib": 4096})
        rated = search.rate_report(raw, "balanced", 3000)
        self.assertEqual(rated["selection_budget_mib"], 1024)
        self.assertEqual(rated["recommended"], "batch_2")
        self.assertEqual(rated["saving"]["saved_mib"], 128)
        self.assertEqual(rated["batch_choices"]["memory"], {"id": "batch_4"})
        self.assertEqual(rated["batch_choices"]["throughput"], {"id": "current"})
        self.assertEqual(search.rate_report(raw, "throughput", 900)["recommended"], "batch_2")
        self.assertEqual(search.rate_report(raw, "balanced", 690)["recommended"], "batch_4")
        self.assertIsNone(search.rate_report(raw, "balanced", 200)["recommended"])
        self.assertNotIn("recommended", raw)
        self.assertEqual(raw["work"]["goal"], "memory")
        rows[1]["peak_reserved_mib"] += 1
        self.assertEqual(search.rate_report(raw, "balanced")["recommended"], "current")

    def test_incomplete_or_invalid_samples_cannot_win(self):
        valid = dict(id="current", batch=2, accumulation=2, it_per_sec=1, median_it_per_sec=1,
                     peak_reserved_mib=900)
        faster = dict(valid, id="batch_4", batch=4, accumulation=1, it_per_sec=5, median_it_per_sec=5)
        report = dict(machine=dict(device="cuda"), work={"effective_batch": 4})
        for field, value in (
            ("batch", False), ("accumulation", 2), ("it_per_sec", float("nan")),
            ("median_it_per_sec", float("inf")), ("median_it_per_sec", -1), ("peak_reserved_mib", 0),
            ("peak_allocated_mib", 920), ("images_per_sec", 21), ("execution", {"op_mismatch": 2}),
            ("error", "OOM"), ("inactive", "fallback"), ("peak_reserved_mib", True),
        ):
            row = {**faster, field: value}
            result = search.rate_report(dict(report, results=[valid, row]), "balanced")
            self.assertEqual(result["recommended"], "current", field)
        self.assertIsNone(search.rate_report(dict(report, results=[valid, valid]), "balanced")["recommended"])
        cpu = dict(faster)
        del cpu["peak_reserved_mib"]
        self.assertIsNone(search.rate_report(dict(report, results=[cpu]), "balanced")["recommended"])
        result = search.rate_report(dict(report, results=[cpu], machine=dict(device="cpu")), "balanced")
        self.assertEqual(result["recommended"], "batch_4")
        self.assertNotIn("memory", result["batch_choices"])
