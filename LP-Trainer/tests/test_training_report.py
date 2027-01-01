"""Diagnostics must describe the exact training path, including resume and holdouts."""

import itertools
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lp_trainer.components.layer_report import describe_layers
from lp_trainer.components.registry import REGISTRY
from lp_trainer.config import parse
from lp_trainer.data.exposures import batch_detail
from lp_trainer.plan import epoch_batches, training_plan
from tests.fixtures import DIT


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.samples = []
        for root, length, repeats, flip in (("set-a", 4, 3, False), ("set-a", 4, 3, True),
                                           ("set-b", 6, 3, False), ("set-b", 29, 3, False),
                                           ("set-c", 50, 1, False)):
            self.samples.append(dict(directory=root, flip=flip, bucket=[64, 64], repeats=repeats,
                                     image_tokens=16, budget_text=length, image_hash=root))
        self.samples.append({**self.samples[0], "directory": "val", "validation": True})
        self.args = dict(batch_size=4, gradient_accumulation_steps=2, max_steps=9, max_epochs=0,
                         dynamic_batch_size=True, max_batch_tokens=90, warmup_steps=0, seed=34)

    def test_frozen_forward_counts_repeats_not_validation_or_class_images(self):
        for i in (0, 1, -1):
            self.samples[i]["regularization"] = "preserve"
        self.samples[3]["regularization"] = "class"
        self.samples[4]["bucket"] = [128, 64]
        plan = training_plan(self.args, self.samples)
        rows = batch_detail(self.args, self.samples, plan)["by_resolution"]
        self.assertEqual([(r["width"], r["raw"], r.get("preserve_raw")) for r in rows],
                         [(64, 12, 6), (128, 1, None)])

    def test_matches_training_order_and_resume(self):
        for drop, size, steps in itertools.product([False, True], (1, 2, 4), (1, 4, 9)):
            args = {**self.args, "drop_last": drop, "batch_size": size, "max_steps": steps}
            plan = training_plan(args, self.samples)
            all_updates = []
            for epoch in range(plan.total_epochs):
                rows = epoch_batches(self.samples, size, args["seed"], epoch, settings=args)
                for i in range(0, len(rows), 2):
                    all_updates.append([self.samples[j]["directory"] for group in rows[i:i+2] for j in group])
            for start in range(steps):
                detail = batch_detail(args, self.samples, plan, start)
                actual = Counter(itertools.chain.from_iterable(all_updates[start:steps]))
                remaining = {s["name"]: s["remaining"] for s in detail["by_source"] if s["remaining"]}
                self.assertEqual(actual, remaining)
                self.assertEqual(detail["exposure"], sum(map(len, all_updates[:steps])))
                self.assertEqual(detail["remaining_exposure"], sum(actual.values()))
                val = detail["by_source"][-1]
                self.assertEqual((val["files"], val["validation"], val["remaining"]), (0, 1, 0))
                first = detail["by_source"][0]
                self.assertEqual((first["files"], first["variants"], first["raw"]), (1, 2, 6))
                self.assertEqual(sum(b["kept"] for b in detail["by_resolution"]), plan.examples)
                self.assertEqual(sum(b["dropped"] for b in detail["by_resolution"]), plan.dropped)
                self.assertEqual(sum(b["batches"] for b in detail["by_resolution"]), plan.batches)
                self.assertFalse(detail["exposure_estimated"])

    def test_large_repeats_have_bounded_cost_and_an_explicit_label(self):
        samples = [{**s, "repeats": 1000000} for s in self.samples]
        args = {**self.args, "max_steps": 151}
        plan = training_plan(args, samples)
        with patch("lp_trainer.data.exposures.epoch_batches", side_effect=AssertionError("expanded")):
            detail = batch_detail(args, samples, plan, 2)
        self.assertTrue(detail["exposure_estimated"])
        self.assertEqual(detail["by_source"][0]["raw"], 2000000)
        self.assertTrue(detail["by_source"][0]["estimated"])
        self.assertFalse(detail["by_source"][-1]["estimated"])
        self.assertGreater(detail["exposure"], detail["remaining_exposure"])

    def test_long_schedule_and_mixed_drop_tail_estimate_only_per_source(self):
        args = {**self.args, "drop_last": True, "max_epochs": 1000000, "max_steps": 0}
        plan = training_plan(args, self.samples)
        with patch("lp_trainer.data.exposures.epoch_batches", side_effect=AssertionError("expanded")):
            detail = batch_detail(args, self.samples, plan)
        self.assertFalse(detail["exposure_estimated"])
        self.assertTrue(detail["by_source"][0]["estimated"])
        self.assertEqual(detail["exposure"], plan.examples * 1000000)


class LayerTests(unittest.TestCase):
    def details(self, base, method, **options):
        with tempfile.TemporaryDirectory() as d:
            # Keep the default runs/ outside the inputs, also for long TEMP paths.
            data = Path(d) / "images"
            data.mkdir()
            cfg = parse({"schema_version": 1, "components": {"base_model": base, "adapter": method},
                         "training": {"warmup_steps": 5, "learning_rate": 1e-4},
                         "data": {"directory": str(data)}, method: options}, Path(d))
        selection = REGISTRY.resolve(cfg)
        layout = selection.layout(cfg, {"transformer": {"config": DIT}})
        count = selection.adapter.parameter_count(cfg[method], layout)
        result = describe_layers(selection, cfg, layout, SimpleNamespace(total_steps=15), 1)
        self.assertEqual(sum(g["trainable"] for g in result["ranges"]), count)
        self.assertEqual(sum((len(g["blocks"]) or 1) * len(g["projections"]) for g in result["ranges"]),
                         len(layout))
        self.assertEqual(result["next_step"], 2)
        return result

    def test_all_profiles_and_resolved_projection_shapes(self):
        for base, method in REGISTRY.matrix:
            with self.subTest(base=base, method=method):
                options = {"constraint": .1} if method == "boft" else {"rank": 2}
                result = self.details(base, method, **options)
                group, = result["ranges"]
                self.assertEqual(result["depth"], 2 if base.startswith("moss") else 28)
                self.assertAlmostEqual(group["next_lr"], 4e-5)
                self.assertEqual(group["blocks"], list(range(result["depth"])))
                if method == "lokr":
                    self.assertEqual(group["scale"], 1)
                    self.assertTrue(all(p["factor"] >= 2 for p in group["projections"]))
                elif method == "boft":
                    self.assertEqual(group["alpha"], .1)
                    for p in group["projections"]:
                        self.assertEqual(p["trainable"], p["block_count"] * p["stages"] * p["block_size"]**2)
                elif method == "loha":
                    self.assertEqual(group["scale"], 4)
        dense = self.details("moss_image_base", "lokr", rank=0)
        self.assertEqual(dense["ranges"][0]["scale"], 1)

    def test_override_and_shared_modulation(self):
        report = self.details("moss_image_base", "lora", rank=4, alpha=8, mod_rank=1, up_lr_ratio=3,
                              groups=[{"blocks": [1], "targets": "qv", "rank": 2, "learning_rate": 1e-5},
                                      {"targets": "ffn", "alpha": 2}])
        first, second, shared = report["ranges"]
        self.assertEqual(first["blocks"], [1])
        self.assertAlmostEqual(first["next_lr"], 4e-6)
        self.assertEqual((first["scale"], second["scale"]), (4, .5))
        self.assertEqual((shared["index"], shared["alpha"], shared["blocks"]), (0, 4, []))
        self.assertEqual(report["up_lr_ratio"], 3)
