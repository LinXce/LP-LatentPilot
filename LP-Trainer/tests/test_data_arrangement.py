"""A schedule changes inputs at an optimizer boundary, not the optimizer."""
import io
import json
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from lp_trainer import config
from lp_trainer.data.exposures import batch_detail
from lp_trainer.data.report import summarize
from lp_trainer.data.samples import check_data, scan
from lp_trainer.files import UserError
from lp_trainer.plan import cursor, epoch_batches, exposure, training_plan, update_epoch
from tests.fixtures import tiny_pipeline


class Arrangements(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = tiny_pipeline(self.root)
        self.raw = tomllib.loads(path.read_text("utf8"))
        self.raw["training"].update(optimizer="adamw", max_steps=4, save_every=1)
        self.raw["data"] = dict(
            subsets=[dict(directory="data", caption_format="auto"), dict(directory="other", caption_format="auto")],
            stages=[dict(end_step=1, sources=[1], resolution=64, buckets=False),
                    dict(end_step=4, sources=[2], resolution=96, buckets=False)],
        )
        (self.root / "runs").mkdir()
        (self.root / "other").mkdir()
        for i in range(5):
            Image.new("RGB", (128, 144), (110, i * 30, 55)).save(self.root / f"other/{i}.png")
            (self.root / f"other/{i}.txt").write_text("red, green, blue", "utf8")
        (self.root / "other/0.txt").write_text(json.dumps({
            "caption": {"long": "green", "medium": "red", "short": "red"}, "watermark": []}), "utf8")

    def plan(self):
        cfg = config.parse(self.raw, self.root)
        rows = scan(cfg["data"])
        return cfg, rows, training_plan(cfg["training"], rows)

    def test_epoch_windows_use_their_own_batches_and_keep_the_same_cursor(self):
        train = self.raw["training"]
        del train["max_steps"]
        self.raw["data"]["stages"] = [
            dict(end_epoch=2, sources=[1], resolution=64, buckets=False),
            dict(end_epoch=4, sources=[2], resolution=96, buckets=False),
        ]
        cfg, rows, plan = self.plan()
        self.assertEqual(cfg["training"]["max_epochs"], 4)
        self.assertEqual((plan.total_steps, plan.total_epochs), (10, 4))
        self.assertEqual([(r["start"], r["end"], r["steps_per_epoch"]) for r in plan.data_stages],
                         [(1, 4, 2), (5, 10, 3)])
        self.assertEqual(cursor(4, plan.batches, 2, plan.data_stages), (2, 0))
        self.assertEqual([update_epoch(vars(plan), s) for s in (4, 5, 8)], [2, 3, 4])
        self.assertEqual(batch_detail(cfg["training"], rows, plan, start=4)["remaining_exposure"], 10)
        check_data(cfg["data"], dict(samples=rows, tag_csv=""))
        # Trying a different accumulation count must re-plan, never reuse a cached end step.
        single = training_plan({**cfg["training"], "gradient_accumulation_steps": 1}, rows)
        self.assertEqual([r["end"] for r in single.data_stages], [6, 16])
        train["stages"] = [dict(max_epochs=3), dict(max_epochs=1)]
        cfg, rows, plan = self.plan()
        self.assertEqual([r["end"] for r in plan.stages], [7, 10])
        extended = training_plan({**cfg["training"], "extra_steps": 2}, rows)
        self.assertEqual([r["end"] for r in extended.data_stages], [4, 12])
        self.assertEqual([r["end"] for r in extended.stages], [7, 12])

    def test_invalid_epoch_ranges(self):
        train = self.raw["training"]
        del train["max_steps"]
        stages = self.raw["data"]["stages"] = [dict(end_epoch=1, sources=[1]), dict(end_epoch=2, sources=[2])]
        for end in (0, 1, -1, 1.5, True, 1000001):
            stages[1]["end_epoch"] = end
            with self.assertRaises(UserError, msg=end):
                self.plan()
        stages[1]["end_epoch"] = 2
        stages[1]["end_step"] = 10
        with self.assertRaisesRegex(UserError, "只能设置一个"):
            self.plan()
        del stages[1]["end_epoch"]
        with self.assertRaisesRegex(UserError, "混用"):
            self.plan()
        stages[1] = dict(end_epoch=2, sources=[2])
        train["max_steps"] = 2
        with self.assertRaisesRegex(UserError, "轮次"):
            self.plan()
        del train["max_steps"]
        train["max_epochs"] = 3
        with self.assertRaisesRegex(UserError, "结束轮次"):
            self.plan()

    def test_cursor_and_repeats(self):
        cfg, rows, plan = self.plan()
        self.assertEqual((plan.total_steps, plan.total_epochs), (4, 2))
        self.assertEqual([update_epoch(vars(plan), i) for i in range(1, 5)], [1, 2, 2, 2])
        self.assertEqual([cursor(i, plan.batches, 2, plan.data_stages) for i in range(5)],
                         [(0, 0), (1, 0), (1, 2), (1, 4), (2, 0)])
        self.assertEqual(exposure(cfg["training"], rows, plan), 7)
        detail = batch_detail(cfg["training"], rows, plan, start=1)
        self.assertEqual(detail["exposure"], 7)
        self.assertEqual(detail["remaining_exposure"], 5)
        self.assertEqual([r["remaining"] for r in detail["by_source"]], [0, 5])
        check_data(cfg["data"], dict(samples=rows, tag_csv=""))
        (self.root / "other/3.txt").write_text("changed", "utf8")
        with self.assertRaisesRegex(UserError, "输入内容发生变化"):
            check_data(cfg["data"], dict(samples=rows, tag_csv=""))

    def test_epoch_reads_only_the_current_stage_with_correct_absolute_indices(self):
        _, rows, _ = self.plan()
        for end in (1, 4):
            indices = [index for index, s in enumerate(rows) if s["data_end"] == end]
            for batch in (1, 2, 3):
                local = epoch_batches([rows[i] for i in indices], batch, 1, 7)
                expected = [[indices[i] for i in group] for group in local]
                current = epoch_batches(rows, batch, 1, 7, data_end=end)
                self.assertEqual(list(current), expected)
                truncated = epoch_batches(rows, batch, 1, 7, data_end=end, limit=1)
                self.assertEqual(list(truncated), expected[:1])

    def test_same_source_and_long_run(self):
        self.raw["data"] = dict(directory="other", caption_format="auto",
                                stages=[dict(end_step=1000, resolution=64),
                                        dict(end_step=2000, megapixels=.009216)])
        self.raw["training"].pop("max_steps")
        from lp_trainer.data import pixels

        with patch.object(pixels, "image_bytes", wraps=pixels.image_bytes) as decode:
            cfg, rows, plan = self.plan()
        self.assertEqual(decode.call_count, 5)
        check_data(cfg["data"], dict(samples=rows, tag_csv=""))
        with self.assertRaisesRegex(UserError, "输入内容发生变化"):
            check_data(cfg["data"], dict(samples=[*rows[:-1], dict(rows[-1], image_hash="")], tag_csv=""))
        self.assertEqual(cfg["training"]["max_steps"], 2000)
        self.assertEqual([r["bucket"] for r in rows], [[48, 64]] * 5 + [[80, 96]] * 5)
        report = summarize(rows, cfg["data"], previews=True)
        self.assertEqual(report["image_files"], 5)
        self.assertEqual(report["duplicate_files"], 0)
        self.assertEqual(report["caption_formats"], {"variants": 1, "tags": 4})
        self.assertEqual(cursor(1000, plan.batches, 2, plan.data_stages), (334, 0))
        self.assertEqual(update_epoch(vars(plan), 1001), 335)
        self.assertEqual(plan.total_epochs, 668)

    def test_holdout_is_shared_across_changing_mixtures(self):
        from lp_trainer.data.holdout import validation_indices

        data = self.raw["data"]
        data.update(validation_split=0.4)
        # The standard tiny fixture is 64px wide. Use originals that can
        # actually supply a larger crop in the later stage.
        for i, path in enumerate((self.root / "data").glob("*.png")):
            Image.new("RGB", (128, 128), (100, i, 70)).save(path)
        data["stages"][1]["sources"] = [1, 2]
        for seed in (0, 1, 2, 42):
            data.update(validation_seed=seed)
            cfg, rows, plan = self.plan()
            holdout = {r["image_hash"] for r in rows if r.get("validation")}
            training = {r["image_hash"] for r in rows if not r.get("validation")}
            self.assertTrue(holdout.isdisjoint(training))
            self.assertEqual(plan.validation_files, 3)
            indices = validation_indices(rows, cfg["data"])
            self.assertEqual({rows[i]["image_hash"] for i in indices}, holdout)
            self.assertTrue(all(rows[i]["data_end"] == 4 for i in indices))
            self.assertTrue(any(r["data_end"] == 1 and not r.get("validation") for r in rows))
            check_data(cfg["data"], dict(samples=rows, tag_csv=""))

    def test_cannot_hold_out_an_entire_stage_or_train_on_held_images(self):
        self.raw["data"].update(validation_split=0.99)
        with self.assertRaisesRegex(UserError, "data.validation_split"):
            self.plan()
        self.raw["data"].update(validation_split=0.)
        self.raw["data"]["subsets"].append(dict(directory="data", validation_only=True))
        self.raw["data"]["stages"][1]["sources"].append(3)
        with self.assertRaisesRegex(UserError, "data.validation_only"):
            self.plan()

    def test_model_phases_can_have_different_boundaries_but_need_the_same_end(self):
        train = self.raw["training"]
        del train["max_steps"]
        train["stages"] = [dict(max_steps=2), dict(max_steps=2)]
        _, _, plan = self.plan()
        self.assertEqual([s["end"] for s in plan.stages], [2, 4])
        self.assertEqual([s["end"] for s in plan.data_stages], [1, 4])
        train["stages"][0] = dict(max_steps=1)
        with self.assertRaisesRegex(UserError, "总步数"):
            self.plan()
        train["stages"][0] = dict(max_epochs=1)
        with self.assertRaisesRegex(UserError, "轮次"):
            self.plan()

    def test_bad_windows(self):
        stages = self.raw["data"]["stages"]
        for change in ({"end_step": 1}, {"end_step": 0}, {"end_step": 5}, {"sources": []},
                       {"sources": [3]}, {"sources": [1, 1]}, {"sources": [True]},
                       {"directory": "data"}, {"resolution": 70}, {"megapixels": 1.5},
                       {"sources": [1]}, {"bucket_step": 256, "buckets": True}):
            self.raw["data"]["stages"] = [stages[0], {**stages[1], **change}]
            with self.assertRaises(UserError, msg=change):
                config.parse(self.raw, self.root)
        self.raw["data"]["stages"] = stages
        self.raw["training"].update(batch_size=4, drop_last=True)
        with self.assertRaisesRegex(UserError, "第 1 段"):
            self.plan()

    def test_timeline_and_resume_use_the_actual_epoch_boundaries(self):
        from dataclasses import asdict

        from lp_service.timeline import events, timeline
        from lp_trainer.plan import preview_due, save_due

        self.raw["data"]["stages"] = [
            dict(end_step=3, sources=[1], resolution=64),
            dict(end_step=11, sources=[2], resolution=96),
            dict(end_step=19, sources=[1, 2], resolution=64),
        ]
        self.raw["training"]["max_steps"] = 19
        cfg, _, plan = self.plan()
        self.assertEqual([w["steps_per_epoch"] for w in plan.data_stages], [2, 3, 4])
        view = asdict(plan)
        args = cfg["training"]
        sample = cfg["sample"]
        sample.update(enabled=True, prompts=["a"], at_start=False, at_end=False)
        args.update(checkpoint_every=4, checkpoint_every_epochs=2, checkpoint_at_end=False)
        for every in (0, 1, 3, 4, 5, 6, 9):
            for per in (0, 1, 2, 3, 5):
                args.update(save_every=every, save_every_epochs=per)
                sample.update(every_steps=every, every_epochs=per)
                for start in range(plan.total_steps):
                    expected = {"weights": 0, "states": 0, "images": 0}
                    for step in range(start + 1, plan.total_steps + 1):
                        epoch, offset = cursor(step, plan.batches, 2, plan.data_stages)
                        weight, state = save_due(args, step, epoch, not offset, plan.total_steps)
                        expected["weights"] += weight
                        expected["states"] += state
                        expected["images"] += preview_due(sample, step, epoch, not offset, plan.total_steps)
                    result = events(cfg, view, start)
                    self.assertEqual({k: v["count"] for k, v in result.items()}, expected, (every, per, start))
        self.assertEqual([w["end"] for w in timeline(cfg, view, 2)["data_stages"]], [3, 11, 19])

    def test_train_and_resume_at_switch(self):
        expected = [[("data", 64)] * 2, [("other", 96)] * 2, [("other", 96)] * 2, [("other", 96)]]
        self._train_and_resume(1, expected)

    def test_train_and_resume_at_epoch_switch(self):
        del self.raw["training"]["max_steps"]
        self.raw["data"]["stages"] = [
            dict(end_epoch=1, sources=[1], resolution=64, buckets=False),
            dict(end_epoch=2, sources=[2], resolution=96, buckets=False),
        ]
        expected = [[("data", 64)] * 2, [("data", 64)], [("other", 96)] * 2,
                    [("other", 96)] * 2, [("other", 96)]]
        self._train_and_resume(2, expected)

    def _train_and_resume(self, switch, expected):
        import torch
        from safetensors.torch import load_file

        from lp_trainer import core
        from lp_trainer.artifacts import Archive
        from lp_trainer.cache import encode
        from lp_trainer.run import prepare

        torch.set_num_threads(1)
        observed = []

        def fit(state=None):
            cfg = config.parse(self.raw, self.root)
            if state:
                cfg["resume"]["state"] = str(state)
            run = prepare(cfg)
            for kind in ("latents", "text"):
                with run.stage("cache-" + kind):
                    encode(run, kind)
            update = core.update

            def collect(*args, **kwargs):
                group = args[5]
                rows = run.inputs["samples"]
                observed.append([(Path(rows[i]["directory"]).name, rows[i]["bucket"][0]) for b in group for i in b])
                return update(*args, **kwargs)

            with run.stage("train"), patch.object(core, "update", collect):
                core.train(run)
            return run.directory

        full = fit()
        self.assertEqual(observed, expected)
        saved = full / f"checkpoints/step_{switch:08d}"
        final = f"checkpoints/step_{len(expected):08d}"
        archive = Archive.open(full)
        self.assertEqual(archive.checkpoint(saved)["offset"], 0)
        observed.clear()
        rest = fit(saved)
        self.assertEqual(observed, expected[switch:])
        for sub in ("trainable.safetensors", "optimizer/adamw.safetensors", "rng/streams.safetensors"):
            a, b = (load_file(root / final / sub) for root in (full, rest))
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]), key)

        observed.clear()
        self.raw.update(resume={"state": str(full / final)})
        self.raw["training"]["extra_steps"] = 2
        extended = fit()
        self.assertEqual(observed, [[("other", 96)] * 2] * 2)
        self.assertEqual(Archive.open(extended).target, len(expected) + 2)
