"""A held-out score is observable, reproducible and never part of a gradient update."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.core import train
from lp_trainer.data.encoding_plan import bind_batches
from lp_trainer.data.holdout import partition, validation_indices
from lp_trainer.data.report import summarize
from lp_trainer.files import UserError
from lp_trainer.gradients import Gradients
from lp_trainer.plan import epoch_batches, training_plan
from lp_trainer.run import prepare, request_stop
from tests.fixtures import tiny_pipeline


class HeldOutTests(unittest.TestCase):
    def test_split_is_content_disjoint_and_ignores_duplicates_repeats_and_flips(self):
        cfg = dict(validation_seed=17, validation_split=0.5, validation_limit=1)
        rows = [dict(image_hash=c, flip=flip, repeats=3, bucket=[64, 64], directory="train",
                     alpha_mask=False, prompt=c) for c in "abcdabcd" for flip in (False, True)]
        samples = partition(rows, cfg)
        selected = {row["image_hash"] for row in samples if row.get("validation")}
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(not row["flip"] for row in samples if row.get("validation")))
        self.assertEqual(selected, {s["image_hash"] for s in partition(rows[::-1], cfg) if s.get("validation")})
        self.assertEqual(len(validation_indices(samples, cfg)), 1)
        self.assertEqual(len(validation_indices(samples, {**cfg, "validation_limit": 0})), 2)
        report = summarize(samples, cfg)
        self.assertEqual((report["training_files"], report["validation_files"], report["validation_examples"]),
                         (4, 4, 1))
        opts = dict(max_steps=3, max_epochs=0, batch_size=5, gradient_accumulation_steps=2, warmup_steps=0)
        self.assertEqual(training_plan(opts, samples).examples, 24)
        for group in epoch_batches(samples, 5, 13, 0):
            self.assertTrue(all(samples[i]["image_hash"] not in selected for i in group))
        self.assertFalse(any("validation" in s for s in rows))

    def test_split_rejects_empty_training_and_leakage(self):
        single = dict(image_hash="x", flip=False)
        held = dict(single, validation=True)
        for rows, split, msg in (([single, single], .2, "至少需要"), ([held], 0, "至少保留"),
                                 ([single, held], 0, "内容相同"), ([single, held], .2, "不能同时")):
            with self.subTest(message=msg), self.assertRaisesRegex(UserError, msg):
                partition(rows, {"validation_seed": 42, "validation_split": split})

    def test_earlier_validation_text_never_steals_training_or_empty_slots(self):
        cfg = {"runtime": {"text_encoder_batch_size": 3}}
        def layout(include):
            training = [dict(text=c, text_tokens=5) for c in "abc"]
            held = [dict(text=c, text_tokens=5, validation=True) for c in "cdeb"] if include else []
            empty = {"empty": {"text": "e"}}
            bind_batches(cfg, [*held, *training], empty)
            return training, empty["empty"]["text"]
        self.assertEqual(layout(False), layout(True))

    def test_layer_norms_and_channel_rank_use_pre_clip_gradients(self):
        p = torch.nn.Parameter(torch.tensor([[3., 4.], [0., 0.]]))
        q = torch.nn.Parameter(torch.tensor([0.]))
        p.grad, q.grad = torch.tensor([[3., 0.], [4., 0.]]), torch.tensor([12.])
        monitor = Gradients({"layers.5.proj.o.down": p, "layers.5.proj.o.up": q}, 3)
        monitor.before()
        torch.nn.utils.clip_grad_norm_([p, q], 1.)
        with torch.no_grad():
            p.mul_(2.)
        result = monitor.after()
        self.assertEqual(result["layers"], [dict(layer=5, grad=13., weight=10., change=5.)])
        channel, = result["channels"]
        self.assertEqual((channel["channel"], channel["projection"], channel["norm"]), (0, "layers.5.proj.o", 5.))
        self.assertAlmostEqual(channel["ratio"], math.sqrt(2.), places=6)


class ValidationTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve()
        cls.path = tiny_pipeline(cls.root)
        # Ensure the dropped caption still has a nonempty token sequence.
        (cls.root / "model/tokenizer/chat_template.jinja").write_text("p{{ messages[0].content }}", encoding="utf8")
        folder = cls.root / "validation"
        folder.mkdir()
        for i, color in enumerate(("yellow", "purple")):
            Image.new("RGB", (64, 64), color).save(folder / f"{i}.png")
            (folder / f"{i}.txt").write_text(["green", "black"][i], encoding="utf8")

    def execute(self, *, validation=True, state=None, every=1, limit=0, interrupt=False, ratio=0.):
        cfg = config.load(self.path)
        cfg["lora"].update(dropout=0.2, down_init="weight_svd_nodc", svd_drop_loud=1, calibration_samples=2)
        cfg["data"]["caption_dropout"] = 0.2
        cfg["runtime"].update(text_encoder_batch_size=3, vae_batch_size=2, prefetch_batches=1)
        cfg["training"].update(ema_window=.1, optimizer="muon", max_grad_norm=.01, warmup_ratio=ratio)
        if validation:
            cfg["data"].update(directory="", validation_every=every, validation_limit=limit, subsets=[
                dict(directory=str(self.root / "validation"), validation_only=True, flip=True, weight=5., repeats=4),
                dict(directory=str(self.root / "data"))])
            cfg["training"].update(gradient_every=2, gradient_top_k=2)
        if state:
            cfg["resume"]["state"] = str(state)
        points = []
        with contextlib.redirect_stdout(io.StringIO()):
            run = prepare(cfg)
            def emit(kind, **data):
                if kind == "progress":
                    points.append(data)
                if kind == "validating" and interrupt:
                    request_stop(run.directory)
            run.emit = emit
            for kind in ("latents", "text"):
                with run.stage("cache-" + kind):
                    self.assertEqual(encode(run, kind), 0)
            with run.stage("train"):
                self.assertEqual(train(run), 130 if interrupt else 0)
        return run.directory, points, json.loads((run.directory / "result.json").read_text("utf8"))

    def test_muon_resume_inside_ratio_warmup(self):
        full, points, _ = self.execute(validation=False, ratio=.75)
        mid = full / "checkpoints/step_00000002"
        resumed, tail, _ = self.execute(validation=False, state=mid, ratio=.75)
        self.assertNotEqual(full, resumed)
        self.assertEqual([p["lr"] for p in tail], [p["lr"] for p in points[2:]])
        self.assertEqual([p["step"] for p in tail], [3, 4])
        for i, point in enumerate(points):
            self.assertAlmostEqual(point["lr"], points[-1]["lr"] * min(1., (i + 1) / 3))
        for name in ("trainable.safetensors", "optimizer/muon.safetensors", "ema.safetensors"):
            a, b = (load_file(path / "checkpoints/step_00000004" / name) for path in (full, resumed))
            self.assertEqual(a.keys(), b.keys())
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a), name)
        with self.assertRaises(UserError):
            self.execute(validation=False, state=mid, ratio=.5)

    def test_evaluation_does_not_change_training_and_resumes_exactly(self):
        base, baseline, _ = self.execute(validation=False)
        full, points, summary = self.execute()
        resumed, tail, _ = self.execute(state=full / "checkpoints/step_00000002", every=0)
        self.assertEqual([p["step"] for p in tail if "validation_loss" in p], [4])
        self.assertEqual([p["step"] for p in points if "gradients" in p], [2, 4])
        self.assertEqual(summary["best_validation_loss"], min(p["validation_loss"] for p in points))
        self.assertEqual(summary["validation_examples"], 2)
        self.assertEqual(summary["microbatch_counts"], [{"size": 1, "batches": 6}])
        tail_summary = json.loads((resumed / "result.json").read_text("utf8"))
        self.assertEqual(tail_summary["microbatch_counts"], [{"size": 1, "batches": 3}])
        for key in ("validation_id", "validation_loss", "gradients", "grad_norm"):
            self.assertEqual(tail[-1][key], points[-1][key])
        for key in ("examples", "loss", "grad_norm", "epoch"):
            self.assertEqual([p[key] for p in baseline], [p[key] for p in points])
        for point in points:
            if "gradients" in point:
                g = point["gradients"]
                self.assertLessEqual(len(g["channels"]), 2)
                self.assertAlmostEqual(math.hypot(*(r["grad"] for r in g["layers"])), point["grad_norm"], places=6)
        for name in ("trainable.safetensors", "optimizer/muon.safetensors", "rng/streams.safetensors",
                     "ema.safetensors"):
            a, b, c = (load_file(path / "checkpoints/step_00000004" / name) for path in (base, full, resumed))
            self.assertEqual(a.keys(), b.keys())
            self.assertEqual(b.keys(), c.keys())
            self.assertTrue(all(torch.equal(a[k], b[k]) and torch.equal(b[k], c[k]) for k in a), name)

    def test_stop_during_validation_preserves_completed_update_without_partial_score(self):
        folder, points, result = self.execute(interrupt=True)
        self.assertEqual(result["status"], "stopped")
        self.assertEqual((result["step"], result["saved"]), (1, True))
        self.assertTrue((folder / "checkpoints/step_00000001" / "state.json").is_file())
        self.assertNotIn("validation_loss", points[0])
        self.assertNotIn("best_validation_loss", result)
