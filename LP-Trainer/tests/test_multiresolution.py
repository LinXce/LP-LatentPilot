"""The same image may be trained at several sizes but remains one input file."""

import io
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from lp_service.dataset_adjustments import preview
from lp_trainer import config
from lp_trainer.data import pixels
from lp_trainer.data.exposures import batch_detail
from lp_trainer.data.report import summarize
from lp_trainer.data.samples import build_manifest, check_data, read_mask, scan
from lp_trainer.data.size import image_buckets
from lp_trainer.files import UserError, read_json
from lp_trainer.identity import settings_digest
from lp_trainer.plan import epoch_batches, training_plan


class MultiResolution(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.source = self.home / "source"
        self.source.mkdir()
        self.parts = {k: {"digest": k} for k in ("text_encoder", "tokenizer", "vae")}

    def settings(self, **data):
        raw = dict(schema_version=1, data={"directory": "source", "caption_format": "fixed",
                                             "fixed_caption": "sky", **data})
        return config.parse(raw, self.home)

    def test_canonical_limits_and_legacy_identity(self):
        original = self.settings(resolution=1024)
        old = deepcopy(original)
        del old["data"]["bucket_step"]
        self.assertEqual(settings_digest(old), settings_digest(original))
        self.assertNotIn("resolutions", original["data"])
        multi = self.settings(resolutions=[1024, 512, 768, 512])
        self.assertEqual(multi["data"]["resolutions"], [512, 768, 1024])
        self.assertNotIn("resolution", multi["data"])
        self.assertNotIn("megapixels", multi["data"])
        self.assertEqual(settings_digest(multi), settings_digest(self.settings(resolutions=[768, 1024, 512])))
        self.assertNotEqual(settings_digest(multi), settings_digest(original))
        self.assertNotEqual(settings_digest(multi),
                            settings_digest(self.settings(resolutions=[512, 768, 1024], bucket_step=64)))
        for settings in (dict(resolution=512), dict(megapixels=1)):
            with self.assertRaisesRegex(UserError, "只能设置一个"):
                self.settings(resolutions=[512], **settings)
        for values in ([], [0], [32], [2049], [777], [False], [128.0], ["512"], [None], [[512]], "512"):
            with self.subTest(values=values), self.assertRaisesRegex(UserError, "data.resolutions"):
                self.settings(resolutions=values)
        for step in (-1, True, 24, 128, 2049):
            with self.subTest(step=step), self.assertRaisesRegex(UserError, "data.bucket_step"):
                self.settings(resolutions=[64, 512], bucket_step=step)
        with self.assertRaisesRegex(UserError, "data.bucket_step"):
            self.settings(megapixels=.01, bucket_step=128)

    def test_each_actual_shape_once_with_buckets_and_square_crops(self):
        data = self.settings(resolutions=[1024, 512, 768, 512], bucket_step=64)["data"]
        wide = image_buckets(2000, 1000, data, 16)
        self.assertEqual(wide, [(1408, 704), (1024, 512), (704, 320)])
        self.assertEqual(image_buckets(1000, 2000, data, 16), [(h, w) for w, h in wide])
        self.assertEqual(image_buckets(400, 350, data, 16), [(384, 320)])
        coarse = dict(data, bucket_step=512)
        self.assertEqual(image_buckets(2048, 512, coarse, 16), [(2048, 512), (1024, 512), (512, 512)])
        self.assertEqual(image_buckets(512, 2048, coarse, 16), [(512, 2048), (512, 1024), (512, 512)])
        with self.assertRaisesRegex(UserError, "原图短边"):
            image_buckets(40, 300, data, 16)
        (self.source / "group").mkdir()
        Image.new("RGB", (40, 300)).save(self.source / "group/small.png")
        with self.assertRaisesRegex(UserError, "data.bucket_step .*原图短边 40.*group/small.png"):
            scan(dict(data, recursive=True))
        self.assertEqual(image_buckets(2000, 1000, self.settings(megapixels=1, bucket_step=64)["data"], 16),
                         [(1408, 704)])
        data.update(buckets=False)
        self.assertEqual(image_buckets(2000, 1000, data, 16), [(992, 992), (768, 768), (512, 512)])
        self.assertEqual(image_buckets(300, 97, data, 16), [(96, 96)])

    def test_validation_only_checks_the_crop_it_uses(self):
        masks = self.home / "masks"
        masks.mkdir()
        for name, color in (("a", "red"), ("b", "blue")):
            Image.new("RGB", (256, 128), color).save(self.source / f"{name}.png")
            Image.new("L", (256, 128), 255).save(masks / f"{name}.png")
        cfg = self.settings(resolutions=[128, 256], mask_directory="masks", validation_split=.2)
        data = cfg["data"]
        held = next(r["image"] for r in scan(data) if r.get("validation"))
        top = Image.new("L", (256, 128))
        top.paste(255, (0, 0, 256, 5))
        top.save(masks / held)
        rows = scan(data)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["bucket"] for r in rows if r.get("validation")], [[256, 128]])
        self.assertTrue(all("_crop_error" not in r for r in rows))
        with self.assertRaisesRegex(UserError, "独立蒙版在 176×80"):
            scan(dict(data, validation_split=0.))
        rgba = Image.new("RGBA", (256, 128), "green")
        rgba.putalpha(top)
        rgba.save(self.source / "a.png")
        Image.new("RGBA", (256, 128), "blue").save(self.source / "b.png")
        with self.assertRaisesRegex(UserError, "透明度蒙版在 176×80"):
            scan(self.settings(resolutions=[128, 256], alpha_mask=True)["data"])

    def test_manifest_preview_masks_and_plan_identify_actual_variants(self):
        masks = self.home / "mask"
        masks.mkdir()
        for name, size in (("a", (320, 160)), ("b", (64, 64))):
            Image.new("RGB", size, "navy").save(self.source / f"{name}.png")
            Image.new("L", size, 255).save(masks / f"{name}.png")
        cfg = self.settings(resolutions=[64, 96, 128], bucket_step=32, flip=True, repeats=2,
                            mask_directory="mask", edits=[dict(image="a.png", x=1.)])
        data = cfg["data"]
        with patch.object(pixels, "image_bytes", wraps=pixels.image_bytes) as read:
            rows = scan(data)
            self.assertEqual(read.call_count, 2)
        manifest = build_manifest(cfg, self.parts, rows)
        check_data(data, manifest)
        records = manifest["samples"]
        self.assertTrue(all("_smaller" not in r for r in records))
        self.assertEqual(len(records), 8)
        self.assertEqual(len({r["latents"] for r in records}), 8)
        self.assertEqual(len({r["text"] for r in records}), 1)
        self.assertEqual(len({r["mask"] for r in records}), 8)
        view = preview(self.source / "a.png", {"data.resolutions": [128, 96, 64], "data.bucket_step": 32,
                                              "position": {"x": 1.}})
        self.assertEqual(view["variants"], [dict(bucket=r["bucket"], crop=r["crop"]) for r in records
                                             if r["image"] == "a.png" and not r["flip"]])
        for r in records:
            w, h = r["bucket"]
            self.assertEqual(pixels.processed_image(r).size, (w, h))
            self.assertEqual(tuple(read_mask(r).shape[-2:]), (h // 16, w // 16))
        stats = summarize(records, data)
        self.assertEqual((stats["image_files"], stats["training_files"], stats["duplicate_files"]), (2, 2, 0))
        self.assertEqual((stats["training_shapes"], stats["merged_shapes"], stats["flipped_items"]), (4, 2, 4))
        self.assertEqual(sum(r["files"] for r in stats["resolutions"]), 2)
        args = {**cfg["training"], "batch_size": 3, "max_epochs": 1}
        plan = training_plan(args, records)
        self.assertEqual(plan.examples, 16)
        counts = batch_detail(args, records, plan)["by_source"][0]
        self.assertEqual((counts["files"], counts["variants"], counts["raw"]), (2, 8, 16))
        batches = epoch_batches(records, 3, args["seed"], 0, settings=args)
        for group in batches:
            self.assertEqual(len({tuple(records[i]["bucket"]) for i in group}), 1)
        self.assertEqual(sorted(i for group in batches for i in group), sorted(list(range(8)) * 2))
        args["drop_last"] = True
        dropped = training_plan(args, records)
        self.assertEqual((dropped.examples, dropped.dropped), (12, 4))
        Image.new("RGB", (320, 160), "green").save(self.source / "a.png")
        with self.assertRaisesRegex(UserError, "发生变化"):
            check_data(data, manifest)

    def test_one_validation_image_and_matching_slider_pairs(self):
        neg = self.home / "other"
        neg.mkdir()
        for i in range(3):
            Image.new("RGB", (160, 160), (20+i, 0, 0)).save(self.source / f"{i}.png")
            Image.new("RGB", (160, 160), (0, 20+i, 0)).save(neg / f"{i}.png")
        split = dict(validation_split=.33, resolutions=[64, 96, 128])
        data = self.settings(**split, flip=True)["data"]
        rows = scan(data)
        held = [r for r in rows if r.get("validation")]
        self.assertEqual(len(held), 1)
        self.assertEqual(held[0]["bucket"], [128, 128])
        self.assertEqual(sum(s["image"] == held[0]["image"] for s in rows), 1)
        self.assertEqual(len(rows), 13)
        self.assertEqual(summarize(rows, data)["training_files"], 2)
        raw = dict(schema_version=1, data=dict(**split, slider_mode="paired", slider_target="sky",
                                               slider_positive_dir="source", slider_negative_dir="other"))
        cfg = config.parse(raw, self.home)
        data = cfg["data"]
        rows = scan(data)
        self.assertEqual(len(rows), 7)
        for row in rows:
            for key in ("image", "bucket", "crop", "validation", "scale_variant"):
                self.assertEqual(row.get(key), row["negative"].get(key))
        check_data(data, {"samples": rows})
        detail = summarize(rows, data)
        self.assertEqual((detail["pairs"], detail["training_pairs"], detail["validation_pairs"]), (3, 2, 1))
        self.assertEqual((detail["image_files"], detail["training_shapes"], detail["merged_shapes"]), (6, 6, 0))
        self.assertEqual(sum(b["examples"] for b in detail["buckets"]), 6)

    def test_text_direction_uses_each_noise_size_once(self):
        raw = dict(schema_version=1, data=dict(resolutions=[64, 80, 128], bucket_step=32, slider_mode="text",
                                              slider_target="sky", slider_positive="red", slider_negative="blue"))
        cfg = config.parse(raw, self.home)
        rows = scan(cfg["data"])
        self.assertEqual([s["bucket"] for s in rows], [[128, 128], [64, 64]])
        stats = summarize(rows, cfg["data"])
        self.assertEqual((stats["training_shapes"], stats["merged_shapes"], stats["image_files"]), (2, 1, 0))
        args = dict(cfg["training"], gradient_accumulation_steps=2, batch_size=2)
        plan = training_plan(args, rows)
        self.assertEqual((plan.steps_per_epoch, plan.examples), (2, 8))
        self.assertEqual(batch_detail(args, rows, plan)["by_source"][0]["raw"], 8)


class TinyMultiResolutionRun(unittest.TestCase):
    def test_cpu_epoch_cache_resume_and_exports(self):
        import torch
        from safetensors.torch import load_file
        from lp_trainer.cache import encode
        from lp_trainer.core import train
        from lp_trainer.run import prepare, reopen
        from lp_trainer.validation import preflight
        from tests.fixtures import tiny_pipeline

        def fit():
            with redirect_stdout(io.StringIO()):
                cfg = config.parse(raw, home)
                prepared = prepare(cfg)
                run = reopen(cfg, prepared.directory, prepared.run_id)
                for kind in ("latents", "text"):
                    with run.stage("cache-" + kind):
                        self.assertEqual(encode(run, kind), 0)
                with run.stage("train"):
                    self.assertEqual(train(run), 0)
            return run.directory

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            raw = tomllib.loads(tiny_pipeline(home).read_text(encoding="utf8"))
            Image.new("RGB", (160, 160), "red").save(home / "data/0.png")
            raw["data"] = dict(directory="data", resolutions=[128, 64, 96, 128], bucket_step=32)
            raw["training"].update(batch_size=1, gradient_accumulation_steps=1, max_epochs=1)
            raw["training"].pop("max_steps")
            checked = preflight(config.parse(raw, home), verify_files=True)
            count = len(checked.samples)
            self.assertGreater(count, 3)
            first = fit()
            self.assertEqual(read_json(first / "result.json")["trained_examples"], count)
            self.assertEqual(read_json(first / "cache/latents/index.json")["items"], count)
            self.assertEqual(len(read_json(first / "cache/text/index.json")["keys"]), 3)
            self.assertTrue((first / "exports/same.safetensors").is_file())
            raw["resume"] = dict(state=str(first / "checkpoints/step_00000002"))
            raw["data"]["resolutions"] = [64, 96, 128]
            second = fit()
            self.assertNotEqual(first, second)
            path = f"checkpoints/step_{count:08}/trainable.safetensors"
            a, b = (load_file(out / path) for out in (first, second))
            self.assertEqual(a.keys(), b.keys())
            self.assertTrue(all(torch.equal(t, b[key]) for key, t in a.items()))
            raw["data"]["resolutions"] = [64, 96]
            with self.assertRaises(UserError):
                preflight(config.parse(raw, home), verify_files=True)
