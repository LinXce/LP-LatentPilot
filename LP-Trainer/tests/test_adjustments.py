import tempfile
import unittest
from collections import Counter
from pathlib import Path

import tomli_w
from PIL import Image

from lp_trainer import config
from lp_trainer.data.adjustments import changes, labels
from lp_trainer.data.samples import build_manifest, check_data, scan
from lp_trainer.files import UserError
from lp_trainer.plan import epoch_batches, training_plan


class Adjustments(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.file = self.base / "test.toml"
        for i, name in enumerate(("a", "b", "c", "d")):
            folder = self.base / name
            folder.mkdir()
            for j in range(2 if i == 1 else 1):
                img = Image.new("RGB", (128, 64), (i, j, 12))
                img.paste("red", (64, 0, 128, 64))
                img.save(folder / f"{j}.png")
                (folder / f"{j}.txt").write_text("sky, blue, blue eyes", encoding="utf8")

    def load(self, **values):
        self.file.write_text(tomli_w.dumps(dict(schema_version=1, data={"resolution": 64, "buckets": False, **values})),
                             encoding="utf8")
        return config.load(self.file)

    def test_share_accounting_for_epoch_flip_and_validation(self):
        cfg = self.load(subsets=[dict(directory="a", sampling_share=60, flip=True),
                                dict(directory="b", sampling_share=25, weight=.5),
                                dict(directory="c", sampling_share=15), dict(directory="d", validation_only=True)])
        samples = scan(cfg["data"])
        plan = training_plan(cfg["training"], samples)
        self.assertEqual(plan.examples, 20)
        for i in range(3):
            batches = epoch_batches(samples, 1, 7, i, settings=cfg["training"])
            counts = Counter(Path(samples[index]["directory"]).name for batch in batches for index in batch)
            self.assertEqual(counts, {"a": 12, "b": 5, "c": 3})
        self.assertEqual(sorted(s["repeats"] for s in samples if s["weight"] == .5), [2, 3])

    def test_mixture_errors_precede_training(self):
        for b in (dict(sampling_share=50, repeats=2), dict(validation_only=True, sampling_share=1), {}):
            with self.assertRaisesRegex(UserError, "sampling_share"):
                self.load(subsets=[dict(directory="a", sampling_share=1), dict(directory="b", **b)])
        with self.assertRaisesRegex(UserError, "1000"):
            scan(self.load(subsets=[dict(directory="a", sampling_share=1000),
                                    dict(directory="b", sampling_share=1)])["data"])

    def test_rules_change_only_relevant_cache_keys_and_preserve_sources(self):
        folder = self.base / "b"
        originals = {p: p.read_bytes() for p in folder.iterdir()}
        parts = {k: {"digest": k} for k in ("text_encoder", "tokenizer", "vae")}

        def manifest(*edits):
            return build_manifest(self.load(directory="b", edits=list(edits)), parts)

        original = manifest()["samples"][0]
        crop = dict(image="0.png", x=1.)
        cropped = manifest(crop)["samples"][0]
        self.assertEqual(cropped["crop"], [64, 0, 128, 64])
        self.assertNotEqual(cropped["latents"], original["latents"])
        self.assertEqual(cropped["text"], original["text"])
        changed = manifest(crop, dict(action="replace", tag="blue", to="green"),
                           dict(action="remove", tag="sky"), dict(action="add", tag="blue eyes"))["samples"][0]
        self.assertEqual(changed["prompt"], "green, blue eyes")
        self.assertEqual(cropped["latents"], changed["latents"])
        self.assertNotEqual(cropped["text"], changed["text"])
        self.assertEqual(originals, {p: p.read_bytes() for p in folder.iterdir()})
        (folder / "1.txt").unlink()
        data = self.load(directory="b", edits=[dict(image="1.png", exclude=True)])
        result = build_manifest(data, parts)
        self.assertEqual(len(result["samples"]), 1)
        check_data(data["data"], result)
        (folder / "1.png").rename(folder / "renamed.png")
        with self.assertRaisesRegex(UserError, "edits"):
            check_data(data["data"], result)

    def test_bad_paths_rules_and_positions(self):
        for rows in ([dict(image="a", x=True)], [dict(image="A", x=0), dict(image="a", y=1)],
                     [dict(image="/a", x=.5)], [dict(image="D:/a", x=.5)], [dict(image="x/../b", y=.5)],
                     [dict(image="a", exclude=1)], [dict(action="add", tag="a,b")],
                     [dict(action="replace", tag="x")], [dict(image="b", x=float("nan"))]):
            with self.assertRaisesRegex(UserError, "data.edits"):
                changes(rows)
        with self.assertRaisesRegex(UserError, "edits"):
            labels("all", [dict(action="remove", tag="all")])
        with self.assertRaisesRegex(UserError, "JSON"):
            self.load(directory="a", caption_format="layout_json", edits=[dict(action="add", tag="x")])
