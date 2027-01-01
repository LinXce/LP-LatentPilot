import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from lp_trainer import config
from lp_trainer.data.layout import tags_prompt, to_layout
from lp_trainer.data.samples import build_manifest, check_data, read_mask, read_pixels, scan
from lp_trainer.files import UserError
from lp_trainer.run import prepare


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "first"
        self.folder.mkdir()
        self.second = self.root / "second"
        self.second.mkdir()
        self.file = self.root / "run.toml"
        self.parts = {k: {"digest": k} for k in ("text_encoder", "tokenizer", "vae")}

    def config(self, text):
        self.file.write_text("schema_version=1\n[data]\n" + text, encoding="utf8")
        return config.load(self.file)

    def test_prefix_and_suffix_combine_with_each_plain_caption_source(self):
        Image.new("RGB", (64, 64), "blue").save(self.folder / "sky.png")
        file = self.folder / "sky.txt"
        file.write_text("blue, sky, blue", encoding="utf8")
        for mode, expected in [("text", "blue, sky, blue"), ("tags", "blue, sky"), ("fixed", "sky")]:
            with self.subTest(mode=mode):
                extra = '\nfixed_caption="sky"' if mode == "fixed" else ""
                cfg = self.config(f'directory="first"\ncaption_format="{mode}"\n'
                                  'prefix="style, "\nsuffix=", daylight"' + extra)
                self.assertEqual(scan(cfg["data"])[0]["prompt"], f"style, {expected}, daylight")
        self.assertEqual(file.read_text(encoding="utf8"), "blue, sky, blue")

    def test_multi_subsets_nested_tags_fixed_and_masks(self):
        image = Image.new("RGBA", (96, 64), "blue")
        image.paste((255, 0, 0, 0), (0, 0, 48, 64))
        (self.folder / "nested").mkdir()
        image.save(self.folder / "nested/sky.png")
        (self.folder / "nested/sky.caption").write_text(" blue , sky, \n blue ", encoding="utf8")
        Image.new("RGB", (64, 64), "red").save(self.second / "sky.png")
        cfg = self.config("""
caption_dropout = 0.3
[[data.subsets]]
directory = "first"
recursive = true
caption_format = "tags"
caption_extension = ".caption"
alpha_mask = true
flip = true
repeats = 3
weight = 0.5
prefix = "art, "
[[data.subsets]]
directory = "second"
caption_format = "fixed"
fixed_caption = "sunset"
[sample]
prompts = ["sunset", "snow"]
negative_prompt = "rain"
""")
        manifest = build_manifest(cfg, self.parts)
        check_data(cfg["data"], manifest)
        a, b, c = manifest["samples"]
        self.assertEqual(a["image"], "nested/sky.png")
        self.assertEqual(a["prompt"], "art, blue, sky")
        self.assertEqual((a["weight"], a["repeats"]), (.5, 3))
        self.assertEqual(read_mask(a).shape, (1, 4, 6))
        self.assertTrue((read_mask(a).flip(-1) == read_mask(b)).all())
        self.assertTrue((read_pixels(a).flip(-1) == read_pixels(b)).all())
        self.assertNotEqual(a["latents"], b["latents"])
        self.assertEqual(a["text"], b["text"])
        self.assertEqual(c["caption"], "")
        conds = manifest["conditions"]
        self.assertEqual(set(conds), {"negative", "empty", "0", "1"})
        self.assertEqual(c["text"], conds["0"]["text"])
        (self.second / "sky.txt").write_text("ignored", encoding="utf8")
        check_data(cfg["data"], manifest)
        (self.folder / "nested/sky.caption").write_text("new", encoding="utf8")
        with self.assertRaisesRegex(UserError, "变化"):
            check_data(cfg["data"], manifest)

    def test_tag_dictionary_and_quoted_comma(self):
        Image.new("RGB", (64, 64)).save(self.folder / "a.png")
        (self.folder / "a.txt").write_text(
            'sky, tree, masterpiece, set, pine. Japanese text reads as "hi, sky"')
        (self.root / "tags.csv").write_text('name,category\ntree,4\nset,3\npine,1\n')
        cfg = self.config('directory="first"\ncaption_format="tags"\ntag_csv="tags.csv"')
        self.assertEqual(scan(cfg["data"])[0]["prompt"],
                         'masterpiece, tree, set, pine, sky. Japanese text reads as "hi, sky"')

    def test_raw_layout_and_invalid_data_before_download(self):
        Image.new("RGB", (64, 64)).save(self.folder / "a.png")
        cfg = self.config('directory="first"\ncaption_extension=".json"\ncaption_format="layout_json"')
        with patch("lp_trainer.models.transfer.urlopen", side_effect=AssertionError("network")):
            with self.assertRaisesRegex(UserError, "缺少"):
                prepare(cfg)
        f = self.folder / "a.json"
        prompt = json.dumps({"summary": {"caption": "house"}, "items": []})
        f.write_text(prompt)
        self.assertEqual(scan(cfg["data"])[0]["prompt"], prompt)
        f.write_text("house, cloud")
        with self.assertRaisesRegex(UserError, "tag_csv"):
            scan(cfg["data"])
        f.write_text("{invalid")
        with self.assertRaisesRegex(UserError, "JSON"):
            scan(cfg["data"])

    def test_ocr_mixed_quotes_escapes_and_positions(self):
        # Check the manually verified MOSS conversion against a local Anima example.
        text = ('masterpiece, safe, 1girl, tree, set, @pine, blue coat. '
                'Japanese text reads as "hi, sky", cloud, "a\\nb", 「hi, sky」. '
                'On the left, tree, blue coat. Japanese SFX reads as 「ドン」.')
        result = json.loads(to_layout(text, {"tree": "4", "set": "3", "pine": "1"}))
        self.assertEqual(result["summary"], {
            "meta": ["masterpiece", "sfw"], "characters": ["tree"], "series": ["set"],
            "artists": ["@pine"], "caption": "1girl, blue coat",
        })
        item, *lines = result["items"]
        self.assertEqual(item, {"label": "character", "position": "left", "characters": ["tree"],
                                "caption": "blue coat"})
        self.assertEqual([item["text"] for item in lines], ["hi, sky", "cloud", "a\nb", "「hi, sky」", "「ドン」"])
        self.assertEqual(lines[-1]["caption"], "Japanese sound effect")
        self.assertEqual(tags_prompt(text, None), text.rstrip("."))
        clause = r'sky, \u00000. Japanese text reads as "hi \"cat\", now. On the left, tree"'
        layout = json.loads(to_layout(clause, {}))
        self.assertEqual(layout["summary"]["caption"], r"sky, \u00000")
        self.assertEqual(layout["items"][0]["text"], r'hi \"cat\", now. On the left, tree')

    def test_invalid_layout_values_are_rejected_early(self):
        Image.new("RGB", (64, 64)).save(self.folder / "a.png")
        cfg = self.config('directory="first"\ncaption_format="layout_json"')
        for bad in ('{"summary":{"x":1e999}}', '{"summary":{},"summary":{}}',
                    r'{"summary":{"caption":"\ud800"}}'):
            (self.folder / "a.txt").write_text(bad, encoding="utf8")
            with self.subTest(bad), self.assertRaisesRegex(UserError, "JSON"):
                scan(cfg["data"])

    def test_cache_keys_follow_only_their_actual_dependencies(self):
        image = self.folder / "a.png"
        caption = self.folder / "a.txt"
        tags = self.root / "tags.csv"
        Image.new("RGBA", (64, 64), "green").save(image)
        caption.write_text("sky, view", encoding="utf8")
        tags.write_text("name,category\nsky,0\n", encoding="utf8")
        cfg = self.config('directory="first"\ntag_csv="tags.csv"\ncaption_format="layout_json"\nalpha_mask=true')
        data = cfg["data"]
        rows = scan(data)
        manifest = build_manifest(cfg, self.parts, rows)
        self.assertNotIn("latents", rows[0])
        baseline = manifest["samples"][0]

        def compare(parts, *changed):
            sample = build_manifest(cfg, parts)["samples"][0]
            self.assertEqual({k for k in ("latents", "text", "mask") if sample[k] != baseline[k]}, set(changed))

        for part in self.parts:
            with self.subTest(part):
                compare({**self.parts, part: {"digest": "new"}}, "latents" if part == "vae" else "text")
        data["repeats"] += 1
        compare(self.parts)
        tags.write_text("name,category\nsky,4\n", encoding="utf8")
        with self.assertRaisesRegex(UserError, "分类表"):
            check_data(data, manifest)
        compare(self.parts, "text")
        tags.write_text("name,category\nsky,0\n", encoding="utf8")
        caption.write_text("sky, sea", encoding="utf8")
        compare(self.parts, "text")
        caption.write_text("sky, view", encoding="utf8")
        Image.new("RGBA", (64, 64), "orange").save(image)
        compare(self.parts, "latents", "mask")

    def test_invalid_config(self):
        for bad in ('caption_format="fixed"', 'fixed_caption="ignored"',
                    'repeats=0', 'caption_dropout=1.5', 'caption_format="layout_json"\nflip=true',
                    'subsets=[{directory="second"}]', '[runtime]\ncache_dir="first/cache"',
                    '[sample]\nwidth=101', '[sample]\nprompts=[""]', '[sample]\nevery_steps=1'):
            with self.subTest(bad), self.assertRaises(UserError):
                self.config('directory="first"\n' + bad)
        for value in ('[{directory="first", bogus=1}]', '[{directory="first",repeats=0}]',
                      '[{directory="first"},{directory="first"}]'):
            with self.subTest(value), self.assertRaises(UserError):
                self.config(f"subsets={value}")
