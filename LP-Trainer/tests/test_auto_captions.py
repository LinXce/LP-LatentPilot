import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from lp_trainer.data.captions import detect, render
from lp_trainer.data.report import summarize
from lp_trainer.data.samples import check_data, scan
from lp_trainer.files import UserError


class MixedCaptions(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.data = dict(directory=str(self.folder), subsets=[], recursive=True,
                         caption_format="auto", caption_extension=".txt", prefix="", suffix="",
                         tag_csv="", alpha_mask=False, flip=False, repeats=1,
                         weight=1., resolution=64, buckets=False)

    def add(self, name, content):
        path = self.folder / name
        Image.new("RGB", (96, 96), (100, len(name), 32)).save(path.with_suffix(".png"))
        path.write_text(content, "utf-8-sig")
        return path

    def test_mixed_sidecars_and_formats(self):
        nl = "A girl, with long hair, walks outside."
        self.add("a.txt", nl)
        self.add("b.txt", "1girl, blue_eyes, white dress")
        self.add("c.txt", json.dumps({"caption": {"long": "blue", "medium": " blue ", "short": "red"},
                                      "watermark": ["ignored"], "borders": []}))
        layout = '{"summary":{"caption":"black"},"items":[]}'
        self.add("d.caption", layout)
        self.add("e.json", '{"short":"singular"}')
        self.add("f.txt", "一位女孩，身后是蓝色的天空。")
        (self.folder / "a.json").write_text("broken", "utf8")
        rows = scan(self.data)
        self.assertEqual([row["caption_mode"] for row in rows],
                         ["text", "tags", "variants", "layout_json", "variants", "text"])
        self.assertEqual(rows[0]["prompt"], nl)
        self.assertEqual(rows[2]["prompt"], "blue")
        self.assertEqual([v["prompt"] for v in rows[2]["caption_variants"]], ["red"])
        self.assertEqual(rows[3]["prompt"], layout)
        self.assertNotIn("caption_variants", rows[4])
        self.assertNotIn("caption_examples", summarize(rows))
        stats = summarize(rows, previews=True)
        self.assertEqual(stats["caption_formats"], dict(text=2, tags=1, variants=2, layout_json=1))
        self.assertEqual(stats["caption_examples"]["variants"]["prompts"], ["blue", "red"])
        check_data(self.data, {"samples": rows, "tag_csv": ""})
        (self.folder / "e.txt").write_text("new", "utf8")
        with self.assertRaisesRegex(UserError, "列表发生变化"):
            check_data(self.data, {"samples": rows, "tag_csv": ""})

    def test_tags_edits_and_no_json_fallback(self):
        self.data.update(prefix="style, ", suffix=" end")
        rules = [dict(action="remove", tag="red")]
        for text, expected in [("red, green, blue", "style, green, blue end"),
                               ("It is red, green, or blue.", "style, It is red, green, or blue. end")]:
            self.assertEqual(render(self.data, "test.txt", None, text.encode(), rules)[1], expected)
        for text in ("{}", '{"caption":{"long":" "}}', '{"summary":{},"items":[1]}',
                     '{"long":"xxx","long":"yyy"}', '{"short":3}', '{"caption":', '{"bad":"json"}',
                     '{"summary":{}}', '{"long":"\\ud800"}', '{"caption":{"short":"\\u0000"}}'):
            with self.assertRaisesRegex(UserError, "test.txt", msg=text):
                render(self.data, "test.txt", None, text.encode())
        self.assertEqual(detect("中文描述，有两个逗号，不要拆分", "a.txt")[0], "text")
        self.assertEqual(detect("[soft light:0.4]", "a.txt")[0], "text")
        raw = '{"long":"keep"}'
        self.assertEqual(render({**self.data, "caption_format":"text"}, "a.txt", None, raw.encode())[1],
                         "style, " + raw + " end")
