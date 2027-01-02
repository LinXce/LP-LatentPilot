"""A variable caption changes the condition, never the number of image rows."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from lp_trainer import config
from lp_trainer.data.batches import batch
from lp_trainer.data.caption_variants import parse
from lp_trainer.data.samples import scan
from lp_trainer.files import UserError
from lp_trainer.models.token_plan import measure
from tests.fixtures import tiny_pipeline


class CaptionVariants(unittest.TestCase):
    def test_json_has_no_silent_coercions(self):
        self.assertEqual(parse('{"short":"red", "medium":" red ", "long":"red rose"}', "a"), ["red rose", "red"])
        for raw in ('[]', '{}', '{"long": null}', '{"long": " "}', '{"short":1}', '{"long":"x","long":"y"}',
                    '{"short":"a", "other":"b"}', '{"short":"\\u0000"}', '{"short":"\\udc00"}'):
            with self.assertRaises(UserError, msg=raw):
                parse(raw, "a")

    def test_largest_actual_token_count_sets_budget_and_limits(self):
        cfg = {"data": {"caption_dropout": 0, "max_tokens": 6}}
        rows = [dict(flip=False, image="a", prompt="abc", caption="a.json", bucket=(64, 64),
                     caption_variants=[dict(prompt="abcdef"), dict(prompt="x")])]
        info = measure(None, cfg, rows, bind=True, encode=len)
        self.assertEqual(info["longest"], 6)
        self.assertEqual((rows[0]["budget_text"], rows[0]["text_tokens"]), (6, 3))
        self.assertEqual(rows[0]["caption_variants"][1]["text_tokens"], 1)
        cfg["data"]["max_tokens"] = 5
        with self.assertRaises(UserError):
            measure(None, cfg, rows, bind=True, encode=len)

    def test_encode_all_texts_once_and_train_reusing_crops(self):
        from lp_trainer.cache import Reader, encode
        from lp_trainer.core import train
        from lp_trainer.run import prepare

        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            path = tiny_pipeline(Path(d).resolve())
            for file in (path.parent / "data").glob("*.txt"):
                file.with_suffix(".json").write_text(json.dumps(
                    dict(short="cat", medium="red cat", long=file.stem + " a longer description")), "utf8")
            # The tiny fixture normally renders an empty prompt to zero tokens.
            template = path.parent / "model/tokenizer/chat_template.jinja"
            template.write_text("prefix{{ messages[0]['content'] }}", "utf8")
            cfg = config.load(path)
            cfg["data"].update(caption_format="variants", caption_extension=".json", prefix="art ",
                               flip=True, suffix=".", caption_dropout=.2)
            cfg["runtime"]["text_encoder_batch_size"] = 2
            raw = scan(cfg["data"])
            self.assertEqual(len(raw), 6)
            self.assertEqual(raw[0]["caption_variants"][1]["prompt"], "art cat.")
            run = prepare(cfg)
            for kind in ("latents", "text"):
                with run.stage("cache-" + kind):
                    self.assertEqual(encode(run, kind), 0)
            reader = Reader(run)
            self.assertEqual(len(reader.files), 6 + 3 + 2 + 1)
            rng = torch.Generator().manual_seed(45)
            saved = rng.get_state()
            def pick(dropout=0.):
                return batch(reader, run.inputs, [0], "cpu", rng, dropout)["context"].shape[1]
            selected = [pick() for _ in range(24)]
            self.assertEqual(len(set(selected)), 3)
            rng.set_state(saved)
            self.assertEqual([pick() for _ in range(24)], selected)
            self.assertNotIn(pick(1.), selected)
            with run.stage("train"):
                train(run)
