"""Data-only inspection, cache locality and reproducing pre-dev6 batch order."""

import io
import json
import random
import shutil
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from lp_trainer import config
from lp_trainer.cache import Reader, encode
from lp_trainer.cli import main
from lp_trainer.data.samples import scan
from lp_trainer.files import UserError, read_json
from lp_trainer.identity import settings_digest
from lp_trainer.models.encoders import Captions
from lp_trainer.models.tokenizer import validate
from lp_trainer.plan import epoch_batches
from lp_trainer.run import prepare
from tests.fixtures import tiny_pipeline


def old_batches(samples, size, seed, epoch):
    rng = random.Random(seed + epoch)
    groups = defaultdict(list)
    for index, item in enumerate(samples):
        groups[tuple(item["bucket"])].extend([index] * item["repeats"])
    result = []
    for group in groups.values():
        if size > 1:
            rng.shuffle(group)
        result.extend(group[i:i + size] for i in range(0, len(group), size))
    rng.shuffle(result)
    return result


class CompactOrderTests(unittest.TestCase):
    def test_shuffle_tail_slices_and_cursor_match_previous_engine(self):
        samples = [{"bucket": [64, 64 + (i % 3) * 16], "repeats": i % 7 + 1} for i in range(32)]
        for size in (1, 2, 4, 16, 64):
            for epoch in (0, 1, 9):
                expected = old_batches(samples, size, 42, epoch)
                batches = epoch_batches(samples, size, 42, epoch)
                with self.subTest(size=size, epoch=epoch):
                    self.assertEqual(list(batches), expected)
                    self.assertEqual(batches[1:5], expected[1:5])
                    self.assertEqual(batches[-1], expected[-1])
                    self.assertEqual(batches[::-1], expected[::-1])


class PreparationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.path = tiny_pipeline(self.root)
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        self.enterContext(redirect_stdout(io.StringIO()))

    def command(self, name):
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(main([name, "--config", str(self.path)]), 0, stream.getvalue())
        return json.loads(stream.getvalue().splitlines()[-1].removeprefix("[LP_EVENT] "))

    def test_dataset_command_does_not_open_model_or_expose_captions(self):
        shutil.copyfile(self.root / "data/0.png", self.root / "data/1.png")
        self.path.write_text(self.path.read_text(encoding="utf8").replace(
            '[model]', '[model]\ntransformer="absent.safetensors"').replace(
            '[data]', '[data]\nflip=true\nrepeats=3'), encoding="utf8")
        with patch("lp_trainer.models.inputs.describe", side_effect=AssertionError("model")):
            event = self.command("dataset")
        self.assertEqual(event["examples"], 18)
        info = event["dataset"]
        self.assertEqual(info["image_files"], 3)
        self.assertEqual(info["duplicate_files"], 1)
        self.assertEqual(info["flipped_items"], 3)
        self.assertEqual(info["examples_per_subset"], [18])
        self.assertEqual(sum(b["examples"] for b in info["buckets"]), 18)
        self.assertNotIn("green", json.dumps(info))
        self.assertFalse((self.root / "runs").exists())

    def test_verify_reads_models_only_and_rejects_unknown_token_ids(self):
        shutil.move(self.root / "data", self.root / "unused")
        self.assertEqual(set(self.command("verify")["components"]),
                         {"transformer", "text_encoder", "vae", "tokenizer"})
        self.assertFalse((self.root / "runs").exists())
        tokenizer = self.root / "model/tokenizer"
        path = tokenizer / "tokenizer.json"
        settings = read_json(path)
        settings["model"]["vocab"]["BAD"] = 256
        path.write_text(json.dumps(settings), encoding="utf8")
        with self.assertRaisesRegex(UserError, "词表"):
            validate(tokenizer.iterdir(), vocab_size=256)
        self.assertEqual(main(["verify", "--config", str(self.path)]), 2)

    def test_invalid_layout_items_and_non_json_values(self):
        cfg = config.load(self.path)
        data = {**cfg["data"], "caption_format": "layout_json"}
        for body in ('{"summary":{},"items":["a"]}', '{"summary":{"bad":NaN}}'):
            (self.root / "data/0.txt").write_text(body, encoding="utf8")
            with self.assertRaisesRegex(UserError, "布局 JSON"):
                scan(data)

    def cached(self, amount):
        cfg = config.load(self.path)
        cfg["runtime"].update(ram_cache_mib=amount, cache_dir=str(self.root / "shared"))
        run = prepare(cfg)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        return run

    def test_only_missing_text_is_tokenized(self):
        self.cached(1)
        (self.root / "data/0.txt").write_text("new", encoding="utf8")
        calls = []
        original = Captions._tokenize

        def record(instance, sample):
            calls.append(sample["prompt"])
            return original(instance, sample)

        with patch.object(Captions, "_tokenize", record):
            run = self.cached(0)
        self.assertEqual(calls, ["new"])
        self.assertEqual(Reader(run).stats()["ram_cache_hits"], 0)

    def test_ram_cache_is_bounded_detects_mutations_and_detaches_values(self):
        run = self.cached(1)
        reader = Reader(run)
        first, second = run.inputs["samples"][:2]
        value = reader.tensor(first, "latents", "cpu")
        original = value.clone()
        value.zero_()
        self.assertTrue(torch.equal(reader.tensor(first, "latents", "cpu"), original))
        self.assertEqual(reader.stats()["ram_cache_hits"], 1)
        reader._limit = value.nbytes
        reader.tensor(second, "text", "cpu")
        self.assertLessEqual(reader._bytes, reader._limit)
        reader.tensor(first, "latents", "cpu")
        self.assertEqual(reader.stats()["cache_reads"], 3)
        file = reader.files[first["latents"]][0]
        file.write_bytes(b"changed")
        with self.assertRaisesRegex(UserError, "改变"):
            reader.tensor(first, "latents", "cpu")

    def test_cpu_image_cache_does_not_initialize_cuda_and_reports_only_actual_encoding(self):
        cfg = config.load(self.path)
        cfg["runtime"].update(device="cuda", vae_encode_cpu=True, low_vram=True)
        run = prepare(cfg)
        events = []
        run.emit = lambda kind, **kw: events.append((kind, kw))
        with patch.object(torch.cuda, "is_available", side_effect=AssertionError("unexpected CUDA access")):
            self.assertEqual(encode(run, "latents"), 0)
            self.assertEqual(events[-1][1]["encoding_device"], "cpu")
            self.assertNotIn("peak_allocated_mib", events[-1][1])
            self.assertEqual(run.cfg["runtime"]["device"], "cuda")
            self.assertEqual(encode(run, "latents"), 0)
            complete = events[-1][1]
            self.assertEqual(complete["hits"], complete["items"])
            self.assertIsNone(complete["encoding_device"])

    def test_partial_encoder_batch_rebuild_preserves_slots_and_values(self):
        from PIL import Image

        from lp_trainer.models.encoders import Images
        from lp_trainer.prefetch import Lookahead

        for i, name in enumerate(("fig", "sky"),3):
            Image.new("RGB",(64,64),(43*i,54,92)).save(self.root / f"data/{i}.png")
            (self.root / f"data/{i}.txt").write_text(name,encoding="utf8")
        cfg = config.load(self.path)
        cfg["runtime"].update(vae_batch_size=3,text_encoder_batch_size=3,prefetch_batches=2)
        cfg["training"].update(batch_size=3,dynamic_batch_size=True,max_batch_tokens=60)
        run = prepare(cfg)
        events = []
        run.emit = lambda kind, **kw: events.append((kind,kw))
        for kind in ("latents","text"):
            self.assertEqual(encode(run,kind),0)
        self.assertEqual(sum(k=="cache" and v["batch_size"]==3 for k,v in events),2)
        row = run.inputs["samples"][3]
        reader = Reader(run)
        originals = reader.load(row,"cpu")
        for kind in ("latents","text"):
            path = reader.files[row[kind]][0]
            path.unlink()
            events.clear()
            self.assertEqual(encode(run,kind),0)
            self.assertEqual([(v["batch_size"],v["encoded"]) for k,v in events if k=="cache"],[(3,1)])
        rebuilt = Reader(run)
        for a,b in zip(originals,rebuilt.load(row,"cpu"),strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        with patch.object(Images, "batch", side_effect=AssertionError("cache miss")):
            self.assertEqual(encode(run,"latents"),0)
        with Lookahead(rebuilt,run) as ahead:
            ahead.schedule([[3],[1],[0],[2]],0)
            for _,future in ahead.pending:
                future.result()
        self.assertEqual(rebuilt.stats()["prefetched"],4)
        self.assertLessEqual(rebuilt._peak_bytes,rebuilt._limit)

    def test_ram_cache_disabled_leaves_old_settings_digest_unchanged(self):
        run = self.cached(0)
        reader = Reader(run)
        sample = run.inputs["samples"][0]
        reader.tensor(sample, "text", "cpu")
        reader.tensor(sample, "text", "cpu")
        self.assertEqual(reader.stats(), {"cache_reads": 2, "ram_cache_hits": 0, "ram_cache_peak_bytes": 0})
        old = config.load(self.path)
        del old["runtime"]["ram_cache_mib"]
        self.assertEqual(settings_digest(old), settings_digest(run.cfg))
