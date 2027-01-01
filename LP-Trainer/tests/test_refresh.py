"""A failed refresh must not mix configuration and inputs or poison shared data."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from lp_trainer import config
from lp_trainer.cache import Reader, encode
from lp_trainer.data.samples import read_pixels, scan
from lp_trainer.files import UserError, file_stamp, read_json, sha256, unchanged, write_json
from lp_trainer.run import prepare, reopen
from tests.fixtures import tiny_pipeline


class RefreshTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cfg = config.load(tiny_pipeline(self.root))
        self.cfg["runtime"]["cache_dir"] = str(self.root / "cache")
        self.run = prepare(self.cfg)
        self.directory = self.run.directory

    def opened(self, refresh=True):
        return reopen(self.cfg, self.directory, self.run.run_id, refresh=refresh)

    def change(self):
        (self.root / "data/0.txt").write_text("changed", encoding="utf8")

    def test_refresh_rollback_on_disk_full_and_obsolete_handle(self):
        files = [self.directory / name for name in ("resolved.json", "inputs.json")]
        before = [sha256(f) for f in files]
        self.change()

        def fault(path, *args, **kwargs):
            if path.name == "resolved.json":
                raise OSError("disk full")
            write_json(path, *args, **kwargs)

        with patch("lp_trainer.snapshots.write_json", side_effect=fault), self.assertRaisesRegex(OSError, "disk full"):
            self.opened()
        self.assertEqual(before, [sha256(f) for f in files])
        self.assertEqual(self.opened(False).inputs["digest"], self.run.inputs["digest"])
        refreshed = self.opened()
        self.assertEqual(refreshed.inputs["samples"][0]["prompt"], "changed")
        with self.assertRaisesRegex(UserError, "刷新"), self.run.stage("cache-text"):
            self.fail("old handle used new inputs")
        with refreshed.stage("cache-text"):
            self.assertEqual(encode(refreshed, "text"), 0)

    def test_recover_interrupted_refresh_only_by_explicit_request(self):
        self.change()

        def crash(path, *args, **kwargs):
            if path.name == "resolved.json":
                raise KeyboardInterrupt
            write_json(path, *args, **kwargs)

        with patch("lp_trainer.snapshots.write_json", side_effect=crash), self.assertRaises(KeyboardInterrupt):
            self.opened()
        with self.assertRaisesRegex(UserError, "刷新"):
            self.opened(False)
        current = self.opened()
        self.assertEqual(current.inputs["samples"][0]["prompt"], "changed")
        self.assertEqual(current.inputs, self.opened(False).inputs)
        self.assertFalse((self.directory / ".inputs.before-refresh.json").exists())

    def test_image_replaced_after_stage_entry_does_not_publish_shared_cache(self):
        first = self.run.inputs["samples"][0]
        with self.run.stage("cache-latents"):
            Image.new("RGB", (64, 64), "orange").save(self.root / "data/0.png")
            with self.assertRaisesRegex(UserError, "图片内容"):
                read_pixels(first)
            with self.assertRaisesRegex(UserError, "图片内容"):
                encode(self.run, "latents")
        for root in (self.directory, self.root):
            self.assertFalse((root / "cache/latents" / (first["latents"] + ".safetensors")).exists())

    def test_bad_sidecar_and_component_replacement_are_not_silently_accepted(self):
        for kind in ("latents", "text"):
            with self.run.stage("cache-" + kind):
                self.assertEqual(encode(self.run, kind), 0)
        path = next((self.directory / "cache/text").glob("*.safetensors")).with_suffix(".json")
        meta = read_json(path)
        for field, wrong in (("shape", [1, 1]), ("dtype", "torch.float32")):
            write_json(path, {**meta, field: wrong})
            with self.subTest(field), self.assertRaisesRegex(UserError, "缓存无效"):
                Reader(self.run)
            with self.run.stage("cache-text"):
                self.assertEqual(encode(self.run, "text"), 0)
            self.assertEqual(read_json(path), meta)
        record = read_json(self.directory / "resolved.json")
        record["components"]["vae"]["files"][0]["path"] = str(self.root / "model")
        write_json(self.directory / "resolved.json", record)
        with self.assertRaisesRegex(UserError, "模型文件清单"):
            self.opened(False)

    def test_tag_table_swap_during_prepare_is_rejected_before_reservation(self):
        csv = self.root / "tags.csv"
        csv.write_text("name,category\nred,0\n", encoding="utf8")
        self.cfg["data"].update(caption_format="layout_json", tag_csv=str(csv))
        before = set(self.directory.parent.iterdir())

        def replace_table(*args, **kwargs):
            samples = scan(*args, **kwargs)
            csv.write_text("name,category\nred,1\n", encoding="utf8")
            return samples

        with (patch("lp_trainer.validation.scan", side_effect=replace_table),
              self.assertRaisesRegex(UserError, "分类表")):
            prepare(self.cfg)
        self.assertEqual(before, set(self.directory.parent.iterdir()))

    def test_refresh_rechecks_epoch_plan_and_leaves_committed_pair_on_rejection(self):
        cfg = self.cfg
        cfg["training"].update(max_epochs=1, warmup_steps=2)
        task = prepare(cfg)
        path = task.directory / "inputs.json"
        old = sha256(path)
        (self.root / "data/1.png").rename(self.root / "data/1.off")
        with self.assertRaisesRegex(UserError, "预热步数"):
            reopen(cfg, task.directory, task.run_id, refresh=True)
        self.assertEqual(old, sha256(path))

    def test_refresh_cannot_create_files_in_unprepared_directory(self):
        folder = self.root / "empty"
        folder.mkdir()
        with self.assertRaisesRegex(UserError, "任务目录"):
            reopen(self.cfg, folder, "unknown", refresh=True)
        self.assertFalse(list(folder.iterdir()))

    def test_model_replacement_with_preserved_size_and_mtime_is_detected(self):
        path = self.root / "large.safetensors"
        path.write_bytes(b"A" * (5 * 2**20))
        stat = path.stat()
        entry = {"path": str(path), **file_stamp(stat), "sha256": sha256(path)}
        parts = {"large": {"files": [entry]}}
        with patch("lp_trainer.files.sha256", side_effect=AssertionError("redundant full hash")):
            unchanged(parts)
            other = self.root / "new.safetensors"
            other.write_bytes(b"B" * stat.st_size)
            os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            os.replace(other, path)
            self.assertEqual(path.stat().st_mtime_ns, stat.st_mtime_ns)
            with self.assertRaisesRegex(UserError, "模型文件发生变化"):
                unchanged(parts)

    def test_in_place_config_change_with_identical_timestamp_is_detected(self):
        path = self.root / "model/transformer/config.json"
        initial = path.read_bytes()
        stat = path.stat()
        path.write_bytes(initial.replace(b'"dim": 32', b'"dim": 64'))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertNotEqual(path.read_bytes(), initial)
        self.assertEqual(path.stat().st_size, stat.st_size)
        with self.assertRaisesRegex(UserError, "模型文件发生变化"), self.run.stage("cache-text"):
            self.fail("changed model configuration reached the encoder")
