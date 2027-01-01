"""No test needs an internet connection, the Hugging Face cache or real weights."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_trainer.config import load
from lp_trainer.files import UserError
from lp_trainer.models.discovery import CATALOG, plan_models
from lp_trainer.models.local_profiles import profile, split_tokenizer
from lp_trainer.models.transfer import download, matches


class Response(io.BytesIO):
    def __init__(self, data, status=200, interval=""):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": interval}


class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "cache"
        self.enterContext(patch.dict(os.environ, {
            "HF_HOME": str(self.root / "hf"), "HF_HUB_CACHE": "", "HUGGINGFACE_HUB_CACHE": "",
            "MODELSCOPE_CACHE": str(self.root / "modelscope"),
            "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "LP_TRAINER_MODELS": "",
        }))
        (self.root / "ds").mkdir()
        path = self.root / "cfg.toml"
        path.write_text('schema_version=1\n[model]\ncache_dir="cache"\n[data]\ndirectory="ds"')
        self.model = load(path)["model"]
        self.local = Path(self.model["root"])
        self.repo = CATALOG["base"]

    def fill(self, root, skip=None):
        for name in self.repo["files"]:
            if name == skip:
                continue
            file = root / name
            file.parent.mkdir(exist_ok=True, parents=True)
            body = {}
            if name.endswith(".index.json"):
                body["weight_map"] = {k: Path(k).name for k in self.repo["files"]
                                      if k.startswith(name.split("/")[0]) and k.endswith("safetensors")}
            file.write_text(json.dumps(body))

    @patch("lp_trainer.models.transfer.urlopen", side_effect=AssertionError("network"))
    def test_zero_requests_for_local_and_offline(self, http):
        p = plan_models(self.model)
        self.assertEqual(len(p.missing), 16)
        self.assertFalse(self.cache.exists())
        with self.assertRaisesRegex(UserError, "只读"):
            p.ensure(False, None)
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "offline"):
            with patch.dict(os.environ, {key: "1"}):
                with self.assertRaisesRegex(UserError, "严格离线"):
                    plan_models(dict(self.model, offline=key == "offline")).ensure(True, None)
        self.fill(self.local)
        p = plan_models(self.model)
        self.assertEqual(p.summary()["download_bytes"], 0)
        p.ensure(True, None)
        self.assertFalse(self.cache.exists())
        http.assert_not_called()

    def test_comfy_profile_and_tokenizer_require_match(self):
        import numpy as np
        from safetensors.numpy import save_file

        path = self.root / "dit.safetensors"
        save_file({"video_embedder.weight": np.zeros((3072, 128), np.float16)}, path)
        config = profile("transformer", [path])
        self.assertTrue(matches(config, self.repo["files"]["transformer/config.json"]))
        self.assertIsNone(profile("text_encoder", [path]))
        self.assertIsNone(profile("vae", [path]))
        folder = self.root / "comfy/text_encoders/qwen35_tokenizer"
        folder.mkdir(parents=True)
        known = {}
        for name in ("vocab.json", "merges.txt", "tokenizer_config.json"):
            value = name.encode()
            (folder / name).write_bytes(value)
            known[name] = hashlib.sha256(value).hexdigest()
        with patch("lp_trainer.models.local_profiles.COMFY_QWEN35", known):
            self.assertEqual(set(split_tokenizer([self.local], None)), set(folder.iterdir()))
            self.fill(self.local, skip="tokenizer/chat_template.jinja")
            plan = plan_models(self.model)
            self.assertFalse(plan.missing)
            self.assertEqual(set(plan.sources["tokenizer"]), set(folder.iterdir()))
            explicit = plan_models(dict(self.model, tokenizer=str(self.local / "tokenizer")))
            self.assertEqual(list(explicit.missing), ["tokenizer/chat_template.jinja"])
            (folder / "vocab.json").write_text("different")
            self.assertIsNone(split_tokenizer([self.local], None))

    def test_model_only_infers_sft_and_finds_siblings(self):
        base = self.root / "comfyui/models"
        self.fill(base / "MOSS-Image-Base")
        dit = base / "diffusion_models/mossImage_sft_qkv_pruned_int8c.safetensors"
        dit.parent.mkdir(parents=True)
        dit.touch()
        cfg = self.root / "model.toml"
        cfg.write_text(f'schema_version=1\n[model]\ntransformer="{dit.as_posix()}"')
        args = load(cfg, models_only=True)
        self.assertEqual(args["variant"], "sft")
        plan = plan_models(args["model"], args["variant"])
        self.assertFalse(plan.missing)
        self.assertEqual(plan.sources["transformer"][1], dit)
        with self.assertRaisesRegex(UserError, "data.directory"):
            load(cfg)

    @patch("lp_trainer.models.transfer.urlopen", side_effect=AssertionError("network"))
    def test_budget_and_disk_reject_before_network(self, http):
        plan = plan_models(dict(self.model, max_download_gib=.5))
        with self.assertRaisesRegex(UserError, "max_download_gib"):
            plan.ensure(True, None)
        plan = plan_models(self.model)
        with patch("lp_trainer.models.discovery.shutil.disk_usage") as usage:
            usage.return_value.free = 1
            with self.assertRaisesRegex(UserError, "空间不足"):
                plan.ensure(True, None)
        http.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_reuse_compatible_components_only(self):
        self.fill(self.local / "MOSS-Image-Base")
        p = plan_models(self.model, "sft")
        self.assertEqual(len([k for k in p.missing if k.endswith(".safetensors")]), 3)
        self.assertTrue(all(k.startswith("transformer/") for k in p.missing))
        folder = self.local / "diffusion_models"
        folder.mkdir()
        dit = folder / "mossImage_sft_qkv_pruned_int8c.safetensors"
        dit.touch()
        p = plan_models(self.model, "sft")
        self.assertFalse(p.missing)
        self.assertEqual(p.sources["transformer"][1:], [dit])
        with self.assertRaisesRegex(UserError, "variant"):
            plan_models(dict(self.model, transformer=str(dit)), "base")

    def test_intact_pipeline_keeps_its_vae_before_generic_comfy_files(self):
        root = self.local / "MOSS-Image-Base"
        self.fill(root)
        split = self.local / "vae/flux2-vae.safetensors"
        split.parent.mkdir()
        split.touch()
        default = plan_models(self.model)
        self.assertEqual(default.sources["vae"][1].parent, root / "vae")
        override = plan_models(dict(self.model, vae=str(split)))
        self.assertEqual(override.sources["vae"][1], split)

    def test_explicit_empty_component_does_not_select_another_directory(self):
        self.fill(self.local)
        empty = self.root / "empty"
        empty.mkdir()
        for name in ("transformer", "text_encoder", "vae", "tokenizer"):
            with self.subTest(name), self.assertRaisesRegex(UserError, f"model.{name}"):
                plan_models({**self.model, name: str(empty)})

    def test_plan_lists_provenance_and_keeps_complete_tokenizer_together(self):
        self.fill(self.local, "tokenizer/chat_template.jinja")
        other = self.root / "other"
        self.fill(other)
        plan = plan_models({**self.model, "search_dirs": [str(other)]})
        self.assertEqual({p.parent for p in plan.sources["tokenizer"]}, {other / "tokenizer"})
        self.assertEqual(set(plan.summary()["origins"]["tokenizer"]), {"local"})
        explicit = plan_models({**self.model, "tokenizer": str(self.local / "tokenizer")})
        self.assertEqual(explicit.summary()["origins"]["tokenizer"], ["explicit", "explicit", "pending"])
        self.assertFalse(self.cache.exists())

    def test_one_missing_shard_and_snapshot_reuse(self):
        key = "text_encoder/model-00003-of-00004.safetensors"
        self.fill(self.local, key)
        plan = plan_models(self.model)
        self.assertEqual(list(plan.missing), [key])
        self.assertEqual(plan.summary()["download_bytes"], self.repo["files"][key]["size"])
        snapshot = (self.root / "hf/hub/models--OpenMOSS-Team--MOSS-Image-Base/snapshots"
                    / self.repo["revision"] / key)
        snapshot.parent.mkdir(parents=True)
        snapshot.touch()
        plan = plan_models(self.model)
        self.assertFalse(plan.missing)
        self.assertIn(snapshot, plan.sources["text_encoder"])

    def test_extra_dirs_partial_config_and_cache(self):
        extra = self.root / "extra"
        name = "transformer/config.json"
        self.fill(extra, name)
        model = dict(self.model, search_dirs=[str(extra)])
        plan = plan_models(model)
        self.assertEqual(list(plan.missing), [name])
        body = b'{"a":1}'
        spec = {"size": len(body), "git": hashlib.sha1(b"blob 7\0" + body).hexdigest()}
        with patch.dict(self.repo["files"], {name: spec}):
            plan = plan_models(model)
            with patch("lp_trainer.models.transfer.urlopen", return_value=Response(body)) as http:
                plan.ensure(True, lambda *a, **kw: None)
                again = plan_models(model)
                self.assertEqual(again.summary()["download_bytes"], 0)
                again.ensure(True, None)
                self.assertEqual(http.call_count, 1)
                self.assertIn(self.repo["revision"], http.call_args.args[0].full_url)
                self.assertFalse((extra / name).exists())
                self.assertFalse((self.local / name).exists())

    def test_range_restart_and_corruption(self):
        raw = b"123456789"
        key = "tokenizer/chat_template.jinja"
        file = self.cache / "object" / "a.jinja"
        file.parent.mkdir(parents=True)
        partial = file.with_suffix(".jinja.part")
        spec = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        with patch.dict(self.repo["files"], {key: spec}):
            for response in (Response(raw[4:], 206, "bytes 4-8/9"), Response(raw)):
                partial.write_bytes(raw[:4])
                with patch("lp_trainer.models.transfer.urlopen", return_value=response) as http:
                    download(self.repo, key, file, lambda *a, **kw: None)
                    self.assertEqual(http.call_args.args[0].get_header("Range"), "bytes=4-")
                    self.assertTrue(matches(file, spec))
                    self.assertFalse(partial.exists())
                    file.unlink()
            with patch("lp_trainer.models.transfer.urlopen",
                       side_effect=lambda *a, **kw: Response(b"x" * len(raw))):
                with self.assertRaisesRegex(UserError, "校验"):
                    download(self.repo, key, file, lambda *a, **kw: None)
                self.assertFalse(file.exists())
            partial.write_bytes(raw[:4])
            with patch("lp_trainer.models.transfer.urlopen",
                       return_value=Response(raw[4:], 206, "bytes 3-8/9")):
                with self.assertRaisesRegex(UserError, "断点"):
                    download(self.repo, key, file, lambda *a, **kw: None)
            self.assertEqual(partial.read_bytes(), raw[:4])

    def test_nested_split_and_ambiguous_weights(self):
        self.fill(self.local / "MOSS-Image-Base")
        folder = self.local / "unet" / "MOSS"
        folder.mkdir(parents=True)
        file = folder / "mossImage_sft_qkv_pruned_int8c.safetensors"
        file.touch()
        p = plan_models(self.model, "sft")
        self.assertFalse(p.missing)
        self.assertEqual(p.sources["transformer"][1:], [file])
        other = folder.parent / "another" / file.name
        other.parent.mkdir()
        other.touch()
        with self.assertRaisesRegex(UserError, "model.transformer"):
            plan_models(self.model, "sft")
        p = plan_models(dict(self.model, transformer=str(file)), "sft")
        self.assertEqual(p.sources["transformer"][1:], [file])

    @patch("lp_trainer.models.transfer.urlopen", side_effect=AssertionError("network"))
    def test_corrupt_local_weight_identified_before_filling_a_missing_component(self, http):
        from lp_trainer.models.inputs import describe

        path = self.local / "transformer/broken.safetensors"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"not a valid header")
        (path.parent / "config.json").write_text("{}")
        with self.assertRaisesRegex(UserError, r"broken\.safetensors"):
            describe(self.model, full=True, acquire=True)
        self.assertFalse(self.cache.exists())
        http.assert_not_called()

    def test_pinned_shards_need_no_download_for_missing_index_or_config(self):
        self.fill(self.local)
        folder = self.local / "transformer"
        (folder / "config.json").unlink()
        next(folder.glob("*.index.json")).unlink()
        shards = list(folder.glob("*.safetensors"))
        fake = {f"transformer/{p.name}": {"size": p.stat().st_size, "sha256": "0" * 64}
                for p in shards}
        with patch.dict(self.repo["files"], fake):
            plan = plan_models(self.model)
            self.assertFalse(plan.missing)
            self.assertEqual(set(plan.sources["transformer"][1:]), set(shards))
            self.assertEqual(plan.sources["transformer"][0].name, "transformer.json")
            self.assertTrue(all(p in plan.pinned for p in shards))
            shards[0].unlink()
            next_plan = plan_models(self.model)
            self.assertIn("transformer/" + shards[0].name, next_plan.missing)

    @patch("lp_trainer.models.transfer.urlopen", side_effect=AssertionError("network"))
    def test_known_bad_shard_rejected_before_request(self, http):
        from lp_trainer.models.inputs import describe

        self.fill(self.local, "transformer/diffusion_pytorch_model-00003-of-00003.safetensors")
        with self.assertRaisesRegex(UserError, "分片大小"):
            describe(self.model, full=True, acquire=True)
        self.assertFalse(self.cache.exists())
        http.assert_not_called()
