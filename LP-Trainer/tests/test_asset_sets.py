"""Family assets must honor explicit choices, stable local sources and authorization."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_trainer.files import UserError
from lp_trainer.models.asset_sets import _selected, plan_assets, resolve_assets
from lp_trainer.models.scope import limited_to


class AssetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        env = patch.dict(os.environ, {
            "HF_HUB_CACHE": str(root / "hub"), "LP_TRAINER_MODELS": "",
            "HF_HUB_OFFLINE": "", "TRANSFORMERS_OFFLINE": "",
        })
        env.start()
        self.addCleanup(env.stop)
        self.vocab = {
            "tokenizer/q/vocab.json": ("qwen/vocab.json",),
            "tokenizer/q/merges.txt": ("qwen/merges.txt",),
            "tokenizer/t/tokenizer.json": ("t5/tokenizer.json",),
        }
        self.repo = {"id": "test/Family", "revision": "a"*40, "files": {}}
        for k in ("transformer/base.safetensors", *self.vocab):
            self.repo["files"][k] = {"size": len(k), "sha256": hashlib.sha256(k.encode()).hexdigest()}
        self.args = {"weights": {"transformer": ("base.safetensors", "base-*.safetensors")},
                     "tokenizers": self.vocab}
        self.model = {"offline": False, "root": str(root), "cache_dir": str(root / "cache")}

    def plan(self, **kwargs):
        return plan_assets({**self.model, **kwargs}, self.repo, **self.args)

    def put(self, name, content):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content.encode())
        return path

    def test_partial_tokenizer_fetches_only_absent_vocabulary_from_pinned_source(self):
        self.put("diffusion_models/base.safetensors", "local")
        self.put("qwen/vocab.json", "tokenizer/q/vocab.json")
        self.put("t5/tokenizer.json", "local")
        plan = self.plan()
        self.assertEqual(list(plan.missing), ["tokenizer/q/merges.txt"])
        self.assertFalse((self.root / "cache").exists())
        calls = []

        def fetch(repo, name, path, emit):
            calls.append(name)
            self.put(path, name)

        with patch("lp_trainer.models.discovery.download", side_effect=fetch):
            result = resolve_assets(plan, acquire=True, full=True, inspect=lambda *_: {})
        self.assertEqual(calls, ["tokenizer/q/merges.txt"])
        self.assertEqual(len(result["tokenizer"]["files"]), 3)
        self.assertEqual(self.plan().missing, {})

    def test_custom_partial_cannot_silently_mix_two_vocabularies(self):
        self.put("qwen/vocab.json", "custom")
        self.put("q/merges.txt", "tokenizer/q/merges.txt")
        with self.assertRaisesRegex(UserError, "分词器不完整"):
            self.plan()
        self.put("q/vocab.json", "custom")
        plan = self.plan()
        self.assertEqual(plan.sources["tokenizer"][0].parent, self.root / "q")

    def test_explicit_paths_ambiguity_and_incomplete_shards(self):
        first = self.put("diffusion_models/base-one.safetensors", "v")
        self.put("diffusion_models/base-two.safetensors", "v")
        with self.assertRaisesRegex(UserError, "多个"):
            self.plan()
        self.assertEqual(self.plan(transformer=str(first)).sources["transformer"], [first])
        with self.assertRaisesRegex(UserError, "不存在"):
            self.plan(transformer=str(first.with_name("lost.safetensors")))
        shard = self.put("shards/model-00001-of-00002.safetensors", "v")
        with self.assertRaisesRegex(UserError, "完整分片"):
            _selected(shard.parent, "transformer")
        second = self.put("shards/model-00002-of-00002.safetensors", "w")
        self.assertEqual(_selected(shard, "transformer"), [shard, second])
        index = self.put("shards/model.safetensors.index.json",
                         json.dumps({"weight_map": {"x": "missing.safetensors"}}))
        with self.assertRaisesRegex(UserError, "分片"):
            _selected(index, "transformer")

    def test_explicit_shard_index_cannot_read_an_unauthorized_file(self):
        other = self.put("outside/weight.safetensors", "outside")
        root = self.root / "model"
        root.mkdir()
        with limited_to([root]):
            with self.assertRaisesRegex(UserError, "未授权"):
                self.plan(transformer=str(other), root=str(root))

    def test_hub_pin_and_default_offline_guard(self):
        key = "tokenizer/q/vocab.json"
        pin = self.repo["files"][key]
        pin.update(repo_id="external/qwen", revision="4"*40, filename="vocab.json")
        hf = self.put("hub/models--external--qwen/snapshots/" + "4"*40 + "/vocab.json", key)
        plan = self.plan(offline=True)
        self.assertIn(hf, plan.pinned)
        self.assertNotIn(key, plan.missing)
        with patch("lp_trainer.models.discovery.download", side_effect=AssertionError("network")):
            with self.assertRaises(UserError):
                resolve_assets(plan, acquire=True, full=True, inspect=lambda *_: {})
            hf.write_bytes(b"x"*len(key))
            with self.assertRaisesRegex(UserError, "缓存与固定版本"):
                resolve_assets(self.plan(), acquire=True, full=True, inspect=lambda *_: {})
        with limited_to([self.root]):
            self.assertIn(key, self.plan().missing)
