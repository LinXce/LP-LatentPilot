"""The checkout entry and manager snapshots must work without any ML libraries."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lp_trainer.config import schema
from tools.manager_package import profile, signature, stage

ROOT = Path(__file__).resolve().parents[1]


class ManagerPackageTests(unittest.TestCase):
    def test_compact_schema_restores_all_model_profiles(self):
        contract = profile(ROOT)
        models = ("moss_image_base", "moss_image_sft", "anima", "krea2")
        adapters = ("lora", "lokr", "loha", "boft")
        self.assertCountEqual(
            [(v["base_model"], v["adapter"]) for v in contract["variants"]],
            [(model, adapter) for model in models for adapter in adapters],
        )
        self.assertTrue(contract["dependencies"]["torch"].endswith("+cu130"))
        for package in ("numpy", "safetensors", "pillow", "tokenizers", "transformers"):
            self.assertIn(package, contract["dependencies"])
        for combination in contract["variants"]:
            model, adapter = combination["base_model"], combination["adapter"]
            effective = {k: {**contract["fields"][k]} for k in combination["fields"]}
            for name, default in combination["defaults"].items():
                effective[name]["default"] = default
            effective.update(combination["overrides"])
            self.assertEqual(effective, schema(model, adapter)["fields"])

    def test_staging_is_exclusive_and_can_load_schemas_from_any_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            target = root / "LP 引擎"
            expected = stage(ROOT, target)
            self.assertEqual(expected, signature(ROOT))
            with self.assertRaises(ValueError):
                stage(ROOT, target)
            self.assertFalse(any((target / k).exists() for k in (".lp", ".git", ".venv", "local")))
            self.assertTrue((target / "docs/14-安装与迁移.md").is_file())
            self.assertFalse(any((target / k).exists() for k in (
                "ROADMAP.md", "experiments", "docs/04-验收方案.md", "docs/13-双项目开发与验收.md")))
            (root / "lp_trainer.py").write_text("raise RuntimeError", encoding="utf8")
            args = [sys.executable, "-I", "-B", "-S", str(target / "lp_engine.py"),
                    "schema", "--base-model", "moss_image_sft", "--adapter", "lokr"]
            output = subprocess.run(args, cwd=root, check=True, capture_output=True, timeout=30,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.assertEqual(json.loads(output.stdout), json.loads(json.dumps(schema("moss_image_sft", "lokr"))))
            help_text = subprocess.run([*args[:5], "--help"], cwd=root, check=True, capture_output=True,
                                       timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.assertIn(b"schema", help_text.stdout)
            self.assertNotIn(b"agent", help_text.stdout)
            self.assertNotIn(b"serve", help_text.stdout)
            entry = target / "src/lp_trainer/models/moss.py"
            entry.write_text("", encoding="utf8")
            self.assertNotEqual(expected, signature(target))
