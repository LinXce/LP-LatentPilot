"""Isolated first-run discovery never grants anything until the user's explicit selection."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_trainer.files import UserError, exclusive_lock, read_json

try:
    from lp_service import onboarding, paths
    from lp_service.library_content import inspect
    from lp_service.resources import Roots
    from lp_service.store import Store
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


class Discovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .fixtures import tiny_pipeline

        cls.source = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        tiny_pipeline(cls.source)
        cls.model = cls.source / "model"

    def setUp(self):
        self.project = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.home = self.project / "user"
        (self.project / "LP-Canvas").mkdir()
        trainer = self.project / "LP-Trainer"
        trainer.mkdir()
        (trainer / "pyproject.toml").touch()
        self.enterContext(patch.object(paths, "__file__", str(trainer / "src/lp_service/paths.py")))
        self.enterContext(patch("lp_trainer.models.transfer.urlopen", side_effect=AssertionError("network")))
        self.extra = self.project / "未选中的独立编码器"
        self.extra.mkdir()
        self.base = "moss_image_base"

    def scan(self):
        return {v["id"]: v for v in onboarding.scan(str(self.model), str(self.extra))["models"]}

    def test_discovery_no_grants_no_hashes_or_tensor_materialization(self):
        with patch("lp_trainer.models.inventory.sha256", side_effect=AssertionError("full hash")):
            data = self.scan()
        self.assertTrue(data[self.base]["proof"])
        self.assertTrue(data[self.base]["shared_weights"])
        self.assertNotIn("proof", data["krea2"])
        self.assertNotIn("proof", data["anima"])
        self.assertFalse(self.home.exists())
        self.assertFalse((self.model / ".lp-inventory-only").exists())
        proc = subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; from lp_service.onboarding import scan; "
             "assert scan(sys.argv[1])['models'][0]['proof']; assert 'torch' not in sys.modules",
             str(self.model)],
            timeout=40, check=False, capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_stale_or_empty_selection_makes_no_writes(self):
        model, encoder = str(self.model), str(self.extra)
        for selected in ({}, {"invented": "proof"}, {self.base: "changed"}, {self.base: None}):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                onboarding.register(model, encoder, selected)
        self.assertFalse(self.home.exists())
        with self.assertRaises(ValueError):
            onboarding.scan("")
        # A roots-only selection cannot grant tokenizers next to the selected folder.
        parent = self.project / "ComfyUI"
        (parent / "models").mkdir(parents=True)
        (parent / "comfy/text_encoders").mkdir(parents=True)
        self.assertIsNone(onboarding._folders(str(parent / "models"), "")[1])
        self.assertEqual(onboarding._folders(str(parent), "")[1], parent / "comfy/text_encoders")

    def test_grant_only_selected_reuse_and_busy(self):
        data = self.scan()
        chosen = {self.base: data[self.base]["proof"]}

        def submit():
            return onboarding.register(str(self.model), str(self.extra), chosen)["items"][0]

        self.assertTrue(submit()["created"])
        roots = Roots(self.home, existing=True)
        records = read_json(self.home / "resources.json")
        self.assertEqual([Path(r["path"]) for r in records.values() if r["role"] == "models"],
                         [self.model.resolve()])
        self.assertFalse(submit()["created"])
        with exclusive_lock(self.home / "service.lock"), self.assertRaises(UserError):
            submit()
        with Store(self.home).connection() as db:
            rows = db.execute("SELECT payload FROM library WHERE kind='model'").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertFalse(inspect(roots, "model", json.loads(rows[0]["payload"]))["missing"])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)
