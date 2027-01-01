import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lp_service.errors import Problem
from lp_service.resources import Roots
from lp_service.weight_copy import copy_weight
from lp_trainer.files import UserError, sha256


class WeightCopyTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.store = SimpleNamespace(closing=False)
        self.roots = Roots(root / "home", [])
        self.output = self.roots.home / "output"
        self.source = root / "source.safetensors"
        self.source.write_bytes(b"test verified copy")
        item = {"sha256": sha256(self.source), "bytes": self.source.stat().st_size}
        self.data = dict(destination=self.roots.reference(self.output, ["output"]), name="我的试用",
                         asset="verified", sha256=item["sha256"])
        self.enterContext(patch("lp_service.assets.source", return_value=("exports", item, self.source)))

    def send(self, **changes):
        return copy_weight(self.store, self.roots, "key", {**self.data, **changes})

    def test_only_explicit_fresh_paths_preserve_history(self):
        for changes in (dict(name="../escape"), dict(name="NUL"), dict(name=""), dict(destination="@missing"),
                        dict(destination=str(self.output)), dict(sha256="stale")):
            with self.assertRaises((Problem, UserError)):
                self.send(**changes)
        result = self.send()
        path = self.output / "我的试用.safetensors"
        self.assertEqual(Path(result["path"]), path)
        self.assertEqual(path.read_bytes(), self.source.read_bytes())
        with self.assertRaises(Problem):
            self.send()
        self.assertTrue(path.exists())
        for name in ("inputs.json", "resolved.json"):
            (self.output / name).touch()
        with self.assertRaises(Problem):
            self.send(name="history")

    def test_changed_source_leaves_no_partial_file(self):
        self.source.write_bytes(b"replaced during export")
        with self.assertRaises(Problem):
            self.send()
        self.assertFalse(list(self.output.glob("*.safetensors")))
        self.assertFalse(list(self.output.glob("*.partial")))
