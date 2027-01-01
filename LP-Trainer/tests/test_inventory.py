"""Model file checks must cover the same paths in dry, sequential and parallel modes."""

import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lp_trainer.files import UserError, sha256
from lp_trainer.models import scope
from lp_trainer.models.inventory import inventory


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.paths = [self.root / name for name in ("second", "first", "third")]
        for path in self.paths:
            path.write_bytes(path.name.encode())
        self.plan = SimpleNamespace(sources={"transformer": self.paths[:2], "vae": self.paths[2:]}, pinned={})
        self.progress = []
        self.enterContext(patch("lp_trainer.models.inventory._LARGE", 1))
        self.enterContext(patch.dict(os.environ, LP_PARALLEL_VERIFY="1"))

    def verify(self, *, full=True, inspect=lambda name, paths: {}):
        caller = threading.get_ident()

        def emit(kind, **fields):
            self.assertEqual(threading.get_ident(), caller)
            self.assertEqual(kind, "model_verified")
            self.progress.append(fields)

        return inventory(self.plan, full, emit, inspect)

    def test_parallel_is_bounded_scoped_and_stable_for_exported_identity(self):
        threads = set()
        first_two = threading.Barrier(2, timeout=5)

        def read(path):
            self.assertTrue(scope.scoped())
            self.assertTrue(scope.allowed(path))
            threads.add(threading.get_ident())
            if path in self.paths[:2]:
                first_two.wait()
            return sha256(path)

        with scope.limited_to([self.root]), patch("lp_trainer.models.inventory.sha256", side_effect=read):
            parallel = self.verify()
        self.assertEqual(len(threads), 2)
        progress, self.progress = self.progress, []
        with patch.dict(os.environ, LP_PARALLEL_VERIFY="0"):
            self.assertEqual(self.verify(), parallel)
        self.assertEqual(progress, self.progress)
        self.assertEqual([r["file"] for r in progress], [p.name for p in self.paths])
        self.assertEqual(progress[-1]["bytes"], progress[-1]["total"])

    def test_no_content_reads_for_dry_or_rejected_headers(self):
        def invalid(*args):
            raise UserError("header mismatch")

        with patch("lp_trainer.models.inventory.sha256", side_effect=AssertionError):
            self.assertNotIn("digest", self.verify(full=False)["vae"])
            with self.assertRaisesRegex(UserError, "header mismatch"):
                self.verify(inspect=invalid)
        self.assertFalse(self.progress)

    def test_stamps_cover_the_entire_group_and_cannot_replace_a_pin(self):
        def mutate(name, paths):
            if name == "vae":
                self.paths[0].write_bytes(b"changed during inspection")
            return {}

        with self.assertRaisesRegex(UserError, "校验期间模型文件发生变化"):
            self.verify(inspect=mutate)
        p = self.paths[1]
        self.plan.pinned[p] = {"size": p.stat().st_size, "sha256": sha256(self.paths[2])}
        with self.assertRaisesRegex(UserError, "固定版本校验不符"):
            self.verify()
        self.plan.pinned[p]["size"] += 1
        with self.assertRaisesRegex(UserError, "大小与固定版本不符"):
            self.verify(full=False)
