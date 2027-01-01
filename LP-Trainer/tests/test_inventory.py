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
from lp_trainer.models.inventory import LiveVerification, inventory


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

    def test_live_checks_count_chunks_once_across_parallel_files_and_preserve_digests(self):
        for i, path in enumerate(self.paths[:2]):
            path.write_bytes(bytes([17 + i]) * (3 * 2**20 + i))
        expected = self.verify()
        total = sum(p.stat().st_size for p in self.paths)
        for parallel in ("0", "1"):
            updates = []
            progress = LiveVerification(lambda event, sink=updates, **data: sink.append((event, data)))
            with (patch.dict(os.environ, LP_PARALLEL_VERIFY=parallel),
                  patch("lp_trainer.models.inventory.monotonic", side_effect=range(100))):
                parts = inventory(self.plan, True, progress, lambda *args: {})
            self.assertEqual(expected, parts)
            self.assertEqual(progress.read, total)
            self.assertTrue(all(data["total"] == total for _, data in updates))
            self.assertTrue(all(event == "model_reading" for event, _ in updates[:-1]))
            self.assertEqual(updates[-1][0], "model_verified")
            amounts = [data["bytes"] for _, data in updates]
            self.assertEqual(amounts, sorted(set(amounts)))
            self.assertLess(amounts[0], self.paths[0].stat().st_size)
            self.assertGreater(len(amounts), len(self.paths))
            self.assertEqual(amounts[-1], total)

    def test_live_checks_throttle_and_never_confirm_rejected_pins(self):
        updates = []
        self.paths[0].write_bytes(b"x" * (3 * 2**20))
        self.plan.pinned[self.paths[0]] = {"size": self.paths[0].stat().st_size, "sha256": "0" * 64}
        progress = LiveVerification(lambda event, **data: updates.append((event, data)))
        with patch("lp_trainer.models.inventory.monotonic", return_value=1):
            inventory(self.plan, False, progress, lambda *args: {})
            self.assertFalse(updates)
            with self.assertRaisesRegex(UserError, "固定版本校验不符"):
                inventory(self.plan, True, progress, lambda *args: {})
        self.assertEqual([event for event, _ in updates], ["model_reading"])
        self.assertLess(updates[0][1]["bytes"], updates[0][1]["total"])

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
