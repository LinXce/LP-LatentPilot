"""Acceptance tools must reject ambiguous and incomplete results."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from PIL import Image

from lp_trainer.files import UserError, sha256
from tools.compare_traces import compare
from tools.make_validation_set import SPEED_LENGTHS, build, build_speed


class ValidationToolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_fixture_is_reproducible_and_refuses_reuse(self):
        a, b = self.root / "A", self.root / "B"
        for folder in (a, b):
            build(folder)
            for group, n in (("text", 8), ("layout", 7), ("single", 1)):
                self.assertEqual(len(list((folder / group).glob("*.png"))), n)
        for p in a.rglob("*"):
            if p.is_file():
                self.assertEqual(sha256(p), sha256(b / p.relative_to(a)))
        with self.assertRaises(FileExistsError):
            build(a)

    def test_speed_workload_has_the_reference_buckets_and_uses_a_new_directory(self):
        path = self.root / "grids"
        build_speed(path)
        self.assertEqual(len(SPEED_LENGTHS), 76)
        sizes = Counter()
        for i, length in enumerate(SPEED_LENGTHS):
            with Image.open(path / f"sample-{i:03d}.png") as image:
                sizes[image.size] += 1
            text = (path / f"sample-{i:03d}.txt").read_text(encoding="utf8")
            self.assertEqual(len(text.split()) + 11 + len(str(i)), length)
        self.assertEqual(sizes, {(832, 1216): 63, (1024, 1024): 10, (672, 1568): 2, (1216, 832): 1})
        with self.assertRaises(FileExistsError):
            build_speed(path)

    def test_comparison_flags_invalid_data_gaps_and_first_difference(self):
        a, b, c = (self.root / k for k in "ABC")
        hashes = dict.fromkeys(("rng_in", "rng_out", "optimizer", "parameters"), "a" * 64)
        first = {**hashes, "loss": 0.5, "lr": 0.1, "grad_norm": 0.01, "step": 1, "batches": [[0], [1]]}
        second = {**first, "step": 2}

        def write(path, *rows):
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")

        write(a, first, second)
        write(b, first)
        write(c, second)
        self.assertEqual(compare(a, [b, c])["changed"], 0)
        self.assertEqual(compare(a, [b])["changed"], 1)
        write(c, {**second, "optimizer": "0" * 64})
        self.assertEqual(compare(a, [b, c])["first_difference"], {"step": 2, "fields": ["optimizer"]})
        for case in ({"step": 3}, {"rng_in": "wrong"}, {"grad_norm": float("inf")}, {"batches": [[]]}):
            write(c, {**second, **case})
            with self.subTest(case), self.assertRaises(UserError):
                compare(a, [b, c])
