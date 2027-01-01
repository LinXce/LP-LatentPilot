"""Dense Kronecker reference, model integration and checkpoint isolation."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.components.adapters.lokr import LOKR, factor_shapes
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json
from lp_trainer.methods.lokr import LoKrLinear
from lp_trainer.run import prepare, reopen
from tests.fixtures import tiny_pipeline


class KroneckerTests(unittest.TestCase):
    def test_full_and_factorized_output_and_gradients(self):
        torch.manual_seed(715)
        for rank, alpha in ((0, 0), (2, 3.5), (2, 0)):
            with self.subTest(rank=rank, alpha=alpha):
                base = nn.Linear(12, 18, bias=False)
                opts = dict(rank=rank, alpha=alpha, factor=3, dropout=0.0)
                unit = LoKrLinear(base, opts, "cpu")
                x = torch.randn(2, 3, 12, requires_grad=True)
                self.assertTrue(torch.equal(unit(x), base(x)))
                with torch.no_grad():
                    (unit.lokr_w2_a if rank else unit.lokr_w2).normal_(std=0.15)
                right = unit.lokr_w2_a @ unit.lokr_w2_b if rank else unit.lokr_w2
                dense = torch.kron(unit.lokr_w1, right)
                expected = base(x) + F.linear(x, dense) * (alpha / rank if alpha else 1.)
                actual = unit(x)
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                grad = torch.randn_like(actual)
                params = [x, *[p for p in unit.parameters() if p.requires_grad]]
                for a, b in zip(torch.autograd.grad(actual, params, grad),
                                torch.autograd.grad(expected, params, grad), strict=True):
                    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
                self.assertFalse(base.weight.requires_grad)
                self.assertIsNone(base.weight.grad)

    def test_layout_limits_and_default_selection(self):
        self.assertEqual(factor_shapes(3072, 16384, {"rank": 16, "factor": 0}),
                         {"lokr_w1": (8, 8), "lokr_w2_a": (2048, 16), "lokr_w2_b": (16, 384)})
        self.assertEqual(factor_shapes(32, 32, {"rank": 16, "factor": 0})["lokr_w1"], (2, 2))
        for rank, factor, alpha in ((0, 8, 1), (4, 1, 0), (4, 7, 0), (8, 8, 0), (4, 0, 1e-13)):
            with self.subTest(rank=rank, factor=factor), self.assertRaisesRegex(UserError, "lokr"):
                LOKR.check_layout(dict(rank=rank, factor=factor, alpha=alpha), {"head": (32, 64)}, None)
        for model in ("moss_image_base", "moss_image_sft"):
            fields = config.schema(model, "lokr")["fields"]
            self.assertEqual(fields["output.name"]["default"], "lokr")
            self.assertIn("lokr.blocks", fields)
            self.assertNotIn("lora.rank", fields)
            self.assertEqual(config.schema(model)["adapter"], "lora")


class LoKrEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name).resolve()
        cls.original = tiny_pipeline(cls.root)
        cls.cfg = cls.root / "lokr.toml"
        raw = cls.original.read_text(encoding="utf8").replace(
            "[lora]\nrank = 4\nalpha = 4",
            '[components]\nadapter = "lokr"\n[lokr]\nrank = 2\nalpha = 4\nfactor = 4\ndropout = 0.2'
        ).replace("save_every = 2", "save_every = 2\nema_window = 0.5")
        cls.cfg.write_text(raw, encoding="utf8")

    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        self.enterContext(redirect_stdout(io.StringIO()))

    def fit(self, cfg):
        run = prepare(cfg)
        run = reopen(cfg, run.directory, run.run_id)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        return run.directory

    def test_resume_init_ema_and_cross_algorithm_rejection(self):
        for rank in (0, 2):
            cfg = config.load(self.cfg)
            if not rank:
                cfg["lokr"].update(rank=0, alpha=0.0)
            first = self.fit(cfg)
            saved = first / "checkpoints/step_00000002"
            second = self.fit({**cfg, "resume": {"state": str(saved), "weights": ""}})
            self.assertEqual(read_json(second / "training.started")["start_step"], 2)
            for name in ("same", "same-ema"):
                path = Path("exports") / (name + ".safetensors")
                a, b = load_file(first / path), load_file(second / path)
                self.assertEqual(a.keys(), b.keys())
                self.assertEqual(len(a), (4 if rank else 3) * 12)
                self.assertTrue(all(torch.equal(v, b[k]) for k, v in a.items()))
                with safe_open(second / path, framework="pt") as f:
                    self.assertEqual(f.metadata()["adapter"], "lokr")
            weight = first / "exports/same.safetensors"
            warm = self.fit({**cfg, "resume": {"state": "", "weights": str(weight)}})
            self.assertEqual(read_json(warm / "training.started")["start_step"], 0)
            for field, source in (("state", saved), ("weights", weight)):
                wrong = config.load(self.original)
                wrong["resume"][field] = str(source)
                with patch("lp_trainer.models.inputs.describe", side_effect=AssertionError("model")), \
                        self.assertRaisesRegex(UserError, "adapter|算法"):
                    prepare(wrong)

    def test_bad_weights_never_create_a_run(self):
        cfg = config.load(self.cfg)
        first = self.fit(cfg)
        dest = self.root / "wrong.safetensors"
        cfg["resume"]["weights"] = str(dest)
        before = set(first.parent.iterdir())
        for suffix, value in (("lokr_w1", torch.empty(1)), ("alpha", torch.tensor(2.0))):
            tensors = load_file(first / "exports/same.safetensors")
            tensors["layers.0.proj.q." + suffix] = value
            save_file(tensors, dest)
            with self.assertRaisesRegex(UserError, "resume.weights"):
                prepare(cfg)
        self.assertEqual(set(first.parent.iterdir()), before)
