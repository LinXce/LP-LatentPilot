"""Independent transformation, gradient, and adapter lifecycle checks."""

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
from lp_trainer.components.adapters.structured import BUTTERFLY, HADA, LOHA, OFT, butterfly_shape
from lp_trainer.components.registry import REGISTRY
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json
from lp_trainer.methods.boft import BOFTLinear
from lp_trainer.methods.loha import hadamard
from lp_trainer.methods.sample_projection import SampleProjection
from lp_trainer.recovery import recover_exports
from lp_trainer.run import prepare, reopen
from lp_trainer.sample_weights import inspect_local
from lp_trainer.weight_tools import inspect_adapter
from tests.fixtures import DIT, tiny_pipeline


def merged(weight, blocks, cap=0., strength=1.):
    """Reference on frozen weight rows, independent of the activation path."""
    _, groups, width, _ = blocks.shape
    skew = blocks - blocks.transpose(-1, -2)
    if cap:
        skew = skew * (cap / (skew.norm() + 1e-8)).clamp_max(1.)
    eye = torch.eye(width, dtype=blocks.dtype, device=blocks.device)
    rotations = (eye + skew) @ torch.linalg.inv(eye - skew)
    original = weight
    for i, r in enumerate(rotations):
        span = width // 2 * 2**i
        order = torch.arange(weight.size(0), device=weight.device).reshape(-1, 2, span).transpose(1, 2).reshape(-1)
        result = ((strength * r + (1 - strength) * eye) @ weight[order].reshape(groups, width, -1))
        weight = result.flatten(0, 1)[order.argsort()]
    return original + strength * (weight - original)


class StructuredMath(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(875)

    def compare_gradients(self, y, reference, params):
        torch.testing.assert_close(y, reference, atol=1e-9, rtol=1e-9)
        dy = torch.randn_like(y)
        for actual, expected in zip(torch.autograd.grad(y, params, dy),
                                    torch.autograd.grad(reference, params, dy), strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)

    def test_hadamard_pair_and_multi_tile_backward(self):
        for rank in (2, 8, 17, 32):
            with self.subTest(rank=rank), patch("lp_trainer.methods.loha._TILE_ELEMENTS", 48 * 7):
                a, b, c, d = [torch.randn(*shape, requires_grad=True, dtype=torch.float64)
                              for shape in [(32, rank), (rank, 48)] * 2]
                x = torch.randn(3, 48, 5, requires_grad=True, dtype=torch.float64).transpose(1, 2)
                expected = F.linear(x, (a @ b) * (c @ d))
                self.compare_gradients(hadamard(x, a, b, c, d), expected, (x, a, b, c, d))

    def test_butterfly_matches_dense_rows_with_bias_and_constraints(self):
        for rows, width, stages, cap in ((64, 8, 3, 0.), (20, 2, 2, .1), (48, 6, 4, .4)):
            base = nn.Linear(16, rows, dtype=torch.float64)
            opts = dict(block_size=width, stages=stages, constraint=cap)
            layer = BOFTLinear(base, opts, "cpu").double()
            x = torch.randn(3, 5, 16, requires_grad=True, dtype=torch.float64)
            self.assertTrue(torch.equal(layer(x), base(x)))
            with torch.no_grad():
                layer.oft_blocks.normal_(std=.04)
            for strength in (1., .5, -.5):
                with self.subTest(width=width, strength=strength):
                    layer.scale = strength
                    blocks = layer.oft_blocks.view(stages, -1, width, width)
                    w = merged(base.weight, blocks, cap, strength)
                    if strength == 1.:
                        torch.testing.assert_close(w.T @ w, base.weight.T @ base.weight)
                    self.compare_gradients(layer(x), F.linear(x, w, base.bias), (x, layer.oft_blocks))

    def test_layout_constraints(self):
        self.assertEqual(butterfly_shape(3072), (3, 384, 8, 8))
        self.assertEqual(butterfly_shape(24, 0, 3), (3, 12, 2, 2))
        for args in ((64, 3, 0), (33, 0, 1), (64, 4, 6), (80, 80, 0), (64, 0, 17)):
            with self.subTest(args=args), self.assertRaisesRegex(UserError, "boft"):
                butterfly_shape(*args)
        with self.assertRaisesRegex(UserError, "loha.rank"):
            LOHA.check_layout(dict(rank=33, alpha=1.), {"a": (32, 256)}, None)
        with self.assertRaisesRegex(UserError, "boft.constraint"):
            BUTTERFLY.validate_options(dict(block_size=0, constraint=1e-9), set())


class StructuredTraining(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = tiny_pipeline(self.root)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def fit(self, cfg):
        run = prepare(cfg)
        run = reopen(cfg, run.directory, run.run_id)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        return run.directory

    def test_update_resume_initialize_recover_and_sample(self):
        for method, storage in (("loha", "fp16"), ("boft", "bf16")):
            with self.subTest(method=method):
                self.round_trip(method, storage)

    def round_trip(self, method, storage):
        raw = self.source.read_text(encoding="utf8").replace(
            "[lora]\nrank = 4\nalpha = 4", f'[components]\nadapter = "{method}"\n[{method}]')
        cfgfile = self.root / f"{method}.toml"
        cfgfile.write_text(raw.replace("save_every = 2", 'save_every = 2\nema_window = 0.5\noptimizer = "muon"')
                          .replace('[runtime]', f'[runtime]\nbase_storage = "{storage}"'), encoding="utf8")
        cfg = config.load(cfgfile)
        first = self.fit(cfg)
        checkpoint = first / "checkpoints/step_00000002"
        resumed = self.fit({**cfg, "resume": {"weights": "", "state": str(checkpoint)}})
        self.assertEqual(read_json(resumed / "training.started")["start_step"], 2)
        base = REGISTRY.models["moss_image_base"]
        for stem in ("same", "same-ema"):
            path = Path("exports") / (stem + ".safetensors")
            original, restored = load_file(first / path), load_file(resumed / path)
            self.assertEqual(original.keys(), restored.keys())
            for key, value in original.items():
                self.assertTrue(torch.equal(value, restored[key]), key)
        weight = first / "exports/same.safetensors"
        warm = self.fit({**cfg, "resume": {"weights": str(weight), "state": ""}})
        self.assertEqual(read_json(warm / "training.started")["start_step"], 0)
        dest = self.root / ("recover-" + method)
        recovered = recover_exports(checkpoint, dest)
        self.assertEqual(len(recovered["exports"]), 2)
        for filename in recovered["exports"]:
            a, b = load_file(dest / filename), load_file(first / filename)
            self.assertEqual(a.keys(), b.keys())
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        checked = inspect_local(weight, base, DIT)
        self.assertEqual(checked.report["adapter"], method)
        self.assertEqual(len(checked.projections), 12)
        name = "layers.0.proj.q"
        layer = checked.projections[name]
        values = load_file(weight)
        w = nn.Linear(32, 32, bias=False)
        x = torch.randn(2, 5, 32)
        with safe_open(weight, framework="pt") as reader:
            sample = SampleProjection(w, layer, reader.metadata(), reader, "cpu", torch.float32)
        for strength in (1., .5, 0., -.5):
            sample.strength = strength
            if method == "boft":
                blocks = values[name + "." + OFT].float()
                self.assertEqual(tuple(blocks.shape), butterfly_shape(32))
                effective = merged(w.weight, blocks, layer.alpha, strength)
            else:
                a, b, c, d = (values[name + "." + key].float() for key in HADA)
                effective = w.weight + (a @ b) * (c @ d) * (layer.alpha / layer.rank * strength)
            if strength:
                self.assertFalse(torch.equal(effective, w.weight))
            torch.testing.assert_close(sample(x), F.linear(x, effective), atol=2e-6, rtol=1e-5)
        damaged = self.root / (method + "-bad.safetensors")
        key = name + "." + (OFT if method == "boft" else HADA[0])
        values[key] = values[key].flatten()
        save_file(values, damaged)
        self.assertTrue(inspect_adapter(damaged, base.id, transformer=DIT).report["errors"])
        with self.assertRaises(UserError):
            prepare({**cfg, "resume": {"weights": str(damaged), "state": ""}})
