"""NF4 storage, recomputation, staging and trainable adapter boundary."""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from lp_trainer.files import UserError
from lp_trainer.kernels.stats import Usage
from lp_trainer.models import nf4
from lp_trainer.models.frozen_reuse import Slot
from lp_trainer.models.projection_storage import nf4_bytes, report


class Storage(unittest.TestCase):
    def test_block_endpoints_padding_known_codes_and_input_gradient(self):
        levels = torch.tensor(nf4.normal_levels())
        self.assertEqual(levels[7].item(), 0)
        self.assertAlmostEqual(levels[1].item(), -.6961928, places=5)
        self.assertAlmostEqual(levels[14].item(), .7229568, places=5)
        weight = torch.cat((levels.repeat(4), torch.tensor([13., 0.]))).repeat(3, 1)
        weight[1].zero_()
        weight[2].mul_(2.)
        original = weight.clone()
        projection = nf4.load_projection(weight, "cpu", torch.float32)
        self.assertEqual(projection.weight[0, :3].tolist(), [1, 35, 69])
        self.assertEqual(projection.weight.nbytes + projection.block.nbytes, nf4_bytes(*weight.shape))
        self.assertTrue(torch.equal(weight, original))
        self.assertEqual(projection.in_features, 66)
        torch.testing.assert_close(projection.decoded_rows(slice(None), "cpu"), original)
        torch.testing.assert_close(projection.decoded_rows(1, "cpu"), original[1])
        x = torch.randn(4, 66, requires_grad=True)
        actual = projection(x)
        torch.testing.assert_close(actual, x @ original.T)
        dy = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0], dy @ original)
        self.assertEqual(list(projection.parameters()), [])
        with self.assertRaises(UserError):
            nf4.pack(torch.tensor([[float("nan")]]), "cpu")

    def test_packed_sources_unchanged_and_independent_session(self):
        profile = report(dict(projection_formats={"BF16": 4, "INT8": 1, "NVFP4": 1}),
                         dict(runtime={"base_storage": "nf4"}, training={"precision": "bf16"}))
        self.assertEqual(profile["loaded"], dict(NF4=4, INT8=1, NVFP4=1))
        layer = nf4.load_projection(torch.randn(2, 71), "cpu", torch.bfloat16)
        slot = Slot()
        with patch("lp_trainer.models.frozen_reuse._enough", return_value=True):
            slot.capture("x", {}, {"proj": layer})
            _, restored = slot.take("x", keep=False)
        other = restored["proj"]
        self.assertIsInstance(other, nf4.NF4Projection)
        self.assertTrue(torch.equal(other.decoded_rows(slice(None), "cpu"), layer.decoded_rows(slice(None), "cpu")))

    def test_tiny_offline_moss_forward_backward_export(self):
        from lp_trainer import config
        from lp_trainer.cache import encode
        from lp_trainer.core import train
        from lp_trainer.run import prepare
        from tests.fixtures import tiny_pipeline

        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            folder = Path(d).resolve()
            cfg = config.load(tiny_pipeline(folder))
            cfg["runtime"].update(base_storage="nf4", moss_residual_rotation=True)
            cfg["training"].update(moss_loss_by_noise=True, moss_clean_end="progress")
            run = prepare(cfg)
            for kind in ("latents", "text"):
                with run.stage("cache-" + kind):
                    self.assertEqual(encode(run, kind), 0)
            with run.stage("train"):
                train(run)
            self.assertTrue((run.directory / "exports/same.safetensors").is_file())

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "optional CUDA test")
    def test_gpu_decode_and_paged_backward(self):
        from lp_trainer.models.nf4_decode import enable
        from lp_trainer.models.paging import enable_prefetch

        device = torch.device("cuda", torch.cuda.current_device())
        layers = torch.nn.ModuleList([nf4.load_projection(
            torch.randn(128, 3072), "cpu", torch.bfloat16, scratch_device=device) for _ in range(2)])
        usage = Usage()
        warnings = []
        emit = lambda kind, **kw: warnings.append((kind, kw))
        self.assertTrue(enable(layers, device, emit, usage), warnings)
        self.assertTrue(enable_prefetch(layers, 2, device, emit, groups=[[layer] for layer in layers]), warnings)
        x = torch.randn(4, 3072, dtype=torch.bfloat16, device=device, requires_grad=True)
        for layer in layers:
            dense = layer.decoded_rows(slice(None), device).bfloat16()
            y = layer(x)
            self.assertTrue(torch.equal(y, torch.nn.functional.linear(x, dense)))
            dy = torch.randn_like(y)
            self.assertTrue(torch.equal(torch.autograd.grad(y, x, dy)[0], dy @ dense))
        self.assertEqual(usage.used, 4)
