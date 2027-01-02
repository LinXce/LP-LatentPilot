"""Exercise real storage, layout validation and backward without downloading weights."""

import os
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from lp_trainer.components.registry import REGISTRY
from lp_trainer.config import schema
from lp_trainer.files import UserError
from lp_trainer.models.moss_layout import SPLIT_SHAPE
from lp_trainer.models.projection_storage import STORAGE_MODES, after_loading
from lp_trainer.models.weights import assign


def defaults(base, method):
    cfg = {}
    for key, field in schema(base, method)["fields"].items():
        group, _, name = key.partition(".")
        cfg.setdefault(group, {})[name] = field["default"]
    return cfg


def projection(path, weight, dtype, device, storage):
    model = nn.Module()
    parent = model
    for name in path.split(".")[:-1]:
        parent.add_module(name, nn.Module())
        parent = parent.get_submodule(name)
    rows, cols = weight.shape
    parent.add_module(path.rsplit(".", 1)[-1], nn.Linear(cols, rows, bias=False))
    assign(model, {}, "transformer", dtype=dtype, device=device, storage=storage,
           items=[(path + ".weight", weight, 0, {})], quantize_if=lambda key: True)
    return model


class AdapterPrecisions(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.random.default_generator.manual_seed(831)
        torch.set_num_threads(1)

    def test_explicit_float_storage_and_encoded_sources(self):
        source = {"FP32": 2, "BF16": 3, "INT8 ConvRot": 1, "NVFP4": 2, "FP8 E5M2": 1}
        for fmt in ("fp16", "bf16"):
            loaded, converted, kept = after_loading(source, fmt, "BF16")
            self.assertEqual(loaded, {fmt.upper(): 5, "INT8 ConvRot": 1, "NVFP4": 2, "FP8 E5M2": 1})
            self.assertEqual((converted, kept), (0, 4))
        with self.assertRaisesRegex(UserError, "FP16"):
            projection("layers.0.proj.q", torch.full((32, 32), 1e6, dtype=torch.bfloat16),
                       torch.bfloat16, "cpu", "fp16")

    def test_cpu(self):
        self.matrix("cpu", torch.float32)

    def test_storage_budget_and_structured_replay(self):
        depth, dim, ffn_dim = SPLIT_SHAPE
        part = dict(config=dict(num_layers=depth, dim=dim, ffn_dim=ffn_dim, text_dim=4096,
                                latent_channels=128, num_heads=24, freq_dim=256))
        samples = [dict(bucket=[1024, 1024], repeats=2)]
        for base in REGISTRY.models:
            for method in ("loha", "boft"):
                with self.subTest(base=base, method=method):
                    selected = REGISTRY.matrix[base, method]
                    cfg = defaults(base, method)
                    cfg["training"].update(precision="fp32", gradient_checkpointing=False)

                    def estimate(storage):
                        cfg["runtime"]["base_storage"] = storage
                        parts = {"transformer": part}
                        layout = selected.layout(cfg, parts)
                        return selected.estimate(cfg, parts, samples, layout, tokens=256)

                    budgets = {fmt: sum(estimate(fmt)["layer_bytes"]) for fmt in STORAGE_MODES}
                    self.assertEqual(budgets["native"], budgets["fp16"] * 2)
                    self.assertEqual(budgets["fp16"], budgets["bf16"])
                    self.assertEqual(budgets["int8"], budgets["fp8"])
                    self.assertLess(budgets["nvfp4"], budgets["int8"])
                    self.assertLess(budgets["nf4"], budgets["int8"])
                    self.assertLess(budgets["int8"], budgets["bf16"])
                    eager = estimate("fp16")
                    self.assertGreater(eager["adapter_activation_bytes"], 0)
                    cfg[method]["blocks"] = [0]
                    self.assertLess(estimate("fp16")["adapter_activation_bytes"], eager["adapter_activation_bytes"])
                    cfg["training"]["gradient_checkpointing"] = True
                    replay = estimate("fp16")
                    self.assertEqual(replay["adapter_activation_bytes"], 0)
                    self.assertGreater(replay["adapter_workspace_bytes"], 0)

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA")
    def test_cuda(self):
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(831)
            self.matrix("cuda", torch.bfloat16)

    def matrix(self, device, dtype):
        dtypes = dict(native=dtype, fp16=torch.float16, bf16=torch.bfloat16, int8=torch.int8,
                      fp8=torch.float8_e4m3fn, nvfp4=torch.uint8, nf4=torch.uint8)
        self.assertEqual(set(STORAGE_MODES), set(dtypes))
        depth, width, hidden = SPLIT_SHAPE
        parts = {"transformer": {"config": dict(num_layers=depth, dim=width, ffn_dim=hidden)}}
        for base in REGISTRY.models:
            for mode in ("lora", "dora", "lora+", "dora+", "lokr", "loha", "boft"):
                method = "lora" if mode.rstrip("+") in ("lora", "dora") else mode
                selected = REGISTRY.matrix[base, method]
                cfg = defaults(base, method)
                if mode.startswith("dora"):
                    cfg[method]["dora"] = True
                if mode.endswith("+"):
                    cfg[method]["up_lr_ratio"] = 2.
                for storage, stored in dtypes.items():
                    with self.subTest(base=base, algorithm=mode, storage=storage):
                        cfg["runtime"]["base_storage"] = storage
                        selected.validate_choices(cfg)
                        # Check every real target shape. Compute one aligned, scaled-down
                        # projection at its real module path for each combination.
                        layout = selected.layout(cfg, parts)
                        path = next(iter(layout))
                        weight = torch.randn(128, 128) * .04
                        model = projection(path, weight, dtype, device, storage)
                        frozen = model.get_submodule(path)
                        self.assertEqual(frozen.weight.dtype, stored)
                        codes = frozen.weight.view(torch.uint8).clone()
                        run = SimpleNamespace(cfg=cfg, adapter=selected.adapter, component=selected.model)
                        bound = selected.adapter.bind(run, model, {path: (128, 128)}, device)
                        if mode.endswith("+"):
                            self.assertEqual({g["lr_scale"] for g in bound.optimizer_groups}, {1., 2.})
                        layer = model.get_submodule(path)
                        x = torch.randn(2, 5, 128, device=device, dtype=dtype, requires_grad=True)
                        target = torch.randn_like(x)
                        y = layer(x)
                        self.assertEqual(y.dtype, dtype)
                        torch.testing.assert_close(y, frozen(x))
                        (y - target).float().square().mean().backward()
                        self.assertTrue(x.grad.isfinite().all())
                        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                            for p in bound.params.values()))
                        self.assertTrue(any(p.grad.abs().sum() > 0 for p in bound.params.values()))
                        self.assertIsNone(frozen.weight.grad)
                        optimizer = torch.optim.AdamW(bound.params.values(), lr=.01)
                        optimizer.step()
                        self.assertFalse(torch.equal(layer(x), y))
                        self.assertTrue(torch.equal(frozen.weight.view(torch.uint8), codes))
