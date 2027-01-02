"""Tiny, aligned DiTs for integration tests of real file loaders and checkpoint replay."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from lp_trainer.components.anima import backbone as anima, spec as a
from lp_trainer.components.krea2 import backbone as krea, spec as k
from lp_trainer.components.projection_policy import ProjectionPolicy
from lp_trainer.components.registry import REGISTRY
from lp_trainer.models import moss
from lp_trainer.models.moss_layout import moss_policy
from lp_trainer.models.projection_storage import STORAGE_MODES
from tests.fixtures import DIT
from tests.test_adapter_precisions import defaults


def small_krea():
    from diffusers import Krea2Transformer2DModel

    return Krea2Transformer2DModel(
        in_channels=16, num_layers=2, attention_head_dim=32, num_attention_heads=8,
        num_key_value_heads=4, intermediate_size=384, timestep_embed_dim=16,
        text_hidden_dim=32, num_text_layers=3, text_num_attention_heads=2,
        text_num_key_value_heads=2, text_intermediate_size=64, num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1, axes_dims_rope=(8, 12, 12),
    )


class AdapterBackbones(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(280)
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "weights.safetensors"

    def test_moss_base_and_sft(self):
        config = dict(DIT, dim=128, num_heads=4, ffn_dim=256)
        state = moss.MossDiT(config).state_dict()
        for i in range(config["num_layers"]):
            prefix = f"layers.{i}.proj."
            state[prefix + "qkv.weight"] = torch.cat([state.pop(prefix + s + ".weight") for s in "qkv"])
        save_file(state, self.path)
        part = dict(config=config, shards=[str(self.path)])
        for name in ("moss_image_base", "moss_image_sft"):
            self.exercise(name, moss_policy(config), config["latent_channels"], config["text_dim"],
                          lambda storage: moss.load_dit(part, "cpu", torch.float32, 1, storage))

    def test_anima(self):
        spec = a.Dimensions(depth=2, width=128, heads=4, text=64, modulation=16, channels=16)
        state = {"net." + key: value for key, value in anima.AnimaDiT(spec).state_dict().items()}
        save_file(state, self.path)
        part = dict(shards=[str(self.path)])
        policy = ProjectionPolicy(spec.depth, a.TARGETS, a.projections(spec), a.path)
        self.exercise("anima", policy, spec.channels, spec.text,
                      lambda storage: anima.load_dit(part, "cpu", torch.float32, 1, storage, spec=spec))

    def test_krea(self):
        model = small_krea().requires_grad_(False)
        for block in model.transformer_blocks:
            block.scale_shift_table.normal_(std=.5)
        save_file(model.state_dict(), self.path)
        part = dict(shards=[str(self.path)])
        policy = ProjectionPolicy(2, k.TARGETS, k.dimensions(256, 384, 128), k.projection)
        with patch.object(krea, "_structure", side_effect=small_krea):
            self.exercise("krea2", policy, 16, 256,
                          lambda storage: krea.load_dit(part, "cpu", torch.float32, 1, storage))

    def exercise(self, base, policy, channels, width, load):
        args = torch.randn(1, channels, 4, 6), torch.tensor([471.]), torch.randn(1, 5, width)
        codes = dict(native=torch.float32, fp16=torch.float16, bf16=torch.bfloat16, int8=torch.int8,
                     fp8=torch.float8_e4m3fn, nvfp4=torch.uint8, nf4=torch.uint8)
        for storage in STORAGE_MODES:
            for mode in ("lora", "dora", "lokr", "loha", "boft"):
                with self.subTest(base=base, storage=storage, mode=mode):
                    method = "lora" if mode == "dora" else mode
                    selected = REGISTRY.matrix[base, method]
                    cfg = defaults(base, method)
                    cfg["runtime"]["base_storage"] = storage
                    cfg["training"].update(precision="fp32", gradient_checkpointing=True)
                    if mode == "dora":
                        cfg["lora"]["dora"] = True
                    layout = policy.layout(cfg[method], .001)
                    selected.adapter.check_layout(cfg[method], layout, None)
                    run = SimpleNamespace(cfg=cfg, adapter=selected.adapter, component=selected.model)
                    model = load(storage)
                    self.assertTrue(all(model.get_submodule(key).weight.dtype == codes[storage] for key in layout))
                    with torch.no_grad():
                        original = model(*args)
                    binding = selected.adapter.bind(run, model, layout, torch.device("cpu"))
                    model.train()
                    model.gradient_checkpointing = True
                    output = model(*args)
                    torch.testing.assert_close(output, original)
                    output.float().square().mean().backward()
                    params = list(binding.params.values())
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
                    self.assertTrue(any(p.grad.abs().max() > 0 for p in params))
                    torch.optim.AdamW(params, lr=.001).step()
                    if hasattr(binding, "after_update"):
                        binding.after_update()
                    with torch.no_grad():
                        updated = model(*args)
                    self.assertTrue(torch.isfinite(updated).all())
                    self.assertFalse(torch.equal(original, updated))
