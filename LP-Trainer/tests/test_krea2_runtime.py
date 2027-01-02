"""Small, offline reference models exercise both Krea 2 partitions and autograd."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from lp_trainer.components.krea2 import backbone
from lp_trainer.components.krea2.text import _states
from lp_trainer.components.krea2.training import KreaSession, sigmas
from lp_trainer.files import UserError
from lp_trainer.methods.boft import BOFTLinear
from lp_trainer.methods.loha import LoHaLinear
from lp_trainer.methods.lokr import LoKrLinear
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.objectives import interpolate


def tiny():
    from diffusers import Krea2Transformer2DModel

    return Krea2Transformer2DModel(
        in_channels=16, num_layers=2, attention_head_dim=8, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, timestep_embed_dim=12, text_hidden_dim=16, num_text_layers=3,
        text_num_attention_heads=2, text_num_key_value_heads=2, text_intermediate_size=32,
        num_layerwise_text_blocks=1, num_refiner_text_blocks=1, axes_dims_rope=(2, 2, 4),
    )


class KreaRuntime(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(7)

    def test_preview_recomputes_resolution_schedule_for_each_prompt(self):
        rows = ["legacy", dict(prompt="tall", width=512, height=1024)]
        config = dict(sample=dict(width=256, height=256, prompts=rows, guidance=1., steps=4, shift=0., seed=1))
        session = object.__new__(KreaSession)
        session.device, session.model = torch.device("cpu"), torch.nn.Identity()
        session.model.forward = lambda latent, *a, **kw: torch.zeros_like(latent)
        session.run = SimpleNamespace(
            cfg=config, component=SimpleNamespace(stride=16), stopping=lambda: False, emit=lambda *a, **k: None,
            parts={"transformer": {"config": {"latent_channels": 4}}}, inputs={"conditions": {"0": 0, "1": 1}},
        )
        reader = SimpleNamespace(tensor=lambda *a: torch.zeros(1))
        with patch("lp_trainer.components.krea2.training.sigmas", wraps=sigmas) as schedule, \
                patch("lp_trainer.sampling.decode", return_value=(None, "cpu")) as decode, \
                patch("lp_trainer.sampling._write"):
            self.assertEqual(session.preview(reader, 5, 1), 0)
        self.assertEqual([c.args for c in schedule.call_args_list], [(4, 0., 256), (4, 0., 2048)])
        self.assertEqual([tuple(c.args[1].shape[-2:]) for c in decode.call_args_list], [(16, 16), (64, 32)])
        self.assertTrue(session.model.training)

    def weights(self):
        arch = tiny().eval().requires_grad_(False)
        for layer in arch.transformer_blocks:
            layer.scale_shift_table.normal_(std=.5)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tiny.safetensors"
        save_file(arch.state_dict(), path)
        self.enterContext(patch.object(backbone, "_structure", side_effect=tiny))
        return arch, {"shards": [str(path)]}

    @torch.no_grad()
    def test_per_caption_fusion_then_mask_matches_unsplit_model(self):
        arch, part = self.weights()
        latent = torch.randn(2, 16, 4, 3)
        times = torch.tensor([850., 120.])
        text = torch.randn(2, 5, 3, 16)
        valid = torch.tensor([[True, True, True, False, False], [True] * 5])
        coords = backbone._coordinates(5, 4, 3, "cpu")
        reference = arch(latent.flatten(2).transpose(1, 2), text, times / 1000,
                         coords, valid, return_dict=False)[0]
        fusion = backbone.load_fusion(part, "cpu", torch.float32)
        first = F.pad(fusion(text[:1, :3]), (0, 0, 0, 2))
        embedding = torch.cat((first, fusion(text[1:])))
        model = backbone.load_dit(part, "cpu", torch.float32, 1, "native")
        actual = model(latent, times, embedding, context_mask=valid)
        torch.testing.assert_close(actual.flatten(2).transpose(1, 2), reference, atol=1e-5, rtol=1e-5)
        self.assertFalse(hasattr(model, "text_fusion"))
        self.assertFalse(hasattr(fusion, "transformer_blocks"))
        with self.assertRaises(UserError):
            model(latent, times, embedding, context_mask=valid[:, :4])
        with self.assertRaises(UserError):
            model(latent, times, embedding, skip_layer=0)

    def test_grouped_lora_uses_distinct_ranks_across_ffn_and_attention(self):
        from lp_trainer.components.krea2 import MODELS
        from lp_trainer.components.krea2.spec import TARGETS, dimensions, projection
        from lp_trainer.components.projection_policy import ProjectionPolicy
        from lp_trainer.components.adapters.lora import LORA

        _, part = self.weights()
        model = backbone.load_dit(part, "cpu", torch.float32, 0, "native")
        policy = ProjectionPolicy(2, TARGETS, dimensions(32, 64, 16), projection)
        opts = dict(rank=4, alpha=4., dropout=0., block_ranks=[2, 6],
                    groups=[dict(blocks=[0], targets="ffn"), dict(blocks=[1], targets="attention")])
        layout = policy.layout(opts, .001)
        cfg = dict(lora=opts, runtime={}, output={"name": "groups"}, training={"learning_rate": .001})
        run = SimpleNamespace(cfg=cfg, directory=Path(self.enterContext(tempfile.TemporaryDirectory())),
                              component=MODELS[0], adapter=LORA, run_id="krea2")
        bound = LORA.bind(run, model, layout, torch.device("cpu"))
        self.assertEqual(model.transformer_blocks[0].ff.down.down.shape[0], 2)
        self.assertEqual(model.transformer_blocks[1].attn.to_q.down.shape[0], 6)
        self.assertEqual(sum(t.numel() for t in bound.params.values()), LORA.parameter_count(opts, layout))
        opt = torch.optim.AdamW(bound.params.values(), lr=.001)
        model.train()
        model.gradient_checkpointing = True
        model.first_adapted = 0
        model(torch.randn(2, 16, 3, 4), torch.tensor([900., 180.]), torch.randn(2, 7, 32)).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in bound.params.values()))
        opt.step()
        file = bound.export(1, True, None)
        LORA.projection_export(opts, layout).check(file)
        original = {k: p.bfloat16().float() for k, p in bound.params.items()}
        with torch.no_grad():
            for param in bound.params.values():
                param.zero_()
        bound.initialize(file)
        for name, value in bound.params.items():
            self.assertTrue(torch.equal(value, original[name]))

    def test_training_after_preview_and_recomputation_preserves_adapter_gradients(self):
        _, part = self.weights()
        latent, times, text = torch.randn(2, 16, 3, 4), torch.tensor([900., 180.]), torch.randn(2, 7, 32)
        for storage in ("native", "fp16", "bf16", "int8", "fp8", "nf4"):
            with self.subTest(storage=storage):
                model = backbone.load_dit(part, "cpu", torch.float32, 1, storage)
                block = model.transformer_blocks[1]
                if storage != "native":
                    self.assertIsInstance(block.attn.to_q, FrozenProjection)
                    self.assertIsInstance(block.ff.up, FrozenProjection)
                block.attn.to_q = LoRALinear(block.attn.to_q, 2, 2, "cpu", .1)
                opts = dict(rank=2, factor=4, alpha=2, dropout=.1)
                block.ff.up = LoKrLinear(block.ff.up, opts, "cpu")
                block.attn.to_k = LoHaLinear(block.attn.to_k, opts, "cpu")
                block.attn.to_v = BOFTLinear(block.attn.to_v, dict(block_size=4, stages=2, constraint=0.), "cpu")
                with torch.inference_mode():
                    model(latent, times, text)
                model.train()
                model.preserve_rng = True
                model.activation_offload = True
                model.first_adapted = 1
                params = [p for p in model.parameters() if p.requires_grad]

                def step(recompute, model=model, params=params):
                    torch.random.default_generator.manual_seed(51)
                    model.gradient_checkpointing = recompute
                    loss = model(latent, times, text).square().mean()
                    return loss.detach(), *torch.autograd.grad(loss, params)

                regular, recomputed = step(False), step(True)
                self.assertTrue(any(g.abs().max() > 0 for g in regular[1:]))
                for a, b in zip(regular, recomputed, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    @torch.no_grad()
    def test_qwen_taps_before_final_norm_and_hook_cleanup(self):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel

        model = Qwen3VLTextModel(Qwen3VLTextConfig(
            vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            rope_parameters=dict(rope_type="default", rope_theta=5_000_000,
                                 mrope_section=[2, 1, 1], mrope_interleaved=True),
        )).eval()
        tokens = model.embed_tokens(torch.randint(0, 128, (2, 10)))
        result = model(inputs_embeds=tokens, output_hidden_states=True, use_cache=False, return_dict=True)
        taps = (1, 2, 4)
        expected = torch.stack([result.hidden_states[i][:, 3:] for i in taps], dim=2)
        del model.layers[4:]
        model.norm = torch.nn.Identity()
        initial_hooks = [tuple(layer._forward_hooks) for layer in model.layers]
        for _ in range(2):
            actual = _states(model, tokens, taps=taps, offset=3)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual([tuple(layer._forward_hooks) for layer in model.layers], initial_hooks)

    def test_euler_endpoints_resolution_shift_and_velocity_sign(self):
        for tokens, factor in ((256, math.exp(.5)), (6400, math.exp(1.15))):
            grid = sigmas(4, 0., tokens)
            self.assertEqual(grid[0], 1.)
            self.assertEqual(grid[-1], 0.)
            self.assertAlmostEqual(grid[2].item(), factor / (1 + factor), places=6)
            self.assertTrue((grid[:-1] > grid[1:]).all())
        for factor in (1e-30, 1., 3.15):
            self.assertEqual(sigmas(1, factor, 4096).tolist(), [1., 0.])
        clean, noise = torch.tensor([-.4, .6]), torch.tensor([.1, .8])
        point, velocity = interpolate(clean, noise, .6)
        torch.testing.assert_close(point - .6 * velocity, clean)
        torch.testing.assert_close(point + .4 * velocity, noise)


if __name__ == "__main__":
    unittest.main()
