"""Small CPU comparisons with Diffusers and projection adapter updates."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from lp_trainer.components.anima import MODELS
from lp_trainer.components.anima.backbone import AnimaDiT, load_dit
from lp_trainer.components.anima.spec import TARGETS, Dimensions, dit_shapes, path, projections
from lp_trainer.components.anima.training import AnimaSession, _modulation_bytes, _preview_budget, sigmas
from lp_trainer.components.projection_policy import ProjectionPolicy
from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.models.qwen_vae import _OneFrame
from lp_trainer.models.qwen_vae_spec import check_headers
from lp_trainer.objectives import flow_loss

SPEC = Dimensions(depth=2, width=64, heads=2, text=24, modulation=16, channels=16)
POLICY = ProjectionPolicy(SPEC.depth, TARGETS, projections(SPEC), path)


class AnimaRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.random.fork_rng(devices=[])
        self.rng.__enter__()
        self.addCleanup(self.rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(340)

    @torch.inference_mode()
    def test_diffusers_reference_matches_patch_order_time_and_attention(self):
        from diffusers import CosmosTransformer3DModel
        from diffusers.loaders.single_file_utils import convert_cosmos_transformer_checkpoint_to_diffusers

        model = AnimaDiT(SPEC).eval()
        shapes = {n: tuple(t.shape) for n, t in model.state_dict().items()}
        self.assertEqual(shapes, dit_shapes(SPEC))
        # Supply the all-zero mask channel ourselves, without torchvision.
        ref = CosmosTransformer3DModel(
            in_channels=SPEC.channels//4 + 1, out_channels=SPEC.channels//4,
            num_attention_heads=SPEC.heads, attention_head_dim=SPEC.width//SPEC.heads,
            num_layers=SPEC.depth, text_embed_dim=SPEC.text, adaln_lora_dim=SPEC.modulation,
            rope_scale=(1., 4., 4.), concat_padding_mask=False, extra_pos_embed_type=None,
        ).eval()
        ref.load_state_dict(convert_cosmos_transformer_checkpoint_to_diffusers(dict(model.state_dict())))
        for layer in ref.transformer_blocks:
            for attn in (layer.attn1, layer.attn2):
                # Anima's Q/K RMSNorm differs from Diffusers' generic Cosmos defaults.
                attn.norm_q.eps = attn.norm_k.eps = 1e-6
        for height, width, length in ((4, 6, 7), (6, 4, 512), (3, 7, 518)):
            image = torch.randn(1, SPEC.channels//4, height*2, width*2)
            context = torch.randn(1, length, SPEC.text)
            sigma = torch.tensor([.32])
            actual = model(F.pixel_unshuffle(image, 2), sigma * 1000, context)
            reference_input = torch.cat((image, torch.zeros_like(image[:, :1])), dim=1).unsqueeze(2)
            reference_text = F.pad(context, (0, 0, 0, max(0, 512-length)))
            expected = ref(reference_input, sigma, reference_text).sample.squeeze(2)
            torch.testing.assert_close(F.pixel_shuffle(actual, 2), expected, rtol=2e-5, atol=2e-6)

    @torch.inference_mode()
    def test_single_frame_vae_matches_video_path(self):
        from diffusers import AutoencoderKLQwenImage, AutoencoderKLWan

        with torch.device("meta"):
            original = AutoencoderKLQwenImage()
        headers = {k: (list(v.shape), "BF16") for k, v in original.state_dict().items()}
        self.assertFalse(check_headers(headers)["original"])
        vae = AutoencoderKLWan(base_dim=8, dim_mult=[1, 2, 4, 4], z_dim=16).eval()
        image = torch.randn(1, 3, 1, 32, 48)
        z = vae.encode(image).latent_dist.mode()
        rgb = vae.decode(z).sample
        total = sum(p.numel() for p in vae.parameters())
        vae.encoder = _OneFrame(vae.encoder)
        vae.decoder = _OneFrame(vae.decoder)
        compact = sum(t.numel() for t in vae.state_dict().values())
        self.assertLess(compact, total // 2)
        torch.testing.assert_close(vae.encode(image).latent_dist.mode(), z, rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(vae.decode(z).sample, rgb, rtol=1e-4, atol=2e-5)

    def test_mixed_text_lengths_match_separate_forward_and_preview(self):
        model = AnimaDiT(SPEC).eval()
        x, time = torch.randn(2, SPEC.channels, 3, 5), torch.tensor([54., 708.])
        cache = {}
        with torch.inference_mode():
            for n in (19, 524):
                context = torch.randn(2, n, SPEC.text)
                mask = torch.arange(n) < torch.tensor([7, n])[:, None]
                actual = model(x, time, context, context_mask=mask)
                for i, size in enumerate((7, n)):
                    single = (x[i:i+1], time[i:i+1], context[i:i+1, :size])
                    expected = model(*single, preview_cache=cache)
                    torch.testing.assert_close(actual[i:i+1], expected, rtol=2e-5, atol=2e-6)
                    self.assertTrue(torch.equal(expected, model(*single, preview_cache=cache)))
        with self.assertRaisesRegex(UserError, "采样缓存"):
            model(x, time, context, preview_cache={})
        self.assertTrue(torch.equal(sigmas(2, 3.), torch.tensor([1., .75, 0.])))

    @torch.inference_mode()
    def test_preview_budget_reuses_exact_padded_or_partial_kv(self):
        model = AnimaDiT(SPEC).eval()
        x, t = torch.randn(1, SPEC.channels, 3, 5), torch.tensor([500.])
        calls = []
        for block in model.blocks:
            block.cross_attn.k_proj.register_forward_hook(lambda *args: calls.append(1))
        row = SPEC.width * 2 * x.element_size()
        for length, limit, layers, saved_rows in (
            (6, 0, 0, 0), (6, 12 * row, 2, 6), (6, 1024 * row, 2, 512), (517, 517 * row, 1, 517),
        ):
            with self.subTest(length=length, budget=limit):
                text = torch.randn(1, length, SPEC.text)
                expected = model(x, t, text)
                model.preview_kv_budget = limit
                calls.clear()
                cache = {}
                for _ in range(2):
                    actual = model(x, t, text, preview_cache=cache)
                    self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(len(calls), 2 * SPEC.depth - layers)
                kv = next(iter(cache.values()))[-1]
                saved = [tensor for pair in kv.entries.values() for tensor in pair]
                self.assertEqual(len(kv.entries), layers)
                self.assertLessEqual(sum(t.nbytes for t in saved), limit)
                self.assertTrue(all(t.size(1) == saved_rows for t in saved))

    def test_preview_and_checkpoint_reserves_and_cleanup(self):
        mib = 2**20
        cfg = dict(training=dict(batch_size=1, gradient_checkpointing=True),
                   runtime=dict(activation_offload=False, compute_mode="fast_bf16"),
                   sample=dict(width=1024, height=1024, guidance=4., steps=35))
        self.assertEqual(_modulation_bytes(cfg, 21, 257 * mib), 756 * 1024)
        self.assertEqual(_modulation_bytes(cfg, 21, 256 * mib), 0)
        cfg["runtime"]["activation_offload"] = True
        self.assertEqual(_modulation_bytes(cfg, 21, 16384 * mib), 0)
        conds = {"0": dict(text_tokens=520)}
        self.assertEqual(_preview_budget(cfg["sample"], conds, 2048 * mib, 0), 0)
        self.assertEqual(_preview_budget(cfg["sample"], conds, 8192 * mib, 0), 512 * mib)
        session = object.__new__(AnimaSession)
        session.run = SimpleNamespace(cfg=cfg, resources={}, inputs={"conditions": conds}, emit=lambda *a, **k: None)
        session.device, session.model = torch.device("cuda"), SimpleNamespace(preview_kv_budget=None)

        def cancelled(*args, **kwargs):
            self.assertEqual(session.model.preview_kv_budget, 512 * mib)
            raise InterruptedError

        with patch("torch.cuda.mem_get_info", return_value=(8192 * mib, 16384 * mib)), \
                patch("lp_trainer.sampling.preview", side_effect=cancelled), self.assertRaises(InterruptedError):
            session.preview(None, 10, 1)
        self.assertIsNone(session.model.preview_kv_budget)

    def test_preview_cache_budget_uses_the_largest_actual_image(self):
        small = dict(prompt="landscape", width=1024, height=512)
        large = dict(prompt="lake", width=896, height=1536)
        sample = dict(width=768, height=768, steps=5, guidance=3., prompts=[small, "default", large])
        session = object.__new__(AnimaSession)
        session.run = SimpleNamespace(
            cfg={"runtime": {"compute_mode": "fast_bf16"}, "sample": sample},
            resources={}, inputs={"conditions": {}}, emit=lambda *a, **k: None,
        )
        session.device, session.model = torch.device("cuda"), SimpleNamespace(preview_kv_budget=None)
        with patch("lp_trainer.components.anima.training.device_space", return_value=(2**32, 2**32)), \
                patch("lp_trainer.components.anima.training._preview_budget", wraps=_preview_budget) as budget, \
                patch("lp_trainer.sampling.preview", return_value=0):
            self.assertEqual(session.preview(None, 8, 1), 0)
            budget.assert_called_once_with({**sample, **large}, {}, 2**32, 0)
        self.assertIsNone(session.model.preview_kv_budget)
        self.assertEqual((sample["width"], sample["height"]), (768, 768))

    def test_frozen_ffn_output_runs_once_but_adapted_tail_still_replays(self):
        model = AnimaDiT(SPEC).train().requires_grad_(False)
        for block in model.blocks:
            block.fast = True
        model.retain_attention = True
        query = model.blocks[0].self_attn.q_proj.weight.requires_grad_()
        tail = model.blocks[0].mlp.layer2
        x = torch.randn(2, SPEC.channels, 3, 4, requires_grad=True)
        t = torch.tensor([90., 678.])
        ctx = torch.randn(2, 9, SPEC.text)

        def run(checkpointed):
            model.gradient_checkpointing = checkpointed
            y = model(x, t, ctx)
            params = (x, query, tail.weight) if tail.weight.requires_grad else (x, query)
            return y.detach(), *torch.autograd.grad(y.square().mean(), params)

        for trainable in (False, True):
            tail.weight.requires_grad_(trainable)
            reference = run(False)
            with patch.object(tail, "forward", wraps=tail.forward) as call:
                actual = run(True)
                self.assertEqual(call.call_count, 2 if trainable else 1)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        tail.requires_grad_(False)
        with tail.register_forward_pre_hook(lambda *args: None), patch.object(tail, "forward", wraps=tail.forward) as calls:
            run(True)
            self.assertEqual(calls.call_count, 2)

    def test_frozen_modulation_runs_once_without_changing_checkpoint_gradients(self):
        model = AnimaDiT(SPEC).train().requires_grad_(False)
        calls = []
        for block in model.blocks:
            block.fast = True
            block.adaln_modulation_self_attn.register_forward_hook(lambda *args: calls.append(1))
        x, t = torch.randn(2, SPEC.channels, 3, 4), torch.tensor([500., 789.])
        ctx = torch.randn(2, 8, SPEC.text)
        for selective in (False, True):
            model.retain_attention = selective
            values = []
            for prepared in (False, True):
                model.precompute_modulation = prepared
                calls.clear()
                latent = x.clone().requires_grad_()
                y = model(latent, t, ctx)
                y.square().mean().backward()
                self.assertEqual(len(calls), SPEC.depth * (1 if prepared else 2))
                values.append((y.detach(), latent.grad))
            torch.testing.assert_close(*values, rtol=0., atol=0.)

    def test_storage_and_paged_loading_only_affect_eligible_projections(self):
        model = AnimaDiT(SPEC).eval()
        state = {"net." + k: v for k, v in model.state_dict().items()}
        state["net.llm_adapter.embed.weight"] = torch.zeros(5, 4)
        x = torch.randn(1, SPEC.channels, 4, 6)
        t, context = torch.tensor([210.]), torch.randn(1, 8, SPEC.text)
        with tempfile.TemporaryDirectory() as temp, torch.no_grad():
            file = Path(temp) / "tiny.safetensors"
            save_file(state, str(file))
            for storage in ("native", "fp16", "bf16", "int8", "fp8", "nf4"):
                part = {"shards": [str(file)]}
                loaded = load_dit(part, torch.device("cpu"), torch.float32, 1, storage, spec=SPEC)
                frozen = sum(isinstance(m, FrozenProjection) for m in loaded.modules())
                self.assertEqual(frozen, 10 if storage == "native" else 20)
                self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
                self.assertFalse(any("llm_adapter" in k for k in loaded.state_dict()))
                pred = loaded(x, t, context)
                self.assertTrue(torch.isfinite(pred).all())
                if storage == "native":
                    torch.testing.assert_close(pred, model(x, t, context))
                del loaded

    def test_native_adapter_update_export_import_and_recomputation(self):
        for method, ranks in (("lora", []), ("lora", [2, 5]), ("lokr", []), ("loha", []), ("boft", [])):
            with self.subTest(method=method, ranks=ranks), tempfile.TemporaryDirectory() as temp:
                selected = REGISTRY.resolve({}, base_model="anima", adapter=method)
                opts = dict(targets="custom", projections=["q", "cross_k", "ffn_down"], blocks=[0, 1])
                if method != "boft":
                    opts.update(rank=2, alpha=2., dropout=.1)
                if ranks:
                    opts["block_ranks"] = ranks
                if method == "lokr":
                    opts["factor"] = 2
                if method == "boft":
                    opts.update(block_size=4, stages=2, constraint=0.)
                layout = POLICY.layout(opts, 1e-4)
                layout.export_names = {n: selected.model.export_prefix(n) for n in layout}
                cfg = {method: opts, "runtime": {}, "output": {"name": method}, "training": {"learning_rate": .01}}
                run = SimpleNamespace(cfg=cfg, directory=Path(temp), adapter=selected.adapter,
                                      component=MODELS[0], run_id="anima")
                model = AnimaDiT(SPEC).requires_grad_(False)
                bound = selected.adapter.bind(run, model, layout, torch.device("cpu"))
                model.preserve_rng = bound.preserve_rng
                self.assertEqual(len(bound.targets), 6)
                if ranks:
                    for layer, rank in enumerate(ranks):
                        for name in opts["projections"]:
                            self.assertEqual(bound.targets[path(layer, name)].down.shape[0], rank)
                self.assertEqual(sum(t.numel() for t in bound.params.values()),
                                 selected.adapter.parameter_count(opts, layout))
                opt = torch.optim.AdamW(bound.params.values(), lr=.01)
                x, ctx = torch.randn(2, SPEC.channels, 4, 6), torch.randn(2, 8, SPEC.text)
                baseline = {}
                for checkpointed in (False, True):
                    torch.random.default_generator.manual_seed(999)
                    opt.zero_grad()
                    model.gradient_checkpointing = checkpointed
                    model.precompute_modulation = checkpointed
                    loss = flow_loss(model, x, ctx, torch.Generator().manual_seed(12),
                                     settings={"timestep": "logit_normal"})
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in bound.params.values()))
                    if checkpointed:
                        for name, p in bound.params.items():
                            torch.testing.assert_close(p.grad, baseline[name])
                    else:
                        baseline = {name: t.grad.clone() for name, t in bound.params.items()}
                before = [t.clone() for t in bound.params.values()]
                opt.step()
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, bound.params.values(), strict=True)))
                file = bound.export(1, True, None)
                self.assertTrue(all(k.startswith("lora_unet_blocks_") for k in load_file(file)))
                selected.adapter.projection_export(opts, layout).check(file)
                original = {name: t.bfloat16().float() for name, t in bound.params.items()}
                with torch.no_grad():
                    for param in bound.params.values():
                        param.zero_()
                bound.initialize(file)
                for name, value in bound.params.items():
                    self.assertTrue(torch.equal(value, original[name]))
