"""DoRA math, optimizer groups and portable output, without a network or accelerator."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from lp_trainer.components.adapters.lokr import LOKR
from lp_trainer.components.adapters.lora import LORA
from lp_trainer.components.layer_report import describe_layers
from lp_trainer.components.moss_image.policy import resolve_layout
from lp_trainer.components.rates import ranges
from lp_trainer.files import UserError
from lp_trainer.methods.dora import DoRALinear, export_magnitudes
from lp_trainer.methods.sample_projection import SampleProjection
from lp_trainer.methods.weights import export_weights, initialize_weights
from lp_trainer.models.moss import MossDiT
from lp_trainer.models.quant import FrozenProjection, compress, rotate_groups
from lp_trainer.weight_tools.headers import header
from lp_trainer.weight_tools.layers import layers
from tests.fixtures import DIT


class Directions(unittest.TestCase):
    def test_projection_tensors_saved_for_magnitude_match_the_moss_cache_budget(self):
        from lp_trainer.components.moss_image.memory import eager_prefix_bytes
        from lp_trainer.methods.dora import apply_direction

        dit = dict(dim=3072, ffn_dim=8192, num_heads=24, num_layers=42)
        plan = dict(microbatch_token_rows=3)
        for name, width in (("q", 3072), ("ffn_up_gate", 16384)):
            with self.subTest(projection=name):
                signal = torch.ones(3, width, dtype=torch.bfloat16, requires_grad=True)
                delta = torch.ones_like(signal, requires_grad=True)
                gain = torch.ones(width, requires_grad=True)
                saved = {}

                def pack(tensor):
                    if tensor.shape == signal.shape:
                        saved[tensor.data_ptr()] = tensor.nbytes
                    return tensor

                with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                    apply_direction(SimpleNamespace(bias=None), signal, delta, gain, 2., 1.)
                self.assertEqual(set(saved), {signal.data_ptr(), delta.data_ptr()})
                opts = dict(rank=32, blocks=[41], targets="custom", projections=[name])
                regular = eager_prefix_bytes(plan, opts, dit)[1]
                dora = eager_prefix_bytes(plan, {**opts, "dora": True}, dit)[1]
                self.assertEqual(dora - regular, sum(saved.values()))

    def test_checkpoint_keeps_norm_revision_and_checks_the_second_copy(self):
        from lp_trainer.checkpoint import DORA_NORM, inspect_state, save, state_header
        from lp_trainer.files import read_json, write_json

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ids = dict(base_model="moss_image_base", adapter="lora")
        contract = dict(schema=1, model=1, adapter=1)
        identity = dict(ids, version="0.6.42", contract=contract, execution="fast_bf16-v1",
                        data="a"*64, settings="b"*64, components={"model": "fixture"},
                        environment={"torch": "test"})
        cfg = dict(components=ids, training=dict(optimizer="adamw", schedule="constant"), lora=dict(dora=True))
        run = SimpleNamespace(directory=root, cfg=cfg, selection=SimpleNamespace(ids=ids),
                              identity=identity, run_id="fixture")
        parameter = torch.ones((16, 1))
        slots = dict(step=torch.tensor(1.), exp_avg=parameter.clone(), exp_avg_sq=parameter.clone())
        optimizer = SimpleNamespace(param_groups=[dict(lr=.001)], state={parameter: slots})
        out = save(run, {"q.magnitude": parameter}, optimizer, torch.Generator(), torch.device("cpu"),
                   1, 0, 1, SimpleNamespace(enabled=False),
                   auxiliary=lambda _: {"raw.q.magnitude": parameter})
        self.assertEqual(inspect_state(out)["dora_norm"], DORA_NORM)
        manifest = out / "manifest.json"
        contents = read_json(manifest)
        self.assertEqual(contents.pop("dora_norm"), DORA_NORM)
        write_json(manifest, contents, replace=True)
        with self.assertRaisesRegex(UserError, "保存点"):
            state_header(out)

    def test_block_scaled_four_bit_normalization_uses_decoded_values(self):
        from lp_trainer.models.nvfp4_storage import PackedProjection

        torch.manual_seed(672)
        data = torch.randint(0, 256, (128, 64), dtype=torch.uint8)
        groups = torch.randint(0, 12, (128, 8)).to(torch.float8_e4m3fn)
        base = PackedProjection(data, block_scale=groups, tensor_scale=torch.tensor(.015625),
                                dtype=torch.float32, logical=True)
        w = base.matrix(torch.device("cpu"), torch.float32)
        layer = DoRALinear(base, 8, 8., "cpu", 0.)
        self.assertTrue(torch.equal(layer.squared, w.square().sum(1, keepdim=True)))
        x = torch.randn(2, 128)
        self.assertTrue(torch.equal(layer(x), base(x)))
        with torch.no_grad():
            layer.up.normal_(std=.05)
            layer.magnitude.mul_(1.15)
        merged = w + layer.up @ layer.down
        scale = export_magnitudes({"q": layer})["q.magnitude"]
        out = F.linear(x, merged * (scale / (w.norm(dim=1, keepdim=True) + torch.finfo(torch.float32).eps)))
        torch.testing.assert_close(layer(x), out, atol=4e-6, rtol=1e-5)

    def test_only_legacy_dora_on_affected_four_bit_targets_needs_new_training(self):
        from lp_trainer.checkpoint import DORA_NORM
        from lp_trainer.components.registry import REGISTRY
        from lp_trainer.validation import check_dora_resume

        cfg = dict(components={"adapter": "lora"}, lora={"dora": True}, runtime={"base_storage": "native"})
        for base, key, target in (
            ("moss_image_base", "model.diffusion_model.layers.10.proj.qkv.weight", "layers.10.proj.k"),
            ("krea2", "blocks.0.attn.wq.weight", "transformer_blocks.0.attn.to_q"),
            ("anima", "blocks.0.self_attn.q_proj.weight", "blocks.0.self_attn.q_proj"),
        ):
            model = REGISTRY.models[base]
            part = dict(quantization={key: dict(format="nvfp4")})
            with self.subTest(base=base), self.assertRaisesRegex(UserError, "NVFP4"):
                check_dora_resume({}, cfg, model, part, [target])
            check_dora_resume({}, cfg, model, part, ["other"])
            check_dora_resume({"dora_norm": DORA_NORM}, cfg, model, part, [target])
            check_dora_resume({}, dict(cfg, lora={"dora": False}), model, part, [target])
            on_load = dict(cfg, runtime={"base_storage": "nvfp4"})
            with self.assertRaisesRegex(UserError, "NVFP4"):
                check_dora_resume({}, on_load, model, {}, [target])
            part["quantization"][key]["format"] = "int8_tensorwise"
            check_dora_resume({}, on_load, model, part, [target])

    def test_directions_both_signs_gradient_and_frozen_bias(self):
        torch.manual_seed(383)
        for kind in ("bias", "int8", "convrot", "fp8"):
            with self.subTest(kind=kind):
                base = nn.Linear(16, 12)
                if kind != "bias":
                    w, scales = compress(base.weight.detach(), "fp8" if kind == "fp8" else "int8")
                    base = FrozenProjection(w, scale=scales, rotation=4 if kind == "convrot" else 0, dtype=torch.float32)
                    origin = rotate_groups(base.matrix(torch.device("cpu"), torch.float32), base.rotation)
                else:
                    origin = base.weight.detach()
                layer = DoRALinear(base, 4, 6., "cpu", 0., allow_bias=True)
                data = torch.randn(2, 3, 16, requires_grad=True)
                self.assertTrue(torch.equal(layer(data), base(data)))
                with torch.no_grad():
                    layer.up.normal_(std=.1)
                    layer.magnitude.mul_(1.2)
                inputs = [data, layer.up, layer.down, layer.magnitude]
                for strength in (1., -.5, 0., 2.):
                    layer.scale = layer.multiplier * strength
                    result = layer(data)
                    if not strength:
                        self.assertTrue(torch.equal(result, base(data)))
                        continue
                    combined = origin + (layer.up @ layer.down) * layer.multiplier
                    norm = combined.detach().norm(dim=1, keepdim=True)
                    expected = F.linear(data, origin + (combined * (layer.magnitude / norm) - origin) * strength, base.bias)
                    torch.testing.assert_close(result, expected, atol=2e-6, rtol=2e-5)
                    grad = torch.randn_like(expected)
                    for actual, correct in zip(torch.autograd.grad(result, inputs, grad),
                                               torch.autograd.grad(expected, inputs, grad), strict=True):
                        torch.testing.assert_close(actual, correct, atol=6e-6, rtol=2e-5)
                self.assertTrue(all(p.grad is None for p in base.parameters()))

    def test_export_load_and_local_sampler(self):
        layer = DoRALinear(nn.Linear(8, 12, bias=False), 2, 3., "cpu", 0.)
        with torch.no_grad():
            layer.up.normal_()
            layer.magnitude.mul_(.95)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "exports").mkdir()
            component = SimpleNamespace(id="sample", architecture="demo", variant="base", export_prefix=str)
            path = export_weights(directory, "dora", {"proj": layer}, 3, "run", component=component,
                                  method="lora", final=True, precision="fp32")
            info = header(path)
            parsed, unknown = layers(path, info)
            self.assertFalse(unknown or parsed[0].issues)
            with safe_open(path, framework="pt") as reader:
                self.assertEqual(reader.metadata()["lp_dora"], "direction")
                sample = SampleProjection(layer.base, parsed[0], reader.metadata(), reader, "cpu", torch.float32)
            x = torch.randn(2, 8)
            layer.scale *= -.5
            sample.strength = -.5
            expected = layer(x)
            torch.testing.assert_close(expected, sample(x))
            with torch.no_grad():
                layer.magnitude.zero_()
                layer.up.zero_()
            initialize_weights(path, {"proj": layer})
            torch.testing.assert_close(expected, layer(x))

    def test_block_factors_shape_and_limits(self):
        def single(**kw):
            return dict(start=0, end=1, ratio=.4) | kw

        for items in [[single(), single()], [single(start=-1)], [single(end=2)], [single(ratio=0)],
                      [single(start=1, end=0)], [single(ratio=True)], [single(end=True)],
                      [single(ratio=float("nan"))], [single(bad=True)], [32], "1-2=2"]:
            with self.subTest(items=items), self.assertRaises(UserError):
                ranges(items, 2)
        self.assertEqual(ranges([single(start=1), single(end=0)], 2)[0]["start"], 0)

    def test_base_normalized_comfy_merge_and_inversion(self):
        layer = DoRALinear(nn.Linear(8, 12, bias=False), 2, 3., "cpu", 0.)
        with torch.no_grad():
            layer.up.normal_(std=.25)
            layer.magnitude.mul_(1.18)
        origin = layer.base.weight
        magnitudes = export_magnitudes({"proj": layer})
        x = torch.randn(5, 8)
        converted = magnitudes["proj.magnitude"]
        self.assertFalse(torch.equal(layer.magnitude, converted))
        merged = (origin + (layer.up @ layer.down) * layer.multiplier)
        merged = merged * (converted / (origin.norm(dim=1, keepdim=True) + torch.finfo(torch.float32).eps))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "exports").mkdir()
            component = SimpleNamespace(id="sample", architecture="demo", variant="base", export_prefix=str)
            path = export_weights(directory, "dora", {"proj": layer}, 3, "run", component=component,
                                  method="lora", final=True, precision="fp32", comfy=magnitudes)
            info = header(path)
            parsed, unknown = layers(path, info)
            self.assertFalse(unknown or parsed[0].issues)
            with safe_open(path, framework="pt") as reader:
                self.assertEqual(reader.metadata()["lp_dora"], "comfy_base")
                sample = SampleProjection(layer.base, parsed[0], reader.metadata(), reader, "cpu", torch.float32)
            for strength in (-1., 0., .6, 1.):
                sample.strength = strength
                layer.scale = layer.multiplier * strength
                expected = F.linear(x, origin + (merged - origin) * strength)
                torch.testing.assert_close(layer(x), expected)
                torch.testing.assert_close(sample(x), expected)
            original = layer.magnitude.detach().clone()
            with torch.no_grad():
                layer.magnitude.zero_()
                layer.up.zero_()
            initialize_weights(path, {"proj": layer})
            torch.testing.assert_close(original, layer.magnitude)

    def test_layer_report_and_real_groups_share_factors(self):
        for adapter in (LORA, LOKR):
            opts = dict(rank=2, alpha=4., dropout=0., block_lr=[dict(start=1, end=1, ratio=.5)])
            if adapter is LORA:
                opts.update(dora=True, up_lr_ratio=3., dora_lr_ratio=.25, mod_rank=1, mod_alpha=0.,
                            groups=[dict(targets="qv", learning_rate=.0002)])
            else:
                opts["factor"] = 2
            args = dict(optimizer="adamw", weight_decay=0., learning_rate=.0001, warmup_steps=0,
                        schedule="constant")
            layout = resolve_layout(DIT, opts, .0001)
            run = SimpleNamespace(cfg={adapter.id: opts, "training": args, "runtime": {}}, adapter=adapter)
            model = MossDiT(DIT)
            bound = adapter.bind(run, model, layout, torch.device("cpu"))
            self.assertEqual(sum(p.numel() for p in bound.params.values()), adapter.parameter_count(opts, layout))
            report = describe_layers(run, run.cfg, layout, SimpleNamespace(total_steps=4), 0)
            self.assertEqual(sum(g["trainable"] for g in report["ranges"]), adapter.parameter_count(opts, layout))
            self.assertEqual([entry["block_ratio"] for entry in report["ranges"][:2]], [1., .5])
            ratios = {id(p): g["lr_scale"] for g in bound.optimizer_groups for p in g["params"]}
            if adapter is LORA:
                self.assertEqual(sum(g["trainable"] for g in layout.groups), adapter.parameter_count(opts, layout))
                self.assertEqual(ratios[id(model.layers[1].proj.v.magnitude)], .25)
                self.assertEqual(ratios[id(model.layers[1].proj.v.up)], 3.)
                self.assertEqual(ratios[id(model.layers[0].proj.q.down)], 2.)
                self.assertEqual(ratios[id(model.shared_block_modulation.magnitude)], .25)
            else:
                self.assertEqual(ratios[id(model.layers[1].proj.v.lokr_w1)], .5)
                self.assertEqual(ratios[id(model.layers[0].proj.q.lokr_w1)], 1.)
            for layer in report["ranges"][:2]:
                block = layer["blocks"][0]
                target = model.layers[block].proj.v
                p = target.down if adapter is LORA else target.lokr_w1
                self.assertAlmostEqual(layer["next_lr"], args["learning_rate"] * ratios[id(p)])
