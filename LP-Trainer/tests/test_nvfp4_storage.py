"""Check the MOSS and Anima storage contracts using tiny aligned tensors."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

from lp_trainer.components.anima import Anima, assets as anima
from lp_trainer.components.flow import FlowSession
from lp_trainer.components.memory import prefetch_window
from lp_trainer.components.moss_image.memory import _layers, validate_int8
from lp_trainer.files import UserError
from lp_trainer.models.inputs import inspect_part
from lp_trainer.models.nvfp4_headers import packed_bytes, table_bytes
from lp_trainer.kernels.stats import Usage
from lp_trainer.models import nvfp4_decode
from lp_trainer.models.nvfp4_storage import PackedProjection, enable_fast_decode
from lp_trainer.models.projection_storage import report
from lp_trainer.models.weights import assign

_QKV = "layers.0.proj.qkv"
_LAYOUT = dict(_class_name="MOSSImageTransformer", latent_channels=4, text_dim=8,
               num_layers=1, ffn_dim=256, dim=128)


def marker(**kw):
    return torch.tensor(list(json.dumps(dict(format="nvfp4", **kw)).encode()), dtype=torch.uint8)


def nvfp4(prefix, groups=1):
    return {
        prefix + ".weight": torch.full((128 * groups, 64), 0x24, dtype=torch.uint8),
        prefix + ".weight_scale": torch.arange(1, groups + 1).repeat_interleave(128 * 8)
        .reshape(-1, 8).to(torch.float8_e4m3fn),
        prefix + ".weight_scale_2": torch.tensor(.25),
        prefix + ".comfy_quant": marker(),
    }


def payload():
    return {
        "video_embedder.weight": torch.zeros((128, 4), dtype=torch.bfloat16),
        "text_embedder.proj.weight": torch.zeros((128, 8), dtype=torch.float16),
        **nvfp4(_QKV, groups=3),
        "layers.0.proj.o.weight": torch.zeros((128, 128), dtype=torch.bfloat16),
        "layers.0.proj.ffn_down.weight": torch.zeros((128, 256), dtype=torch.bfloat16),
        "layers.0.proj.ffn_up_gate.weight": torch.zeros((512, 128), dtype=torch.bfloat16),
    }


def tiny_moss(text=8):
    model = nn.Module()
    with torch.device("meta"):
        model.video_embedder = nn.Linear(4, 128, False)
        model.text_embedder = nn.ModuleDict(dict(proj=nn.Linear(text, 128, False)))
        layer = nn.Module()
        layer.proj = nn.ModuleDict({
            **{name: nn.Linear(128, 128, False) for name in "qkvo"},
            "ffn_down": nn.Linear(256, 128, False), "ffn_up_gate": nn.Linear(128, 512, False),
        })
        model.layers = nn.ModuleList([layer])
    return model


class PackedInputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "model.safetensors"
        self.cfg = self.root / "config.json"
        self.cfg.write_text(json.dumps(_LAYOUT), encoding="utf-8")

    def inspect(self):
        return inspect_part("transformer", [self.cfg, self.source])

    def test_fused_qkv_is_split_by_tiles_preserves_codes_and_input_gradient(self):
        save_file(payload(), self.source)
        part = self.inspect()
        self.assertEqual(report(part), {"count": 6, "source": {"NVFP4": 3, "BF16": 3}})
        with self.assertRaisesRegex(UserError, "NVFP4"):
            validate_int8(part, "int8")
        for storage in ("native", "fp16", "bf16", "int8", "fp8"):
            model = assign(tiny_moss(), part, "transformer", dtype=torch.bfloat16, storage=storage)
            for i, key in enumerate("qkv", 1):
                layer = model.layers[0].proj[key]
                self.assertIsInstance(layer, PackedProjection)
                self.assertEqual(layer.weight.dtype, torch.uint8)
                self.assertEqual(layer.weight.shape, (128, 64))
                expected = torch.tensor([.25, .5], dtype=torch.float32).repeat(128, 64) * i
                self.assertTrue(torch.equal(layer.matrix("cpu", torch.float32), expected))
                x = torch.randn(2, 128, requires_grad=True)
                dy = torch.randn(2, 128)
                y = layer(x)
                y.backward(dy)
                torch.testing.assert_close(y, x @ expected.T, rtol=0, atol=0)
                torch.testing.assert_close(x.grad, dy @ expected, rtol=0, atol=0)
                self.assertFalse(list(layer.parameters()))

    def test_mixed_input_only_converts_floating_projections(self):
        from lp_trainer.kernels.registry import has_nvfp4
        from lp_trainer.models.nvfp4_load import load_projection

        save_file(payload(), self.source)
        part = self.inspect()
        cfg = dict(runtime=dict(base_storage="nvfp4"), training=dict(precision="bf16"))
        info = report(part, cfg)
        self.assertEqual(info["loaded"], {"NVFP4": 6})
        self.assertEqual((info["preserved"], info["quantized"]), (3, 3))
        self.assertTrue(has_nvfp4({"projection_formats": {"FP32": 1}}, cfg["runtime"]))
        self.assertFalse(has_nvfp4({"projection_formats": {"FP8 E4M3": 2}}, cfg["runtime"]))
        with patch("lp_trainer.models.nvfp4_load.load_projection", wraps=load_projection) as make:
            model = assign(tiny_moss(), part, "transformer", dtype=torch.bfloat16, storage="nvfp4")
        self.assertEqual(make.call_count, 3)
        actual = 0
        for key, layer in model.layers[0].proj.items():
            self.assertIsInstance(layer, PackedProjection)
            actual += sum(buffer.nbytes for buffer in layer.buffers())
            if key in ("q", "k", "v"):
                self.assertEqual(layer.factor.item(), .25)
                self.assertTrue((layer.weight == 0x24).all())
            else:
                self.assertEqual(layer.factor.item(), 0.)
                self.assertFalse(layer.matrix("cpu", torch.float32).count_nonzero())
        self.assertEqual(_layers(part, 2, "nvfp4"), [actual])

    def test_invalid_four_bit_load_cannot_partially_quantize(self):
        from lp_trainer.models.nvfp4_load import load_projection

        with self.assertRaisesRegex(UserError, "NVFP4"):
            load_projection("width", torch.ones(128, 96), "cpu", torch.bfloat16)
        for bad in (float("nan"), float("inf"), -float("inf")):
            w = torch.ones((128, 128))
            w[0, -1] = bad
            with self.assertRaisesRegex(UserError, "有限"):
                load_projection("input", w, "cpu", torch.bfloat16)

    def test_budget_accounts_for_tables_groups_and_disables_partial_prefetch(self):
        save_file(payload(), self.source)
        part = self.inspect()
        for storage in ("native", "int8", "fp8"):
            size, = _layers(part, 2, storage)
            rest = 128 * (128 + 3 * 256)
            packed = 3 * (128 * 64 + 128 * 8 + 4)
            self.assertEqual(packed, packed_bytes(384, 128, 3))
            dense = rest * 2 if storage == "native" else rest + 4 * (256 + 512)
            self.assertEqual(size, packed + dense)
        self.assertEqual(table_bytes(3, {"compute_mode": "fast_bf16"}), 768)
        self.assertEqual(table_bytes(3, {}), 0)
        plan = dict(nvfp4_projections=3, layer_bytes=[size] * 2)
        self.assertEqual(prefetch_window(plan, 2, 1 << 40, 0, 1 << 40, 0), (0, 0, False))

    def test_anima_projection_only_global_format_and_no_requantization(self):
        key = "blocks.0.self_attn.q_proj"
        data = nvfp4(key)
        data.pop(key + ".comfy_quant")
        meta = {"layers": {key: {"format": "nvfp4", "orig_shape": [128, 128]}}}
        save_file(data, self.source, metadata={"_quantization_metadata": json.dumps(meta)})
        with patch.object(anima, "dit_shapes", return_value={key + ".weight": (128, 128)}), \
             patch.object(anima, "adapter_shapes", return_value={}):
            part = anima.inspect("transformer", [self.source])
        self.assertEqual(report(part), {"count": 1, "source": {"NVFP4": 1}})
        with self.assertRaisesRegex(UserError, "NVFP4"):
            Anima.targets(None, {"runtime": {"compute_mode": "fast_int8"}}, {"transformer": part}, {})
        model = nn.Module()
        model.blocks = nn.ModuleList([nn.ModuleDict(dict(
            self_attn=nn.ModuleDict(dict(q_proj=nn.Linear(128, 128, False, device="meta")))))])
        part["shards"] = [str(self.source)]
        assign(model, part, "transformer", dtype=torch.bfloat16, storage="fp8")
        self.assertIsInstance(model.get_submodule(key), PackedProjection)

    def test_inconsistent_layouts_and_misaligned_splits_are_rejected(self):
        for overrides in (dict(group_size=32), dict(hi_first=False), dict(convrot=True),
                          dict(orig_shape=[128, 128])):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(UserError, "NVFP4"):
                save_file(payload() | {_QKV + ".comfy_quant": marker(**overrides)}, self.source)
                self.inspect()
        save_file(payload() | nvfp4(_QKV, 2), self.source)
        with self.assertRaisesRegex(UserError, "QKV"):
            self.inspect()
        meta = {"layers": {_QKV: {"format": "float8_e4m3fn"}}}
        save_file(payload(), self.source, metadata={"_quantization_metadata": json.dumps(meta)})
        with self.assertRaises(UserError):
            self.inspect()
        data = payload()
        scales = {_QKV + ".weight_scale": data.pop(_QKV + ".weight_scale")}
        save_file(data, self.source)
        with self.assertRaisesRegex(UserError, "比例"):
            self.inspect()
        extra = self.root / "other.safetensors"
        save_file(scales, extra)
        with self.assertRaises(UserError):
            inspect_part("transformer", [self.cfg, self.source, extra])

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1", "explicit CUDA opt-in")
    def test_decode_table_boundaries_unsupported_layout_and_fallback(self):
        device = torch.device("cuda", 0)
        values = torch.arange(256, dtype=torch.uint8).repeat(128, 1)
        layer = PackedProjection(values, dtype=torch.bfloat16, tensor_scale=torch.tensor(.0012),
                                 block_scale=torch.zeros(128, 32, dtype=torch.float8_e4m3fn))
        layer.block.copy_((torch.arange(128).clamp_max(126)[:, None]).byte())
        expected = layer.matrix("cpu", torch.bfloat16).view(torch.int16)
        logs = []
        record = lambda *a, **kw: logs.append(kw)
        with patch.object(nvfp4_decode, "program", side_effect=RuntimeError("bad result")):
            self.assertFalse(enable_fast_decode(layer, device, record))
        self.assertEqual(len(logs), 1)
        self.assertIsNone(layer.unpack)
        stats = Usage()
        layer.to(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            self.assertTrue(enable_fast_decode(layer, device, self.fail, usage=stats))
            self.assertEqual(layer.table.nbytes, 256)
            actual = layer.matrix(device, torch.bfloat16)
            self.assertTrue(torch.equal(expected, actual.cpu().view(torch.int16)))
            misaligned = torch.empty(layer.weight.numel() + 1, device=device, dtype=torch.uint8)
            layer.weight = misaligned[1:].view_as(layer.weight).copy_(layer.weight)
            actual = layer.matrix(device, torch.bfloat16)
            self.assertTrue(torch.equal(expected, actual.cpu().view(torch.int16)))
            self.assertEqual(stats.summary(), {"used": 1, "calls": 2, "fallbacks": {"layout": 1}})

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1", "explicit CUDA opt-in")
    def test_flow_dispatch_and_use_counts_include_backward_but_not_inference(self):
        save_file(payload(), self.source)
        part = self.inspect()
        device = torch.device("cuda", 0)
        runtime = {"compute_mode": "fast_bf16", "base_storage": "native"}

        def loader(part, device, dtype, offloaded, storage, **kw):
            return assign(tiny_moss(), part, "transformer", device=device, dtype=dtype, storage=storage)

        flow = FlowSession()
        flow.device = device
        flow.run = SimpleNamespace(cfg={"runtime": runtime}, parts={"transformer": part}, emit=lambda *a, **kw: None)
        model = flow.load_transformer(loader, torch.bfloat16, 0)
        layer = model.layers[0].proj.q
        with torch.no_grad():
            layer(torch.ones((4, 128), dtype=torch.bfloat16, device=device))
        self.assertEqual(flow.nvfp4_usage.used, 0)
        x = torch.ones((4, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
        layer.train()(x).sum().backward()
        self.assertEqual(flow.nvfp4_usage.used, 2)
        self.assertTrue(torch.equal(x.grad[0].float().cpu(), torch.tensor([32., 64.]).repeat(64)))
