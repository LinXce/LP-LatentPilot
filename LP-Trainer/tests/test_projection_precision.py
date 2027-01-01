"""Read real safetensors headers and run tiny frozen linear layers, never a trainer."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from lp_trainer.components.anima import Anima, assets as anima
from lp_trainer.components.krea2 import assets as krea2
from lp_trainer.components.moss_image.memory import validate_int8
from lp_trainer.files import UserError
from lp_trainer.models.inputs import _headers, inspect_part
from lp_trainer.models.projection_storage import report
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.models.weights import assign, tensors


def record(**fields):
    return torch.tensor(list(json.dumps(fields).encode()), dtype=torch.uint8)


def matrix(rows, cols, dtype):
    return torch.linspace(-1.75, 1.75, rows * cols).reshape(rows, cols).to(dtype)


def tiny_moss():
    return {
        "video_embedder.weight": matrix(8, 4, torch.bfloat16),
        "text_embedder.proj.weight": matrix(8, 8, torch.float16),
        "layers.0.proj.qkv.weight": matrix(24, 8, torch.float8_e5m2),
        "layers.0.proj.o.weight": matrix(8, 8, torch.float8_e4m3fn),
        "layers.0.proj.ffn_down.weight": matrix(8, 16, torch.float32),
        "layers.0.proj.ffn_up_gate.weight": matrix(32, 8, torch.bfloat16),
    }


def tiny_module():
    model = nn.Module()
    with torch.device("meta"):
        model.video_embedder = nn.Linear(4, 8, False)
        model.text_embedder = nn.ModuleDict(dict(proj=nn.Linear(8, 8, False)))
        layer = nn.Module()
        layer.proj = nn.ModuleDict({
            **{name: nn.Linear(8, 8, False) for name in "qkvo"},
            "ffn_down": nn.Linear(16, 8, False), "ffn_up_gate": nn.Linear(8, 32, False),
        })
        model.layers = nn.ModuleList([layer])
    return model


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "model.safetensors"
        self.cfg = self.folder / "config.json"
        self.cfg.write_text(json.dumps(dict(_class_name="MOSSImageTransformer", latent_channels=4,
                                            text_dim=8, num_layers=1, ffn_dim=16, dim=8)))

    def test_plain_mixed_fp8_projections_remain_compact_with_no_requantization(self):
        original = tiny_moss()
        save_file(original, self.source)
        part = inspect_part("transformer", [self.cfg, self.source])
        self.assertEqual(len(part["quantization"]), 2)
        self.assertTrue(all(x["unit_scale"] for x in part["quantization"].values()))
        details = report(part, dict(runtime=dict(base_storage="int8"), training=dict(precision="bf16")))
        self.assertEqual(details, dict(
            count=6, quantized=2, preserved=4,
            source={"FP8 E5M2": 3, "FP8 E4M3": 1, "BF16": 1, "FP32": 1},
            loaded={"FP8 E5M2": 3, "FP8 E4M3": 1, "INT8": 2}))
        with self.assertRaisesRegex(UserError, "FP8"):
            validate_int8(part, "int8")
        model = assign(tiny_module(), part, "transformer", dtype=torch.float32, storage="int8")
        proj = model.layers[0].proj
        self.assertEqual(proj.ffn_down.weight.dtype, torch.int8)
        self.assertEqual(proj.o.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(model.video_embedder.weight.dtype, torch.float32)
        qkv = original["layers.0.proj.qkv.weight"].float().chunk(3)
        for i, name in enumerate("qkv"):
            layer = proj[name]
            self.assertIsInstance(layer, FrozenProjection)
            self.assertEqual(layer.weight.dtype, torch.float8_e5m2)
            x = matrix(7, 8, torch.float32).requires_grad_()
            y = layer(x)
            torch.testing.assert_close(y, F.linear(x, qkv[i]), atol=0, rtol=0)
            dy = torch.randn_like(y)
            y.backward(dy)
            torch.testing.assert_close(x.grad, dy @ qkv[i], atol=0, rtol=0)
            self.assertFalse(layer.weight.requires_grad)

    def test_e5m2_scales_and_fused_qkv_rows_from_legacy_global_metadata(self):
        payload = tiny_moss()
        key = "layers.0.proj.qkv"
        scales = torch.linspace(.125, 1, 24)
        payload[key + ".scale_weight"] = scales
        meta = {"layers": {key: {"format": "float8_e5m2"}}}
        save_file(payload, self.source, metadata={"_quantization_metadata": json.dumps(meta)})
        part = inspect_part("transformer", [self.cfg, self.source])
        loaded = assign(tiny_module(), part, "transformer", dtype=torch.bfloat16)
        for i, name in enumerate("qkv"):
            layer = loaded.layers[0].proj[name]
            expected = payload[key+".weight"].float().chunk(3)[i] * scales.chunk(3)[i][:, None]
            torch.testing.assert_close(layer.matrix(torch.device("cpu"), torch.bfloat16),
                                       expected.bfloat16(), atol=0, rtol=0)

    def test_declared_quantizer_never_uses_an_implicit_unit_scale(self):
        payload = tiny_moss()
        key = "layers.0.proj.o"
        payload[key+".comfy_quant"] = record(format="float8_e4m3fn")
        save_file(payload, self.source)
        with self.assertRaisesRegex(UserError, "weight_scale"):
            _headers([self.source], None)
        payload.pop(key+".comfy_quant")
        meta = {"layers": {key: {"format": "float8_e4m3fn"}}}
        save_file(payload, self.source, metadata={"_quantization_metadata": json.dumps(meta)})
        with self.assertRaisesRegex(UserError, "weight_scale"):
            _headers([self.source], None)
        payload[key+".comfy_quant"] = record(format="float8_e5m2")
        save_file(payload, self.source, metadata={"_quantization_metadata": json.dumps(meta)})
        with self.assertRaisesRegex(UserError, "冲突"):
            _headers([self.source], None)
        payload[key+".comfy_quant"] = torch.tensor([255],dtype=torch.uint8)
        save_file(payload, self.source)
        with self.assertRaises(UserError):
            _headers([self.source], None)

    def test_split_scale_cannot_be_mistaken_for_raw_fp8(self):
        save_file(tiny_moss(), self.source)
        scale = self.folder / "more.safetensors"
        save_file({"layers.0.proj.o.scale_weight": torch.tensor(8.)}, scale)
        with self.assertRaisesRegex(UserError, "同一个分片"):
            inspect_part("transformer", [self.cfg, self.source, scale])

    def test_invalid_scale_is_rejected_at_load(self):
        for bad in (float("nan"), float("inf"), -1.):
            payload = tiny_moss()
            payload["layers.0.proj.qkv.weight_scale"] = torch.tensor(bad)
            save_file(payload, self.source)
            part = inspect_part("transformer", [self.cfg, self.source])
            with self.assertRaisesRegex(UserError, "量化比例"):
                list(tensors(part, "transformer"))

    def test_anima_mixed_input_and_low_precision_guards(self):
        projection = "blocks.0.self_attn.q_proj"
        other = "blocks.1.mlp.layer1"
        adapter = "llm_adapter.projector"
        payload = {projection+".weight": matrix(8,8,torch.int8), projection+".weight_scale": torch.ones(8),
                   projection+".comfy_quant": record(format="int8_tensorwise",convrot=True,convrot_groupsize=4),
                   other+".weight": matrix(16,8,torch.float8_e4m3fn), adapter+".weight": matrix(8,8,torch.float16)}
        with patch.object(anima, "dit_shapes", return_value={projection+".weight":(8,8),other+".weight":(16,8)}), \
             patch.object(anima, "adapter_shapes", return_value={adapter+".weight":(8,8)}):
            save_file(payload, self.source)
            part = anima.inspect("transformer",[self.source])
            self.assertEqual(len(part["quantization"]),2)
            self.assertEqual(report(part), {"count":2, "source":{"INT8 ConvRot":1, "FP8 E4M3":1}})
            self.assertEqual(part["quantization"][projection+".weight"]["rotation"],4)
            with self.assertRaisesRegex(UserError,"FP8"):
                Anima.targets(None,{"runtime":{"compute_mode":"fast_int8"}},{"transformer":part},{})
            payload[adapter+".weight"] = matrix(8,8,torch.int8)
            payload[adapter+".weight_scale"] = torch.ones(8)
            save_file(payload,self.source)
            with self.assertRaisesRegex(UserError,"llm_adapter"):
                anima.inspect("transformer",[self.source])

    def test_krea_scaled_and_plain_fp8(self):
        raw = "blocks.0.attn.wq.weight"
        target = krea2.dit_key(raw)
        with patch.object(krea2,"dit_shapes",return_value={target:(8,8)}):
            for scaled in (False, True):
                payload = {raw:matrix(8,8,torch.float8_e5m2)}
                if scaled:
                    payload[raw+"_scale"] = torch.ones(())
                save_file(payload,self.source)
                part = krea2.inspect("transformer",[self.source])
                self.assertEqual(report(part), {"count":1, "source":{"FP8 E5M2":1}})
                self.assertEqual(part["quantization"][raw]["format"],"float8_e5m2")
                self.assertEqual(bool(part["quantization"][raw].get("unit_scale")),not scaled)


if __name__ == "__main__":
    unittest.main()
