"""Read-compatible byte text projections and exact bounded FP8 conversion."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from lp_trainer.components.anima import assets as anima
from lp_trainer.components.krea2 import assets as krea
from lp_trainer.files import UserError
from lp_trainer.models import fp8_decode, paging
from lp_trainer.models.encoders import place_text_layers
from lp_trainer.models.inputs import inspect_part
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.models.weights import tensors


class TextStorage(unittest.TestCase):
    def test_raw_and_declared_fp8_and_unrelated_vision_in_qwen35(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = root / "config.json"
        cfg.write_text(json.dumps(dict(model_type="qwen3_5_text", hidden_size=8, vocab_size=16)))
        path = root / "text.safetensors"
        rows = torch.arange(64).reshape(8, 8).to(torch.float8_e5m2)
        save_file({"model.language_model.embed_tokens.weight": torch.zeros(16, 8),
                   "model.language_model.norm.weight": torch.ones(8),
                   "model.visual.layers.9.attn.weight": rows.clone(),
                   "model.language_model.layers.0.self_attn.q_proj.weight": rows,
                   "model.language_model.layers.0.self_attn.k_proj.weight": rows.to(torch.float8_e4m3fn),
                   "model.language_model.layers.0.self_attn.k_proj.scale_weight": torch.ones(8, 1) / 32}, path)
        part = inspect_part("text_encoder", [cfg, path])
        self.assertEqual(part["text_projection_formats"], {"FP8 E4M3": 1, "FP8 E5M2": 1})
        decoded = {key: extras["scale"] for key, _, _, extras in tensors(part, "text_encoder") if extras}
        self.assertEqual(decoded["layers.0.self_attn.q_proj.weight"].item(), 1.)
        self.assertEqual(decoded["layers.0.self_attn.k_proj.weight"].sum().item(), .25)

    def test_anima_and_krea_have_full_layouts_and_separate_text_report(self):
        for family, shapes in ((anima, anima.qwen_shapes()), (krea, krea.text_shapes())):
            headers = {k: (list(v), "BF16") for k, v in shapes.items()}
            proj = "layers.0.self_attn.q_proj.weight"
            headers[proj] = (headers[proj][0], "F8_E4M3")
            with patch.object(family, "_headers", return_value=(headers, {}, [])):
                part = family.inspect("text_encoder", [])
            formats = part["text_projection_formats"]
            self.assertEqual(formats["FP8 E4M3"], 1)
            self.assertEqual(formats["BF16"] + 1, 7 * part["config"]["num_hidden_layers"])
            self.assertTrue(part["quantization"][proj]["unit_scale"])
            self.assertNotIn("projection_formats", part)

    def test_anima_only_accepts_quantized_text_matrices(self):
        shapes = anima.qwen_shapes()
        for key, good in (("layers.2.mlp.up_proj.weight", True),
                          ("layers.2.self_attn.q_norm.weight", False), ("embed_tokens.weight", False)):
            headers = {k: (list(v), "BF16") for k, v in shapes.items()}
            headers[key] = (headers[key][0], "QUANT")
            with patch.object(anima, "_headers", return_value=(
                    headers, {key: {"format": "int8_tensorwise", "rotation": 256}}, [])):
                if good:
                    info = anima.inspect("text_encoder", [])
                    self.assertEqual(info["text_projection_formats"]["INT8 ConvRot"], 1)
                else:
                    with self.assertRaises(UserError):
                        anima.inspect("text_encoder", [])

    def test_direct_host_slot_is_bounded_only_for_sliced_decoding(self):
        codes = torch.empty(4097, 4096, dtype=torch.float8_e4m3fn)
        m = FrozenProjection(codes, scale=torch.tensor(.5))
        self.assertEqual(m.direct_transfer_size(), 8 * 2**20)
        m.fp8_plan = object()
        self.assertEqual(m.direct_transfer_size(), codes.nbytes)
        m.fp8_plan, m.kernels = None, {"encode": object()}
        self.assertEqual(m.direct_transfer_size(), codes.nbytes)

    def test_compact_cpu_fallback_handles_ragged_fp8_and_scalar_scales(self):
        codes = torch.arange(256, dtype=torch.uint8).remainder_(120).repeat(4097, 16).view(torch.float8_e4m3fn)
        m = FrozenProjection(codes, scale=torch.tensor(.001))
        m.low_vram = True
        with patch.object(m, "_transfer", wraps=m._transfer) as upload:
            result = m.matrix(torch.device("cpu"), torch.bfloat16)
        self.assertEqual([c.args[0].nbytes for c in upload.call_args_list], [2**23, 2**23, 4096])
        self.assertTrue(torch.equal(result, (codes.float() * m.scale).bfloat16()))


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and torch.cuda.is_bf16_supported(), "requires an explicitly selected CUDA device")
class CompactTextGPU(unittest.TestCase):
    device = torch.device("cuda", 0)

    def test_odd_tail_full_projection_fallback_and_usage(self):
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            codes = (torch.arange(256, dtype=torch.uint8) % 121).repeat(4097, 16).view(dtype)
            m = FrozenProjection(codes, scale=(torch.arange(4097) + 1).float() / 7777)
            self.assertEqual(fp8_decode.enable(m, self.device, lambda *a, **k: None), 1)
            reference = m.matrix(self.device, torch.bfloat16)
            with patch.object(paging, "available_host_bytes", return_value=8*2**30):
                paging.enable_direct(m, self.device, {}, lambda *a, **k: None)
            self.assertEqual(m.page[0].slots[0][0].numel(), 2**23)
            with patch.object(fp8_decode, "decode", wraps=fp8_decode.decode) as decode:
                got = m.matrix(self.device, torch.bfloat16)
            self.assertEqual(decode.call_count, 3)
            self.assertTrue(torch.equal(reference.view(torch.int16), got.view(torch.int16)))
            self.assertTrue(torch.equal(m.stored_weight(self.device).view(torch.uint8).cpu(), codes.view(torch.uint8)))

    def test_text_decoder_only_in_accelerated_modes(self):
        for changes, fast in (({}, True), ({"compute_mode": "fast_int8"}, True),
                              ({"compute_mode": "deterministic"}, False),
                              ({"kernel_mode": "legacy"}, False), ({"fp8_decode": "legacy"}, False)):
            raw = torch.arange(256).reshape(16, 16).to(torch.float8_e4m3fn)
            layer = FrozenProjection(raw, scale=torch.ones(16) / 255)
            layers = torch.nn.ModuleList([torch.nn.Sequential(layer)])
            options = {"compute_mode": "fast_bf16", "low_vram": True, **changes}
            events = []
            place_text_layers(layers, self.device, options, lambda event, **k: events.append(event))
            self.assertEqual("fp8_text" in events, fast)
            self.assertEqual(layer.fp8_decoder is not None, fast)
            x = torch.ones(2, 16, dtype=torch.bfloat16, device=self.device)
            self.assertTrue(torch.equal(layers[0](x), x @ (raw.float().to(self.device)/255).bfloat16().T))
