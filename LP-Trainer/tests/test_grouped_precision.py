"""Grouped Comfy projection fixtures. No external weights, training jobs or downloads."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from lp_trainer.components.anima import assets as anima
from lp_trainer.components.krea2 import assets as krea
from lp_trainer.components.moss_image.memory import _layers, validate_int8
from lp_trainer.files import UserError
from lp_trainer.methods.dora import squared_rows
from lp_trainer.models import grouped
from lp_trainer.models.inputs import _headers, inspect_part
from lp_trainer.models.projection_storage import report
from lp_trainer.models.quant import FrozenProjection, rotate_groups, unpack_w6
from lp_trainer.models.weights import assign, tensors
from tests.test_nvfp4_storage import _LAYOUT, _QKV, payload, tiny_moss


def fixture(name, rows=128, cols=128, group=16, kind=grouped.W6):
    i = torch.arange(rows * cols).view(rows, cols)
    values = ((i * 7 + i // cols * 5 + i // 11) % (64 if kind == grouped.W6 else 16)).int()
    lows = (values[:, ::2] & 15) + (values[:, 1::2] % 16) * 16
    raw = lows
    if kind == grouped.W6:
        highs = ((values >> 4).view(rows, -1, 4) * torch.tensor([1, 4, 16, 64])).sum(-1)
        raw = torch.cat((lows, highs), 1)
    relative = ((torch.arange(rows * cols // group).reshape(rows, -1) % 111) * .125).to(torch.float8_e4m3fn)
    scales = torch.linspace(.0004, .008, rows)
    source = values.float() - (32 if kind == grouped.W6 else 8)
    expected = (source * relative.float().repeat_interleave(group, 1)).round().clamp(-127, 127) * scales[:, None]
    info = json.dumps(dict(format=kind, params=dict(group_size=group, convrot_groupsize=64))).encode()
    return {name+".weight": raw.to(torch.int8), name+".weight_s_rel": relative,
            name+".weight_s_channel": scales, name+".comfy_quant": torch.tensor(list(info), dtype=torch.uint8)}, expected


class GroupedWeights(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "grouped.safetensors"

    def test_qkv_forward_grad_dora_and_resident_estimate(self):
        cfg = self.root / "config.json"
        cfg.write_text(json.dumps(_LAYOUT), encoding="utf-8")
        for group in (16, 32, 64):
            raw, expected = fixture(_QKV, rows=384, group=group)
            other = {k: v for k, v in payload().items() if not k.startswith(_QKV+".")}
            save_file(other | raw, self.path)
            part = inspect_part("transformer", [cfg, self.path])
            self.assertEqual(report(part)["source"], {"W6A8 ConvRot": 3, "BF16": 3})
            with self.assertRaises(UserError):
                validate_int8(part, "int8")
            base = assign(tiny_moss(), part, "transformer", dtype=torch.float32)
            frozen = [base.layers[0].proj[key] for key in "qkv"]
            for layer, wanted in zip(frozen, expected.chunk(3), strict=True):
                self.assertIsInstance(layer, FrozenProjection)
                self.assertEqual((128, 96), layer.weight.shape)
                self.assertTrue(torch.equal(layer.matrix("cpu", torch.float32), wanted))
                self.assertTrue(torch.equal(squared_rows(layer, "cpu"), wanted.square().sum(1, keepdim=True)))
                x = torch.randn(2, 5, 128, requires_grad=True)
                y = layer(x)
                ref = rotate_groups(x, 64) @ wanted.T
                self.assertTrue(torch.equal(y, ref))
                g = torch.randn_like(y)
                self.assertTrue(torch.equal(torch.autograd.grad(y, x, g)[0], torch.autograd.grad(ref, x, g)[0]))
            before = _layers(dict(config=_LAYOUT), 2, "native")[0]
            used = sum(t.nbytes for m in frozen for t in m.buffers())
            self.assertEqual(_layers(part, 2, "native")[0], before - 2 * 384 * 128 + used)

    def test_four_and_six_bit_headers_on_anima_and_krea(self):
        a, k = "blocks.0.self_attn.q_proj", "blocks.0.attn.wq"
        for fmt, label in ((grouped.W6, "W6A8 ConvRot"), (grouped.W4, "W4A8 ConvRot")):
            with (patch.object(anima, "dit_shapes", return_value={a+".weight": (128, 128)}),
                  patch.object(anima, "adapter_shapes", return_value={})):
                save_file(fixture(a, kind=fmt)[0], self.path)
                part = anima.inspect("transformer", [self.path])
                self.assertEqual(report(part)["source"], {label: 1})
            with patch.object(krea, "dit_shapes", return_value={krea.dit_key(k+".weight"): (128, 128)}):
                save_file(fixture(k, kind=fmt)[0], self.path)
                part = krea.inspect("transformer", [self.path])
                self.assertEqual(report(part)["source"], {label: 1})

    def test_refuses_invalid_plane_width_group_codebook_or_nonfinite_scale(self):
        raw, _ = fixture(_QKV, rows=384)
        for change in ({".weight": torch.ones(384, 95, dtype=torch.int8)},
                       {".weight_codebook": torch.zeros(16)}, {".weight_correction": torch.zeros(1)},
                       {".weight_s_rel": torch.ones((384, 16))}):
            save_file(raw | {_QKV + k: v for k, v in change.items()}, self.path)
            with self.assertRaises(UserError):
                _headers([self.path], None)
        raw[_QKV+".weight_s_rel"].view(torch.uint8)[0, 0] = 127
        save_file(raw, self.path)
        _, layouts, aux = _headers([self.path], None)
        with self.assertRaisesRegex(UserError, "非有限"):
            list(tensors(dict(quantization=layouts, auxiliary=aux, shards=[self.path]), "transformer"))

    def test_every_code_and_e4m3_scale_with_unsigned_sign_bit_set(self):
        raw = torch.arange(256).view(1, 256).repeat(254, 1)
        lo = raw[:, ::2] % 16 + (raw[:, 1::2] % 16) * 16
        hi = ((raw % 64 // 16).reshape(254, -1, 4) * torch.tensor([1, 4, 16, 64])).sum(-1)
        packed = torch.cat((lo, hi), dim=1).char()
        ids = torch.arange(256, dtype=torch.uint8)
        relative = ids[ids % 128 != 127][:, None].repeat(1, 16).view(torch.float8_e4m3fn)
        result = unpack_w6(packed, relative)
        expected = ((raw % 64 - 32) * relative.float().repeat_interleave(16, 1)).round().clamp(-127, 127)
        self.assertTrue(torch.equal(result, expected))
