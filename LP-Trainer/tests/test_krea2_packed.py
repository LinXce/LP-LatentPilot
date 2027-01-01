"""Krea 2 Comfy NVFP4 layout and adapter numerics with generated data only."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from lp_trainer.components.krea2.backbone import _items
from lp_trainer.components.krea2.nvfp4 import PackedProjection, enable_fast_decode
from lp_trainer.components.krea2.packed_headers import normalize
from lp_trainer.files import UserError
from lp_trainer.methods.lokr import LoKrLinear
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.methods.svd import base_weight
from lp_trainer.models.inputs import _headers


def fixture():
    # Encode the location of each scale independently using the 128-by-4 tile address.
    row = torch.arange(256)[:, None]
    group = torch.arange(8)[None, :]
    tile = (row // 128) * 2 + group // 4
    location = 512 * tile + (row % 32) * 16 + ((row // 32) % 4) * 4 + group % 4
    values = ((row * 3 + group * 17) % 127).byte()
    linear = torch.empty(values.numel(), dtype=torch.uint8)
    linear[location] = values
    packed = torch.arange(256 * 64).reshape(256, 64).byte()
    args = {"weight": packed, "tensor_scale": torch.tensor(0.00126),
            "block_scale": linear.view(256, 8).view(torch.float8_e4m3fn)}
    return args, values


def reference(dtype):
    src, groups = fixture()
    codes = src["weight"]
    halves = torch.stack([codes >> 4, codes % 16], dim=-1).reshape(256, 128)
    exponent = ((halves >> 1) % 4).float()
    sign = torch.where(halves >= 8, -1., 1.)
    value = torch.where(exponent > 0, (1 + (halves % 2) * .5) * (2. ** (exponent - 1)), (halves % 2) * .5)
    scale = groups.view(torch.float8_e4m3fn).to(dtype) * src["tensor_scale"].to(dtype)
    return (value * sign).to(dtype) * scale.repeat_interleave(16, dim=1)


class KreaPacked(unittest.TestCase):
    def test_all_codes_and_scale_tiles_match_sign_exponent_mantissa(self):
        src, logical = fixture()
        layer = PackedProjection(**src, dtype=torch.bfloat16)
        self.assertEqual((layer.in_features, layer.out_features), (128, 256))
        self.assertTrue(torch.equal(layer.block, logical))
        self.assertTrue(torch.equal(base_weight(layer, "cpu"), reference(torch.float32)))
        self.assertTrue(torch.equal(layer.matrix("cpu", torch.bfloat16), reference(torch.bfloat16)))
        self.assertEqual(layer.weight.numel(), 256 * 64)

    def test_frozen_int4_preserves_lora_and_lokr_gradient(self):
        src, _ = fixture()
        projection = PackedProjection(**src, dtype=torch.bfloat16)
        cases = (
            LoRALinear(projection, 2, 2, "cpu", 0.),
            LoKrLinear(projection, {"rank": 2, "factor": 4, "alpha": 2, "dropout": 0.}, "cpu"),
        )
        for layer in cases:
            x = torch.randn(1, 4, 128, requires_grad=True)
            result = layer(x)
            dense = torch.nn.functional.linear(x, reference(torch.float32))
            self.assertTrue(torch.equal(result, dense))
            result.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(any(p.grad.abs().max() > 0 for p in layer.parameters()))
            self.assertEqual(list(projection.parameters()), [])

    def test_metadata_formats_and_no_second_compression(self):
        src, _ = fixture()
        prefix = "model.diffusion_model.blocks.0.attn.wq"
        data = {prefix + ".weight": src["weight"], prefix + ".weight_scale": src["block_scale"],
                prefix + ".weight_scale_2": src["tensor_scale"]}
        info = {"format": "nvfp4", "group_size": 16, "orig_shape": [256, 128]}
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "generated.safetensors"
        for global_meta in (True, False):
            values, metadata = dict(data), {}
            if global_meta:
                metadata["_quantization_metadata"] = json.dumps({"layers": {prefix: info}})
            else:
                encoded = json.dumps(info).encode("utf8")
                values[prefix + ".comfy_quant"] = torch.tensor(list(encoded), dtype=torch.uint8)
            save_file(values, path, metadata=metadata)
            headers, quant, aux = _headers([path], None)
            normalize([path], headers, quant, aux)
            self.assertEqual(headers, {prefix + ".weight": ([256, 128], "QUANT")})
            part = dict(shards=[str(path)], quantization=quant, auxiliary=aux)
            (key, projection, rotation, extras), = _items(part, text=False, device="cpu", dtype=torch.float32)
            self.assertEqual((key, rotation, extras), ("transformer_blocks.0.attn.to_q.weight", 0, {}))
            self.assertIsInstance(projection, PackedProjection)
            self.assertTrue(torch.equal(projection.matrix("cpu", torch.float32), reference(torch.float32)))

    def test_invalid_or_unidentified_uint8_is_not_decoded(self):
        src, _ = fixture()
        with self.assertRaises(UserError):
            PackedProjection(**dict(src, tensor_scale=torch.tensor(float("nan"))), dtype=torch.float32)
        with self.assertRaises(UserError):
            PackedProjection(**dict(src, block_scale=torch.zeros(256, 4)), dtype=torch.float32)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "generated.safetensors"
        save_file({"blocks.0.attn.wq.weight": src["weight"]}, path)
        with self.assertRaisesRegex(UserError, "NVFP4"):
            normalize([path], *_headers([path], None))

    @unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                         and torch.cuda.is_bf16_supported(), "requires LP_TEST_CUDA=1 and a BF16 GPU")
    def test_bf16_cuda_decoder_and_input_gradient(self):
        device = torch.device("cuda")
        layer = PackedProjection(**fixture()[0], dtype=torch.bfloat16)
        if not enable_fast_decode(layer, device, lambda *a, **k: None):
            self.skipTest("Optional CUDA compiler unavailable")
        expected = reference(torch.bfloat16).to(device)
        for resident in (False, True):
            if resident:
                layer.to(device)
            self.assertTrue(torch.equal(layer.matrix(device, torch.bfloat16), expected))
            x = torch.randn(1, 3, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            grad = torch.autograd.grad(layer(x).sum(), x)[0]
            target = torch.autograd.grad(torch.nn.functional.linear(x, expected).sum(), x)[0]
            self.assertTrue(torch.equal(grad, target))
