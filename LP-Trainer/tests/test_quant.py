import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

from lp_trainer.files import UserError
from lp_trainer.models.formats import vae_key
from lp_trainer.models.inputs import _headers
from lp_trainer.models.quant import FrozenProjection, compress, rotate_groups, unpack_w4
from lp_trainer.models.weights import assign


def record(**items):
    return torch.tensor(list(json.dumps(items).encode()), dtype=torch.uint8)


class QuantTests(unittest.TestCase):
    def test_nested_comfy_rotation_precedence_conflict_and_component_cache(self):
        from lp_trainer.files import fingerprint
        from lp_trainer.models.inventory import component_digest

        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "nested.safetensors"
        layer = "layers.0.proj.q"
        key = layer + ".weight"
        weights = torch.arange(256, dtype=torch.int8).view(16, 16)
        data = {key: weights, key + "_scale": torch.tensor(.25)}
        nested = dict(convrot=True, convrot_groupsize=4)
        meta = {"_quantization_metadata": json.dumps({"layers": {layer: {"params": nested}}})}
        save_file(data, path, metadata=meta)
        _, layouts, aux = _headers([path], None)
        self.assertEqual(layouts[key]["rotation"], 4)
        identity = dict(files=[{"sha256": "abc"}], quantization=layouts)
        self.assertNotEqual(component_digest(identity), fingerprint(["abc"]))
        model = nn.Module()
        model.layers = nn.ModuleList([nn.Module()])
        model.layers[0].proj = nn.ModuleDict({"q": nn.Linear(16, 16, False)})
        assign(model, dict(shards=[path], quantization=layouts, auxiliary=aux), "transformer", dtype=torch.float32)
        ref = rotate_groups(weights.float() * .25, 4)
        self.assertTrue(torch.equal(model.layers[0].proj.q(torch.eye(16)), ref.T))
        data[layer + ".comfy_quant"] = record(convrot=False, params=nested)
        save_file(data, path)
        _, layouts, _ = _headers([path], None)
        self.assertEqual(layouts[key]["rotation"], 0)
        self.assertEqual(component_digest(dict(identity, quantization=layouts)), fingerprint(["abc"]))
        save_file(data, path, metadata=meta)
        with self.assertRaisesRegex(UserError, "冲突"):
            _headers([path], None)
        for bad in (dict(params=False), dict(params=dict(convrot=True, convrot_groupsize=0)),
                    dict(params={"convrot": 1})):
            save_file(data | {layer + ".comfy_quant": record(**bad)}, path)
            with self.assertRaises(UserError):
                _headers([path], None)

    def test_plain_fp8_state_falls_back_to_verified_tensor_conversion(self):
        raw = torch.arange(32, dtype=torch.uint8).reshape(4, 8)
        weight = raw.view(torch.float8_e4m3fn)
        scale = torch.tensor([[0.125]])
        layer = FrozenProjection(weight, scale=scale)
        # A legacy decoder tuple cannot validate this projection's current device.
        layer.fp8_decoder = (self.fail, torch.empty(256))
        for dtype in (torch.float32, torch.bfloat16):
            expected = (weight.float() * scale).to(dtype)
            torch.testing.assert_close(layer.matrix(raw.device, dtype), expected, atol=0, rtol=0)

    def test_scaled_fp8_chunk_tail_matches_dense_without_changing_source(self):
        from lp_trainer.models import fp8_decode

        # Exercise both sides of the 2**22-element chunk boundary.
        raw = torch.randint(0, 256, (1025, 4096), dtype=torch.uint8)
        original = raw.clone()
        weight = raw.view(torch.float8_e4m3fn)
        for rows in (1, len(raw)):
            scale = torch.linspace(.01, 1., rows).view(-1, 1)
            layer = FrozenProjection(weight, scale=scale)
            self.assertEqual(fp8_decode.enable(layer, raw.device, self.fail), 0)
            for dtype in (torch.float32, torch.bfloat16):
                expected = (weight.float() * scale).to(dtype)
                actual = layer.matrix(raw.device, dtype)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
            self.assertTrue(torch.equal(raw, original))

    def test_group_orientation_and_projection_gradient(self):
        x = torch.tensor([[1., 2., 3., 4.]])
        torch.testing.assert_close(rotate_groups(x, 4), torch.tensor([[1., 2., 3., 4.]]))
        torch.testing.assert_close(rotate_groups(torch.eye(4)[0], 4),
                                   torch.tensor([0.5, 0.5, 0.5, -0.5]))
        for width in (16, 256):
            tensor = torch.randn(9, width * 2)
            torch.testing.assert_close(rotate_groups(rotate_groups(tensor, width), width),
                                       tensor, rtol=1e-5, atol=3e-6)
        codes = torch.randint(-127, 127, (16, 64), dtype=torch.int8)
        scale = torch.rand(16, 1) * .01
        layer = FrozenProjection(codes, rotation=16, scale=scale)
        dense = rotate_groups(codes.float() * scale, 16)
        x = torch.randn(1, 7, 64, requires_grad=True)
        out = layer(x)
        torch.testing.assert_close(out, x @ dense.T, rtol=1e-5, atol=2e-6)
        grad = torch.randn_like(out)
        out.backward(grad)
        torch.testing.assert_close(x.grad, grad @ dense, rtol=1e-5, atol=2e-6)
        self.assertFalse(list(layer.parameters()))

    def test_packed_w4_and_embedding(self):
        codes = torch.tensor([[0x21, -1, 0, 0x5a]], dtype=torch.int8)
        levels = torch.arange(16.) - 8
        relative = torch.tensor([[1., 2.]])
        expected = torch.tensor([[-7., -6., 7., 7., -16., -16., 4., -6.]])
        torch.testing.assert_close(unpack_w4(codes, relative, levels), expected)
        layer = FrozenProjection(codes, relative=relative, levels=levels, scale=torch.tensor(0.5))
        torch.testing.assert_close(layer(torch.eye(8)), expected.T * 0.5)
        emb = FrozenProjection(expected.to(torch.int8), scale=torch.tensor([.25]), embedding=True,
                               dtype=torch.float32, rotation=4)
        torch.testing.assert_close(emb(torch.tensor([0])), rotate_groups(expected * .25, 4))

    def test_row_storage(self):
        for dtype, tol in (("int8", .02), ("fp8", .17)):
            source = torch.randn(32, 128).clamp_(-3, 3)
            source[0] = 0
            codes, scale = compress(source, dtype)
            result = FrozenProjection(codes, scale=scale).matrix("cpu", torch.float32)
            self.assertEqual(codes.element_size(), 1)
            torch.testing.assert_close(result, source, atol=tol, rtol=0)

    def test_fused_scale_split_and_invalid_formats(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "test.safetensors"
            qkv = torch.randint(-127, 127, (12, 4), dtype=torch.int8)
            scale = torch.arange(1, 13).float().view(12, 1)
            data = {"layers.0.proj.qkv.weight": qkv, "layers.0.proj.qkv.weight_scale": scale,
                    "layers.0.proj.qkv.comfy_quant": record(format="int8_tensorwise")}
            save_file(data, file)
            _, layouts, aux = _headers([file], None)
            model = nn.Module()
            model.layers = nn.ModuleList([nn.Module()])
            model.layers[0].proj = nn.ModuleDict({k: nn.Linear(4, 4, False) for k in "qkv"})
            assign(model, {"shards": [file], "quantization": layouts, "auxiliary": aux},
                   "transformer", dtype=torch.float32)
            y = torch.cat([layer(torch.eye(4)) for layer in model.layers[0].proj.values()], -1)
            torch.testing.assert_close(y, (qkv * scale).T)
            data["layers.0.proj.qkv.weight_scale"] = scale[:4]
            save_file(data, file)
            with self.assertRaisesRegex(UserError, "形状"):
                _headers([file], None)

    def test_flux2_vae_mapping(self):
        expected = {
            "decoder.up.3.block.0.nin_shortcut.weight": "decoder.up_blocks.0.resnets.0.conv_shortcut.weight",
            "encoder.mid.attn_1.proj_out.bias": "encoder.mid_block.attentions.0.to_out.0.bias",
            "decoder.post_quant_conv.weight": "post_quant_conv.weight",
        }
        for key, mapped in expected.items():
            self.assertEqual(vae_key(key), mapped)
            self.assertEqual(vae_key(mapped), mapped)
