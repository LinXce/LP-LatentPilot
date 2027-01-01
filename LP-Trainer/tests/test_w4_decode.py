"""W4A8/W6A8 fused decode, compact host copies, metadata checks and fallbacks."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

from lp_trainer.components.moss_image.memory import _layers
from lp_trainer.files import UserError
from lp_trainer.models import w4_decode, w4_transfer
from lp_trainer.models.formats import open_header, quantized_headers
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.models.weights import tensors


def projection(rows=256, cols=128, *, compact=False):
    data = torch.arange(rows * cols // 2, dtype=torch.int32).view(rows, cols // 2).to(torch.int8)
    scale = (torch.arange(rows, dtype=torch.float32) + 1) / (rows * 247)
    relative = (torch.arange(rows * (cols // 16)) % 127).byte().view(rows, -1).view(torch.float8_e4m3fn)
    bins = (torch.arange(16, dtype=torch.float32) - 7.375) * .1875
    m = FrozenProjection(data, scale=scale, rotation=16, relative=relative, levels=bins)
    m.low_vram = compact
    return m


def six_bit(rows, cols, *, compact=False):
    generator = torch.Generator().manual_seed(237)
    data = torch.randint(-128, 128, (rows, cols*3//4), generator=generator, dtype=torch.int8)
    rel = torch.randint(0, 127, (rows, cols//16), generator=generator, dtype=torch.uint8)
    m = FrozenProjection(data, scale=torch.rand(rows, generator=generator), rotation=64,
                         relative=rel.view(torch.float8_e4m3fn))
    m.low_vram = compact
    return m


class W4Formats(unittest.TestCase):
    def test_mixed_decode_can_fall_back_independently(self):
        four, six, other = projection(), six_bit(123, 128), six_bit(134, 256)
        other.relative = other.relative.float()
        model = nn.ModuleList([four, six, other])
        events = []
        good = w4_decode.Decoder(None, torch.empty(0), bits=6)
        with patch("torch.cuda.get_device_capability", return_value=(8, 9)), \
                patch.object(w4_decode, "program", side_effect=[ValueError(), good]):
            n = w4_decode.enable(model, torch.device("cuda:0"), dict(compute_mode="fast_bf16"),
                                 lambda k, **p: events.append(k), scope="transformer")
        self.assertEqual(n, 1)
        self.assertEqual(events, ["warning", "w6a8_decode"])
        self.assertIsNone(four.w4_decoder)
        self.assertEqual(six.w4_decoder.bits, 6)
        self.assertIsNone(other.w4_decoder)

    def test_staging_uses_measured_headroom_and_both_slots(self):
        mib = 2**20
        usable = (2*1024 + 800) * mib
        def choice(gpu, host):
            return w4_transfer.capacity(gpu * mib, host, 800*mib, 96*mib) // mib
        self.assertEqual(choice(612, usable+8*mib), 4)
        self.assertEqual(choice(612, usable+8*mib-1), 2)
        self.assertEqual(choice(611, usable+8*mib), 2)
        self.assertEqual(choice(354, usable+4*mib), 2)
        self.assertEqual(choice(354, usable+4*mib-1), 0)
        self.assertEqual(choice(353, usable+4*mib), 0)
        self.assertEqual(choice(0, 0), 0)

    def test_failed_host_allocation_and_manual_disable_are_safe(self):
        layer = projection(2049, 1536, compact=True)
        options = dict(low_vram=True)
        with (patch.object(w4_transfer, "available_host_bytes", return_value=6*2**30),
              patch("torch.cuda.mem_get_info", return_value=(2**30, 2**31)),
              patch.object(w4_transfer, "Staging", side_effect=MemoryError) as allocate):
            self.assertIsNone(w4_transfer.prepare([layer], None, dict(options, weight_prefetch="off")))
            self.assertIsNone(w4_transfer.prepare([layer], None, {}))
            self.assertIsNone(w4_transfer.prepare([layer], None, options))
            allocate.assert_called_once_with(4 * 2**20)

    def test_text_precision_excludes_unused_vision_vocab_norms_and_logits(self):
        from lp_trainer.models.inputs import inspect_part
        from lp_trainer.models.projection_storage import report

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = root / "config.json"
        cfg.write_text(json.dumps(dict(model_type="qwen3_5_text", vocab_size=16, hidden_size=8)))
        path = root / "text.safetensors"
        save_file({"model.language_model.embed_tokens.weight": torch.zeros(16, 8),
                   "model.language_model.norm.weight": torch.ones(8),
                   "model.language_model.layers.1.norm.weight": torch.ones(8),
                   "model.language_model.layers.1.proj.weight": torch.ones(8, 8, dtype=torch.bfloat16),
                   "model.visual.layers.0.proj.weight": torch.ones(8, 8),
                   "lm_head.weight": torch.zeros(16, 8)}, path)
        text = inspect_part("text_encoder", [cfg, path])
        info = report({"projection_formats": {"FP16": 3}}, text=text)
        self.assertEqual(info, dict(count=3, source={"FP16": 3}, text_source={"BF16": 1}))

    def write(self, bad=None):
        m = projection(128, 128)
        if bad == "levels":
            m.levels[2] = float("nan")
        if bad == "relative":
            m.relative.view(torch.uint8)[-1, -1] = 255
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "w4.safetensors"
        key = "layers.0.proj.q."
        meta = json.dumps(dict(format="asym_w4a8_int8", group_size=16, convrot_groupsize=16)).encode()
        save_file({key+"weight": m.weight, key+"weight_s_rel": m.relative,
                   key+"weight_s_channel": m.scale, key+"weight_codebook": m.levels,
                   key+"comfy_quant": torch.tensor(list(meta), dtype=torch.uint8)}, path)
        with open_header(path) as f:
            layouts, aux = quantized_headers(f)
        return dict(config=dict(dim=128, ffn_dim=256, num_layers=1),
                    quantization=layouts, shards=[path], auxiliary=aux)

    def test_default_rotation_uniform_codes_and_legacy_group_bytes(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "uniform.safetensors"
        key = "layers.0.proj.q."
        m = projection(64, 256)
        tags = dict(format="asym_w4a8_int8")
        data = {key+"weight": m.weight, key+"weight_s_rel": m.relative.view(torch.uint8),
                key+"weight_s_channel": m.scale}
        for params, rotation in (({}, 256), ({"convrot_groupsize": 64, "group_size": 16}, 64)):
            meta = json.dumps(dict(tags, params=params)).encode()
            save_file(data | {key+"comfy_quant": torch.tensor(list(meta), dtype=torch.uint8)}, path)
            with open_header(path) as f:
                layouts, aux = quantized_headers(f)
            part = dict(shards=[path], quantization=layouts, auxiliary=aux)
            (_name, w, size, extras), = list(tensors(part, "transformer"))
            dec = FrozenProjection(w, rotation=size, **extras)
            self.assertEqual(dec.rotation, rotation)
            self.assertEqual(dec.relative.dtype, torch.float8_e4m3fn)
            self.assertTrue(torch.equal(dec.levels, torch.arange(-8, 8, dtype=torch.float32)))
            raw = m.weight.view(torch.uint8)
            values = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(64, 256).float() - 8
            ref = (values * m.relative.float().repeat_interleave(16, 1)).round().clamp(-127, 127) * m.scale
            self.assertTrue(torch.equal(dec.matrix(torch.device("cpu"), torch.float32), ref))

    def test_accounting_counts_half_byte_weights_and_real_side_tensors(self):
        part = self.write()
        items = list(tensors(part, "transformer"))
        self.assertEqual(len(items), 1)
        dense = _layers({"config": part["config"]}, 2, "native")[0]
        packed = _layers(part, 2, "native")[0]
        expected = dense - 2*128*128 + sum(v.nbytes for v in projection(128).buffers())
        self.assertEqual(packed, expected)

    def test_nonfinite_codebook_or_group_fails_before_gpu(self):
        for key in ("levels", "relative"):
            with self.subTest(key=key), self.assertRaisesRegex(UserError, "非有限"):
                list(tensors(self.write(key), "transformer"))

    def test_fallback_for_legacy_modes_and_unsupported_groups(self):
        m = projection()
        self.assertTrue(w4_decode._supported(m))
        for options in ({"compute_mode": "deterministic"},
                        {"compute_mode": "fast_int8", "kernel_mode": "legacy"}):
            self.assertEqual(0, w4_decode.enable(m, torch.device("cuda"), options, self.fail,
                                               scope="transformer"))
        m.relative = m.relative[:, :4].contiguous()
        self.assertFalse(w4_decode._supported(m))

    def test_rejected_program_keeps_reference_path(self):
        m, msgs = projection(), []
        with patch("torch.cuda.get_device_capability", return_value=(8, 6)), \
                patch.object(w4_decode, "program", side_effect=ValueError("rounding")):
            n = w4_decode.enable(m, torch.device("cuda:0"), {"compute_mode": "fast_bf16"},
                                 lambda k, **p: msgs.append(k), scope="text_encoder")
        self.assertEqual(n, 0)
        self.assertEqual(msgs, ["warning"])
        self.assertIsNone(m.w4_decoder)


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and torch.cuda.is_bf16_supported(), "requires an explicitly selected CUDA device")
class W4Accelerated(unittest.TestCase):
    def test_mixed_convrot_qkv_share_only_the_forward_rotation(self):
        from lp_trainer.models import cuda_ops, int8_ops

        dev = torch.device("cuda", 0)
        modules = nn.ModuleList([six_bit(512, 512), projection(512, 512), six_bit(512, 512)]).to(dev)
        for m in modules:
            m.rotation = 256
        self.assertEqual(w4_decode.enable(modules, dev, dict(compute_mode="fast_bf16"),
                                         lambda *a, **kw: None, scope="transformer"), 3)
        x = torch.randn(2, 47, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
        dy = tuple(torch.randn_like(x) for _ in modules)
        ref = tuple(m(x) for m in modules)
        dx = torch.autograd.grad(ref, x, dy)[0]
        with patch.object(int8_ops, "rotate_groups", wraps=int8_ops.rotate_groups) as rotate:
            with cuda_ops.share_input(x):
                actual = tuple(m(x) for m in modules)
        self.assertEqual(rotate.call_count, 1)
        for a, b in zip(ref, actual, strict=True):
            self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))
        self.assertTrue(torch.equal(dx.view(torch.int16), torch.autograd.grad(actual, x, dy)[0].view(torch.int16)))

    def test_six_bit_mixed_staging_and_resident_gradients(self):
        dev = torch.device("cuda", 0)
        modules = nn.ModuleList([six_bit(129, 256).to(dev), six_bit(257, 512),
                                 six_bit(1547, 1536, compact=True), projection(255, 256, compact=True)])
        x = torch.randn(23, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(23, 129, device=dev, dtype=torch.bfloat16)
        def probe():
            y = modules[0](x)
            return y.detach(), torch.autograd.grad(y, x, dy)[0]
        before = probe()
        weights = [m.matrix(dev, torch.bfloat16) for m in modules]
        staging = w4_transfer.Staging(96 * 1024)
        events = []
        with patch.object(w4_transfer, "prepare", return_value=staging) as prepare:
            n = w4_decode.enable(modules, dev, dict(compute_mode="fast_bf16", low_vram=True),
                                 lambda k, **p: events.append((k, p)), scope="text_encoder")
        self.assertEqual(n, 4)
        prepare.assert_called_once()
        self.assertEqual(sum(p["pinned_bytes"] for k, p in events), 2 * staging.size)
        self.assertEqual([k for k, _ in events], ["w4a8_decode", "w6a8_decode"])
        for m, expected in zip(modules, weights, strict=True):
            self.assertIs(m.w4_decoder.staging, staging)
            self.assertTrue(torch.equal(m.matrix(dev, torch.bfloat16).view(torch.int16), expected.view(torch.int16)))
        for result, expected in zip(probe(), before, strict=True):
            self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))

    def test_alternating_streams_share_host_ring_and_recover_after_partial_fallback(self):
        dev = torch.device("cuda", 0)
        m = projection(2049, 1536, compact=True)
        expected = m.matrix(dev, torch.bfloat16)
        torch.cuda.synchronize()
        stage = w4_transfer.Staging(512 * 1024)
        decoder = w4_decode.program(dev)
        self.assertIsNone(decoder.staging)
        m.w4_decoder = decoder._replace(staging=stage)
        def check():
            actual = m.matrix(dev, torch.bfloat16)
            self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
        for stream in (torch.cuda.Stream(dev), torch.cuda.Stream(dev)):
            with torch.cuda.stream(stream):
                check()
        # First slice succeeded. The next allocation has to fail locally,
        # keeping all completed rows and retrying the rest in smaller chunks.
        original = stage.upload
        attempts = []
        def interrupted(w, r, device):
            attempts.append(True)
            if len(attempts) == 1:
                return original(w, r, device)
            with patch.object(torch.Tensor, "to", side_effect=torch.cuda.OutOfMemoryError()):
                return original(w, r, device)
        with patch.object(stage, "upload", side_effect=interrupted):
            check()
            self.assertTrue(stage.disabled)
            check()
            self.assertEqual(len(attempts), 2)
        self.assertIsNone(w4_decode.program(dev).staging)

    def test_resident_offloaded_and_chunked_matrices_are_identical(self):
        device = torch.device("cuda", 0)
        modules = nn.ModuleList([projection(257, 128).to(device), projection(129, 256),
                                 projection(2049, 1536, compact=True)])
        runtime = {"compute_mode": "fast_bf16"}
        with torch.cuda.stream(torch.cuda.Stream(device)):
            baseline = [m.matrix(device, torch.bfloat16) for m in modules]
            self.assertEqual(w4_decode.enable(modules, device, runtime, lambda *a, **p: None,
                                             scope="text_encoder"), 3)
            for m, expected in zip(modules, baseline, strict=True):
                actual = m.matrix(device, torch.bfloat16)
                self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
                self.assertEqual(m.matrix(device, torch.float32).dtype, torch.float32)

    def test_forward_and_input_gradient_match_after_host_migration(self):
        device = torch.device("cuda", 0)
        layer = projection(256, 256).to(device)
        x = torch.linspace(-1, 1, 512, device=device).bfloat16().view(2, 256).requires_grad_()
        def probe():
            out = layer(x)
            return out.detach(), torch.autograd.grad(out.sum(), x)[0]
        ref = probe()
        self.assertEqual(w4_decode.enable(layer, device, dict(compute_mode="fast_int8"),
                                         lambda *a, **p: None, scope="transformer"), 1)
        layer.weight, layer.relative = layer.weight.cpu(), layer.relative.cpu()
        for a, b in zip(ref, probe(), strict=True):
            self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))
