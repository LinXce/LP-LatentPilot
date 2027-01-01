"""INT8 storage with exact BF16 compute. Never opt into W8A8 on this path."""
import os
import unittest
from unittest.mock import patch

import torch

from lp_trainer.models import int8_weight
from lp_trainer.models.quant import FrozenProjection


def projection(n=3072, k=2048, scalar=False):
    codes = torch.arange(-128, 128, dtype=torch.int8).repeat(n, k // 256)
    scale = torch.tensor(.000123) if scalar else (torch.arange(n).float()+1)/997
    return FrozenProjection(codes, scale=scale, rotation=256)


class Int8WeightPolicy(unittest.TestCase):
    def test_other_settings_do_not_probe_cuda(self):
        layer = projection()
        small = projection(512)
        with patch("torch.cuda.get_device_capability", side_effect=AssertionError):
            for opts in ({}, {"compute_mode": "fast_int8"}, {"compute_mode": "deterministic"},
                         {"compute_mode": "fast_bf16", "kernel_mode": "legacy"},
                         {"compute_mode": "fast_bf16", "int8_decode": "legacy"}):
                self.assertFalse(int8_weight.enable(layer, torch.device("cuda"), opts, self.fail, scope="transformer"))
            for dev, mod in (("cuda", small), ("cpu", layer)):
                count = int8_weight.enable(mod, torch.device(dev), {"compute_mode": "fast_bf16"},
                                           self.fail, scope="text_encoder")
                self.assertEqual(count, 0)
        self.assertIsNone(layer.int8_decoder)

    def test_compiler_failure_does_not_break_loading(self):
        layer = projection()
        messages = []
        with patch("torch.cuda.get_device_capability", return_value=(8, 9)), \
                patch.object(int8_weight, "program", side_effect=RuntimeError):
            n = int8_weight.enable(layer, torch.device("cuda:0"), {"compute_mode": "fast_bf16"},
                                   lambda event, **kw: messages.append(event), scope="transformer")
        self.assertEqual(n, 0)
        self.assertEqual(messages, ["warning"])
        self.assertIsNone(layer.int8_decoder)
        self.assertTrue(torch.equal(layer.matrix(torch.device("cpu"), torch.bfloat16),
                                    (layer.weight.float() * layer.scale).bfloat16()))


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and torch.cuda.is_bf16_supported(), "requires an explicitly selected CUDA device")
class Int8WeightAccelerated(unittest.TestCase):
    device = torch.device("cuda", 0)

    def bind(self, layer, text=False):
        observed = []
        mode = "fast_int8" if text else "fast_bf16"
        self.assertEqual(int8_weight.enable(layer, self.device, {"compute_mode": mode},
                         lambda name, **kw: observed.append(name),
                         scope="text_encoder" if text else "transformer"), 1)
        self.assertEqual(observed, ["int8_weight"])
        self.assertIsNotNone(layer.int8_decoder)

    def test_scalar_row_and_streamed_ragged_end(self):
        for n, k, scalar, compact in ((3073, 2048, True, False), (3073, 2048, False, False),
                                      (8193, 3072, False, True), (8193, 3072, True, True)):
            layer = projection(n, k, scalar=scalar)
            layer.low_vram = compact
            if not compact:
                layer.to(self.device)
            ref = layer.matrix(self.device, torch.bfloat16)
            self.bind(layer, compact)
            with patch.object(int8_weight.Decoder, "unpack", wraps=layer.int8_decoder.unpack) as op:
                trial = layer.matrix(self.device, torch.bfloat16)
            self.assertGreaterEqual(op.call_count, 2 if compact else 1)
            self.assertTrue(torch.equal(ref.view(torch.int16), trial.view(torch.int16)))

    def test_alignment_other_precision_and_cpu_fall_back(self):
        layer = projection()
        self.bind(layer)
        w = layer.weight.to(self.device)
        buf = torch.empty(w.numel()+1, device=self.device, dtype=w.dtype)
        layer.weight = buf[1:].view_as(w).copy_(w)
        with patch.object(int8_weight.Decoder, "unpack", side_effect=AssertionError):
            for dev, dtype in ((self.device, torch.bfloat16), (self.device, torch.float16),
                               (torch.device("cpu"), torch.float32)):
                self.assertTrue(torch.equal(layer.matrix(dev, dtype),
                                            (w.to(dev).float() * layer.scale.to(dev)).to(dtype)))

    def test_convrot_activation_and_input_gradient_follow_reference(self):
        layer = projection().to(self.device)
        x = torch.arange(65 * 2048, device=self.device).remainder(29).view(65, -1).bfloat16().requires_grad_()
        def pair():
            y = layer(x)
            return y, torch.autograd.grad(y, x, torch.ones_like(y))[0]
        before = pair()
        self.bind(layer)
        for ref, val in zip(before, pair()):
            self.assertTrue(torch.equal(ref.view(torch.int16), val.view(torch.int16)))
