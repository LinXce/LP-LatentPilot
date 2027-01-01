"""Synthetic Krea BF16 kernel and gradient equivalence. No model files required."""

import os
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lp_trainer.components.krea2 import fused
from lp_trainer.components.krea2.backbone import _coordinates
from lp_trainer.components.krea2.training import _use_fused_blocks
from lp_trainer.methods.lokr import LoKrLinear
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.models.residual import checkpoint_residual
from lp_trainer.runtime import training_math


def _rms(x, weight):
    return F.rms_norm(x.float(), (x.size(-1),), weight + 1., 1.e-5).to(x.dtype)


class _Projection(nn.Module):
    """Substitute shape-preserving slices/repeats for the 434M frozen parameters in one block."""

    bias = None

    def __init__(self, original):
        super().__init__()
        self.in_features, self.out_features = original.in_features, original.out_features

    def forward(self, x):
        if self.out_features > x.size(-1):
            x = x.repeat(1, 1, 3)
        return (x[..., :self.out_features] * .15).contiguous()


class KreaDispatch(unittest.TestCase):
    def test_opt_in_modes_and_diagnostic_fallback(self):
        with patch.dict(os.environ):
            os.environ.pop("LP_KREA2_FUSED", None)
            cuda, cpu = torch.device("cuda"), torch.device("cpu")
            for mode in ("fast_int8", "fast_bf16"):
                self.assertTrue(_use_fused_blocks(mode, torch.bfloat16, cuda))
            self.assertFalse(_use_fused_blocks("deterministic", torch.bfloat16, cuda))
            self.assertFalse(_use_fused_blocks("fast_bf16", torch.float32, cuda))
            self.assertFalse(_use_fused_blocks("fast_bf16", torch.bfloat16, cpu))
            os.environ["LP_KREA2_FUSED"] = "0"
            self.assertFalse(_use_fused_blocks("fast_int8", torch.bfloat16, cuda))

    def test_cpu_does_not_compile_or_select_raw_cuda_ops(self):
        self.assertFalse(fused.enable(None, torch.device("cpu"), self.fail))
        self.assertFalse(fused.eligible(None, torch.zeros(1, 2, 6144, dtype=torch.bfloat16), None, None))


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and torch.cuda.is_bf16_supported(), "requires LP_TEST_CUDA=1 and BF16 CUDA")
class KreaFused(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.kernels = fused._compile(cls.device)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[self.device.index]))
        torch.cuda.manual_seed(219)

    def values(self, *shape):
        return torch.randn(*shape, device=self.device, dtype=torch.bfloat16, requires_grad=True)

    def compare(self, native, fast, *inputs):
        grad = torch.randn_like(native)
        ordinary = torch.autograd.grad(native, inputs, grad)
        accelerated = torch.autograd.grad(fast, inputs, grad)
        for ref, actual in zip((native, *ordinary), (fast, *accelerated), strict=True):
            relative = (ref.float() - actual.float()).norm() / ref.float().norm().clamp_min(1.e-6)
            self.assertLess(relative.item(), 0.0005)
            torch.testing.assert_close(ref, actual, rtol=.04, atol=.02)

    def test_grouped_attention_matches_expanded_with_optional_padding(self):
        processor = SimpleNamespace(_attention_backend=None, _parallel_config=None)
        attn = SimpleNamespace(num_heads=48, num_kv_heads=12, processor=processor)
        q, k, v = (self.values(2, 137, n, 128) for n in (48, 12, 12))
        pad = torch.ones((2, 1, 1, 137), device=self.device, dtype=torch.bool)
        pad[0, :, :, -17:] = False
        for mask in (None, pad):
            with patch.object(torch, "_fused_sdp_choice", None, create=True):
                ref = fused._attention(attn, q, k, v, mask)
            got = fused._attention(attn, q, k, v, mask)
            grad = self.values(*got.shape).detach()
            ref_grads = torch.autograd.grad(ref, (q, k, v), grad)
            got_grads = torch.autograd.grad(got, (q, k, v), grad)
            for actual, expected in zip((got, *got_grads), (ref, *ref_grads), strict=True):
                error = (actual.float() - expected.float()).norm() / expected.float().norm()
                self.assertLess(error.item(), .01)

        # A custom Diffusers backend always receives the original layout.
        processor._attention_backend = "custom"
        with (patch.object(torch, "_fused_sdp_choice", side_effect=AssertionError, create=True),
              patch("diffusers.models.attention_dispatch.dispatch_attention_fn") as dispatch):
            fused._attention(attn, q, k, v, pad)
            self.assertEqual(dispatch.call_args.kwargs["backend"], "custom")
            self.assertIs(dispatch.call_args.kwargs["attn_mask"], pad)
            torch.testing.assert_close(dispatch.call_args.args[1], k.repeat_interleave(4, dim=2))
        processor._attention_backend = None
        with patch.object(torch, "_fused_sdp_choice", side_effect=torch.cuda.OutOfMemoryError, create=True):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                fused._attention(attn, q, k, v, pad)

    def test_batched_modulation_including_zero_rows(self):
        for section in (0, 3):
            x = self.values(2, 11, 6144)
            with torch.no_grad():
                x[0, 0].zero_()
            weight = torch.randn(6144, device=self.device)
            mod = torch.randn(2, 1, 6, 6144, device=self.device, dtype=x.dtype)
            native = (1. + mod[..., section, :]) * _rms(x, weight) + mod[..., section + 1, :]
            fast = fused._Modulated.apply(x, weight, mod, section, self.kernels["mod"])
            self.compare(native, fast, x)

    def test_interleaved_query_key_rotation_and_tail_warps(self):
        from diffusers.models.embeddings import apply_rotary_emb

        for heads in (48, 12):
            x = self.values(3, 11, heads, 128)
            weight = torch.randn(128, device=self.device)
            angles = torch.randn(11, 64, device=self.device).repeat_interleave(2, -1)
            cos, sin = angles.cos(), angles.sin()
            native = apply_rotary_emb(_rms(x, weight), (cos, sin), sequence_dim=1)
            fast = fused._Rotary.apply(x, weight, cos, sin, self.kernels["rope"])
            self.compare(native, fast, x)

    def test_split_gate_in_both_branches(self):
        for silu, fn in enumerate((torch.sigmoid, F.silu)):
            gate = self.values(2, 5, 6191)
            value = self.values(*gate.shape)
            for left, right in ((True, True), (True, False), (False, True)):
                gate.requires_grad_(left)
                value.requires_grad_(right)
                inputs = tuple(t for t in (gate, value) if t.requires_grad)
                self.compare(fn(gate) * value, fused._Gated.apply(gate, value, silu, self.kernels["gate"]),
                             *inputs)

    def test_early_release_of_rotated_ffn_keeps_forward_and_input_gradients(self):
        def linear():
            return nn.Linear(6144, 256, bias=False, device=self.device, dtype=torch.bfloat16).requires_grad_(False)

        down = FrozenProjection(torch.randint(-100, 100, (6144, 256), dtype=torch.int8),
                                scale=torch.full((6144,), .0001), rotation=256)
        ff = SimpleNamespace(up=linear(), gate=linear(), down=down)
        block = SimpleNamespace(ff=ff, norm2=SimpleNamespace(weight=torch.zeros(6144, device=self.device)))
        x = self.values(2, 17, 6144).detach().requires_grad_()
        mod = self.values(2, 1, 6, 6144).detach() * .25
        dy = torch.randn_like(x)

        def run():
            y = fused._feed(block, self.kernels, x, mod)
            return y.detach(), torch.autograd.grad(y, x, dy)[0]

        ref = run()
        # The checkpoint still records the two 16K FFN branches. Only the
        # frozen output (scaled down for this test) can avoid forward replay.
        feed = partial(fused._feed, block, self.kernels)
        with patch.object(down, "forward", wraps=down.forward) as call:
            y = checkpoint_residual(feed, x, mod, down=down, addcmul=False, preserve_rng_state=False)
            grad = torch.autograd.grad(y, x, dy)[0]
            self.assertEqual(call.call_count, 1)
        torch.testing.assert_close((y, grad), ref, rtol=0, atol=0)
        down.low_vram = True
        with patch.object(down, "forward", wraps=down.forward) as call:
            actual = run()
            self.assertTrue(call.call_args.kwargs["pre_rotated"])
        for got, target in zip(actual, ref, strict=True):
            self.assertTrue(torch.equal(got, target))
        with down.register_forward_pre_hook(lambda *args: None), patch.object(down, "forward", wraps=down.forward) as call:
            run()
            self.assertFalse(call.call_args.kwargs.get("pre_rotated"))

    def test_partial_blocks_checkpointing_mask_dropout_and_cpu_offload(self):
        from diffusers.models.transformers.transformer_krea2 import Krea2RotaryPosEmbed, Krea2TransformerBlock

        with torch.device("meta"):
            block = Krea2TransformerBlock(6144, 16384, 48, 12, 1.e-5)
        for name, layer in list(block.named_modules()):
            if isinstance(layer, nn.Linear):
                block.set_submodule(name, _Projection(layer))
        block.to_empty(device=self.device).requires_grad_(False).train()
        for p in block.parameters():
            p.normal_(std=.12)
        block.scale_shift_table = nn.Parameter(block.scale_shift_table.bfloat16(), requires_grad=False)
        angles = Krea2RotaryPosEmbed(1000, (32, 48, 48))(_coordinates(5, 3, 4, self.device))
        x = self.values(2, 17, 6144).detach()
        time = self.values(2, 1, 6 * 6144).detach() * .25
        mask = torch.ones(2, 1, 1, 17, dtype=torch.bool, device=self.device)
        mask[0, ..., 3:5] = False
        self.assertTrue(fused.eligible(block, x, time, angles))
        self.assertFalse(fused.eligible(block, x, time.clone().requires_grad_(), angles))
        grad = torch.randn_like(x)

        def run(fn, split=False):
            torch.cuda.manual_seed(42)
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                result = (fn(x, time, angles, mask, split_rng=True) if split else
                          checkpoint(fn, x, time, angles, mask, use_reentrant=False, preserve_rng_state=True))
            trainable = [p for p in block.parameters() if p.requires_grad]
            return result.detach(), *torch.autograd.grad(result, trainable, grad)

        with training_math(True):
            for name in ("attn.to_q", "attn.to_gate", "ff.gate", "ff.up"):
                original = block.get_submodule(name)
                if name.startswith("ff."):
                    opts = dict(rank=4, alpha=4, factor=4, dropout=.1)
                    adapter = LoKrLinear(original, opts, self.device)
                else:
                    adapter = LoRALinear(original, 4, 4, self.device, .1)
                with torch.no_grad():
                    for p in adapter.parameters():
                        p.normal_(std=.01)
                block.set_submodule(name, adapter)
                regular = run(block)
                optimized = run(partial(fused.forward, block, self.kernels))
                compact = run(partial(fused.forward, block, self.kernels), split=True)
                for actual, ref in zip(compact, optimized, strict=True):
                    torch.testing.assert_close(actual, ref, rtol=.01, atol=.001)
                for ref, actual in zip(regular, optimized, strict=True):
                    relative = (ref.float() - actual.float()).norm() / ref.float().norm().clamp_min(1.e-9)
                    self.assertLess(relative.item(), .01, name)
                self.assertTrue(all(p.abs().max() > 0 for p in optimized[1:]))
                block.set_submodule(name, original)


if __name__ == "__main__":
    unittest.main()
