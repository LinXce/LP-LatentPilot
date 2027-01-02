"""Optional non-causal variable-length Flash Attention for MOSS joint tokens.

Only the collator certifies valid spans. No mask scans, downloads or JIT builds
during dispatch. A short numerical probe includes dQ/dK/dV before the first use.
"""

from importlib import import_module
from importlib.util import find_spec
from itertools import accumulate
from typing import NamedTuple

import torch
from torch.nn import functional as F


class Packed(NamedTuple):
    mask: torch.Tensor
    lengths: tuple[int, ...]
    indices: torch.Tensor
    offsets: torch.Tensor


def pack_spec(mask, lengths):
    # Reuse the unpadding map across all blocks, including checkpoint replay.
    width = max(lengths)
    offsets = torch.tensor([0, *accumulate(lengths)], device=mask.device, dtype=torch.int32)
    rows = torch.arange(sum(lengths), device=mask.device)
    gaps = torch.arange(len(lengths), device=mask.device) * width - offsets[:-1]
    indices = rows + torch.repeat_interleave(
        gaps, offsets.diff().long(), output_size=rows.numel())
    return Packed(mask, lengths, indices, offsets)


def packed_attention(op, q, k, v, spec):
    batch, heads, width, dim = q.shape
    def unpad(x):
        return x.transpose(1, 2).reshape(batch * width, heads, dim).index_select(0, spec.indices)

    result = op(unpad(q), unpad(k), unpad(v), spec.offsets, width)
    full = result.new_zeros(batch * width, heads, dim)
    full.index_copy_(0, spec.indices, result)
    return full.view(batch, width, heads, dim).transpose(1, 2)


class _BF16(torch.autograd.Function):
    """Thin training-only bridge to the optional, specialized FA2 build."""

    @staticmethod
    def forward(ctx, q, k, v, offsets, width, reuse=None):
        import lp_flash_bf16_128 as lib

        scale = 128 ** -.5
        hit = reuse.read() if reuse is not None else None
        if hit is not None:
            out, lse, rng = hit
        else:
            out, lse, _, rng = lib.varlen_fwd(q, k, v, None, offsets, offsets, None, None, None, None,
                                              width, width, 0., scale, False, False, -1, -1, 0., False, None)
            if reuse is not None:
                reuse.write(out, lse, rng)
        ctx.save_for_backward(q, k, v, out, lse, offsets, rng)
        ctx.width = width
        return out

    @staticmethod
    def backward(ctx, grad):
        import lp_flash_bf16_128 as lib

        q, k, v, out, lse, offsets, rng = ctx.saved_tensors
        dq, dk, dv, _ = lib.varlen_bwd(
            grad.contiguous(), q, k, v, out, lse, None, None, None, offsets, offsets, None,
            ctx.width, ctx.width, 0., 128 ** -.5, False, False, -1, -1, 0., False, None, rng)
        return (dq, dk, dv, None, None, None)[:len(ctx.needs_input_grad)]


def providers(device):
    if device.type != "cuda" or torch.version.hip:
        return
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return
    if torch.backends.cuda.is_flash_attention_available() and find_spec("torch.nn.attention.varlen"):
        yield "torch", lambda q, k, v, cu, n: import_module("torch.nn.attention.varlen").varlen_attn(
            q, k, v, cu, cu, n, n)
    if find_spec("flash_attn"):
        yield "flash_attn", lambda q, k, v, cu, n: import_module("flash_attn").flash_attn_varlen_func(
            q, k, v, cu, cu, n, n)
    if (major, minor) == (12, 0) and find_spec("lp_flash_bf16_128"):
        yield "fa2_sm120", _BF16.apply


def verify(op, device):
    with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        generator = torch.Generator(device=device).manual_seed(371)
        def draw():
            return torch.randn((2, 24, 133, 128), device=device, dtype=torch.bfloat16, generator=generator)

        qkv = tuple(draw().requires_grad_() for _ in range(3))
        grad = draw()
        grad[0, :, 97:] = 0
        mask = torch.arange(133, device=device)[None, :] < torch.tensor([[97], [133]], device=device)
        spec = pack_spec(mask[:, None, None, :], (97, 133))
        out = packed_attention(op, *qkv, spec)
        actual = torch.autograd.grad(out, qkv, grad)
        ref = F.scaled_dot_product_attention(*(t.float() for t in qkv), attn_mask=spec.mask)
        expected = torch.autograd.grad(ref, qkv, grad.float())
        errors = []
        for a, b in zip((out, *actual), (ref * mask[:, None, :, None], *expected), strict=True):
            errors.append((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6))
        return bool((torch.stack(errors) < .015).all())


class _Reuse:
    """Retain the packed result and normalizer only. Rebuild Q/K/V on replay."""

    def __init__(self, plan, state, spec):
        self.plan = plan
        self.slot, self.replaying = state
        self.key = (spec.lengths, spec.offsets.device)

    def read(self):
        if self.replaying and self.slot.get("key") == self.key:
            self.plan.replayed += 1
            return tuple(t.detach() if t is not None else None for t in self.slot["saved"])
        return None

    def write(self, *values):
        if not self.replaying:
            self.slot.update(key=self.key, saved=tuple(t.detach() if t is not None else None for t in values))
            self.plan.captured += 1

    def __call__(self, q, k, v, offsets, width):
        return _BF16.apply(q, k, v, offsets, width, self)


class FlashVarlen:
    def __init__(self, device):
        self.op = None
        self.provider = "unavailable"
        self.used = self.skipped = self.removed = 0
        self.reuse = False
        self.captured = self.replayed = 0
        for name, op in providers(device):
            try:
                if not verify(op, device):
                    self.provider = "mismatch"
                    continue
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, TypeError, AttributeError, ValueError, NotImplementedError):
                continue
            self.op, self.provider = op, name
            break

    def attend(self, q, k, v, spec):
        if (self.op and q.is_cuda and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and q.shape == k.shape == v.shape and q.shape[1] == 24 and q.shape[-1] == 128
                and q.shape[2] == max(spec.lengths) and q.shape[0] == len(spec.lengths)
                and torch.is_grad_enabled() and not torch.are_deterministic_algorithms_enabled()):
            op = self.op
            if self.reuse and self.provider == "fa2_sm120":
                from ..models.attention import extension_cache
                if state := extension_cache():
                    op = _Reuse(self, state, spec)
            out = packed_attention(op, q, k, v, spec)
            self.used += 1
            self.removed += q.shape[0] * q.shape[2] - spec.indices.numel()
            return out
        self.skipped += 1
        return None

    def summary(self):
        return dict(used=self.used, calls=self.used + self.skipped, removed_rows=self.removed,
                    captured=self.captured, replayed=self.replayed,
                    backend=self.provider, fallbacks={"layout": self.skipped} if self.skipped else {})
