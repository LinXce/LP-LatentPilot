"""SiTU + row encoding for MOSS FFN adapters, with the original BF16 derivative."""
from collections import Counter
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from ..models import cuda_ops
from ..models.cuda_sources import SITU
from ..models.int8_sources import QUANTIZE16
from ..models.nvrtc import compile_kernel
from ..models.quant import FrozenProjection
from ..models.residual import has_hooks
from .hardware import indexed_device

# Each CTA owns one token. Read both halves once. Keep the activation's BF16
# rounding before optional ConvRot, and the rotated BF16 rounding before INT8.
_SOURCE = QUANTIZE16 + SITU + r"""
extern "C" __global__ void __launch_bounds__(512) lp_moss_gate(
        const uint4 *packed, uint4 *out, uint4 *codes, float *steps, int rotate) {
    int t = threadIdx.x, src = blockIdx.x * 2048 + 2*t, dst = blockIdx.x * 1024 + 2*t;
    float v[16];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint4 h = packed[src + j], g = packed[src + 1024 + j];
        unsigned a[4] = {h.x, h.y, h.z, h.w}, b[4] = {g.x, g.y, g.z, g.w};
        unsigned y[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            unsigned lo = situ_bf(a[p], b[p]);
            unsigned hi = situ_bf(a[p] >> 16, b[p] >> 16);
            y[p] = lo | (hi << 16);
            v[8*j + 2*p] = read_bf(lo);
            v[8*j + 2*p+1] = read_bf(hi);
        }
        out[dst + j] = make_uint4(y[0], y[1], y[2], y[3]);
    }
    if (rotate) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) v[k] *= .0625f;
        rotate_group(v);
    }
    quantize16(v, codes, steps);
}
"""


@lru_cache(maxsize=8)
def _compile(device):
    with torch.cuda.device(device):
        return compile_kernel(_SOURCE, "lp_moss_gate")


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kernels, base, plan, encoding=None):
        ctx.encoding = encoding
        rows = x.numel() // 16384
        y = x.new_empty((*x.shape[:-1], 8192))
        codes = x.new_empty((rows, 8192), dtype=torch.int8)
        steps = x.new_empty((rows, 1), dtype=torch.float32)
        plan.kernel(grid=(rows, 1, 1), block=(512, 1, 1),
                    args=[x, y, codes, steps, int(bool(base.rotation))])
        # Count before non-reentrant checkpoint replay can return early.
        plan.used += 1
        if base.rotation:
            plan.rotated += 1
            if plan.track_rotation and (report := getattr(base, "rotation_plan", None)):
                report.used += 1
        ctx.save_for_backward(x)
        ctx.kernel = kernels["gate_grad"]
        ctx.mark_non_differentiable(codes, steps)
        ctx.set_materialize_grads(False)
        return y, codes, steps

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _codes, _steps):
        x, = ctx.saved_tensors
        value = cuda_ops.gate_gradient(x, grad, ctx.kernel, ctx.encoding)
        return (value, None, None, None, None)[:len(ctx.needs_input_grad)]


def _eligible(layer, kernels):
    base = getattr(layer, "base", None)
    if (type(base) is not FrozenProjection or base.weight.dtype != torch.int8 or base.scale is None
            or base.in_features != 8192 or not base.kernels or not kernels or "gate_grad" not in kernels
            or "gate" not in kernels or "quantize" not in base.kernels or base.relative is not None
            or base.embedding):
        return False
    return (base.rotation == 0 or (base.rotation == 256 and base.kernels.get("convrot_impl") == "butterfly"
                                   and "convrot_encode" in base.kernels))


class Plan:
    def __init__(self, device, kernel, failure="compiler", *, track_rotation=True):
        self.device, self.kernel, self.failure = device, kernel, failure
        self.track_rotation = track_rotation
        self.used = self.rotated = 0
        self.fallbacks = Counter()

    def summary(self):
        return dict(used=self.used, calls=self.used + sum(self.fallbacks.values()),
                    rotated=self.rotated, fallbacks=dict(self.fallbacks))

    def apply(self, x, kernels, layer, encoding=None):
        if self.kernel is None:
            self.fallbacks[self.failure] += 1
            return None
        if (not torch.is_grad_enabled() or not x.requires_grad or not cuda_ops.can_gate(x)
                or x.device != self.device or x.data_ptr() % 16 or not _eligible(layer, kernels)
                or not layer.training or not layer.base.training or has_hooks(layer) or has_hooks(layer.base)
                or torch.are_deterministic_algorithms_enabled()):
            self.fallbacks["layout"] += 1
            return None
        base = layer.base
        y, codes, steps = _Gate.apply(x, kernels, base, self, encoding)
        return y, (base.rotation, id(base.kernels), (codes, steps))


def _matches(kernel, blocks, device):
    """Verify all active encoders. Never count these launches as training."""
    tables = {}
    for block in blocks:
        base = block.proj["ffn_down"].base
        tables.setdefault((base.rotation, id(base.kernels), id(block.kernels)), (base, block.kernels))
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cuda", enabled=False):
        rng = torch.Generator(device=device).manual_seed(347)
        opts = dict(device=device, dtype=torch.bfloat16, generator=rng)
        x = torch.randn((2, 17, 16384), **opts)
        x[0, 0].zero_()
        x[1, 0].mul_(32)
        x.requires_grad_()
        dy = torch.randn((2, 17, 8192), **opts)
        scale = x.new_ones((1, 1), dtype=torch.float32)
        for base, kernels in tables.values():
            ref = cuda_ops.PackedGate.apply(x, kernels)
            q, s = cuda_ops._encode(ref.detach(), scale, False, base.kernels, base.rotation)
            y, codes, steps = _Gate.apply(x, kernels, base, Plan(device, kernel, track_rotation=False))
            if not (torch.equal(ref, y) and torch.equal(q, codes) and torch.equal(s, steps)
                    and torch.equal(torch.autograd.grad(ref, x, dy)[0], torch.autograd.grad(y, x, dy)[0])):
                return False
    return bool(tables)


def enable(model, device, emit):
    """Only adapter blocks consume the new encoding. Frozen prefixes are left unchanged."""
    targets = [b for b in model.layers if _eligible(b.proj["ffn_down"], b.kernels)]
    if not targets:
        return None
    device = indexed_device(torch.device(device))
    try:
        kernel = _compile(device)
        if _matches(kernel, targets, device):
            plan = Plan(device, kernel)
        else:
            emit("warning", message="MOSS 门控融合未通过本机数值核对，沿用分步运算")
            plan = Plan(device, None, "mismatch")
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"MOSS 门控融合不可用（{type(exc).__name__}），沿用分步运算")
        plan = Plan(device, None)
    for block in targets:
        block.gate_plan = plan
    return plan
