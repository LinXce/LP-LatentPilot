"""Fused per-head RMSNorm and split-half rotary embedding for MOSS and Anima."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from . import cuda_ops
from .attention import rotate
from .cuda_sources import _CONVERT
from .nvrtc import compile_kernel

# One warp owns a 128-channel head. Retain only the input and a per-row
# inverse RMS for backward. Both paths keep the BF16 boundary at the rotary op.
_SOURCE = _CONVERT + r"""
// A 128-channel head fits in a warp of four-value vectors. Lanes separated
// by 16 exchange the matching half of each rotary pair. Keep the BF16 round
// between the two operations and the sequential four-term FP32 reduction.
struct __align__(8) Vec4 { unsigned short v[4]; };

extern "C" __global__ void lp_norm_rope(
        const Vec4 *x, const Vec4 *w, const Vec4 *cos, const Vec4 *sin,
        const Vec4 *dy, float *inv, Vec4 *out, int rows, int heads, int period, int reverse,
        int output_rows) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = idx >> 5;
    if (row >= rows) {
        // Only the single-image Q path requests tail rows. Never read an
        // angle, input or inverse RMS for these synthetic queries.
        if (row < output_rows) out[idx] = Vec4{};
        return;
    }
    int lane = idx & 31;
    int pos = row / heads;
    int angle = (period ? pos % period : pos) * 16 + (lane & 15);
    Vec4 a = x[idx], weight = w[lane], c = cos[angle], s = sin[angle], y;
    Vec4 g;
    float grad[4], sum = 0.f;
    float scale = reverse ? inv[row] : 0.f;
    if (reverse) g = dy[idx];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float u = read_bf(a.v[j]);
        if (reverse) {
            float d = read_bf(g.v[j]);
            float partner = __shfl_xor_sync(0xffffffff, d, 16);
            float sn = read_bf(s.v[j]);
            float dr = d * read_bf(c.v[j]) + partner * (lane < 16 ? sn : -sn);
            grad[j] = read_bf(write_bf(dr)) * read_bf(weight.v[j]);
            sum = __fmaf_rn(grad[j] * u, scale, sum);
        } else {
            sum += u * u;
        }
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, delta);
    if (!reverse) {
        scale = rsqrtf(sum * (1.f / 128.f) + 1.e-6f);
        if (!lane) inv[row] = scale;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float u = read_bf(a.v[j]) * scale;
        if (reverse) {
            // Match vectorized RMSNorm's rounded dot product before subtraction.
            float delta = __fsub_rn(128.f * grad[j], __fmul_rn(u, sum));
            y.v[j] = write_bf(delta * (scale / 128.f));
        } else {
            float d = read_bf(write_bf(u * read_bf(weight.v[j])));
            float partner = __shfl_xor_sync(0xffffffff, d, 16);
            float sn = read_bf(s.v[j]);
            y.v[j] = write_bf(d * read_bf(c.v[j]) + partner * (lane < 16 ? -sn : sn));
        }
    }
    out[idx] = y;
}
"""


@lru_cache(maxsize=4)
def _compile(device):
    with torch.cuda.device(device):
        return compile_kernel(_SOURCE, "lp_norm_rope")


@lru_cache(maxsize=4)
@torch.inference_mode(False)
@torch.enable_grad()
def _matches_native(device, kernel, rotate_kernel):
    """Different PyTorch builds can have different reduction orders. Do not touch training RNG."""
    rng = torch.Generator(device=device).manual_seed(4719)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=rng)

    x = rand(2, 257, 4, 128).requires_grad_()
    dy, gain, phase = rand(*x.shape), rand(128), rand(1, 257, 1, 64)
    cos, sin = phase.cos(), phase.sin()
    ref = torch.nn.functional.rms_norm(x, (128,), gain, 1e-6)
    ref = cuda_ops.Rotate.apply(ref, cos, sin, rotate_kernel)
    actual = _NormRoPE.apply(x, gain, cos, sin, kernel, 0)
    return (torch.equal(actual, ref) and
            torch.equal(torch.autograd.grad(actual, x, dy)[0], torch.autograd.grad(ref, x, dy)[0]))


def extend(kernels, device, emit):
    """Extend a session's table without changing another run's cached kernels."""
    try:
        kernel = _compile(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"Q/K 归一化旋转融合编译失败（{type(exc).__name__}），继续分别执行")
        return kernels
    if not _matches_native(device, kernel, kernels["rotate"]):
        emit("warning", message="Q/K 归一化旋转融合与本机原算子对照不一致，继续分别执行")
        return kernels
    from ..kernels.stats import Usage

    emit("norm_rope", head_width=128)
    return {**kernels, "norm_rope": kernel, "norm_usage": Usage()}


def _launch(kernel, x, weight, cos, sin, inv, dy=None, *, tail=0):
    out = x.new_empty((1, x.size(1) + tail, *x.shape[2:])) if tail else torch.empty_like(x)
    rows = inv.numel()
    output_rows = rows + tail * x.size(2)
    period = x.size(1) if cos.size(0) == 1 and x.size(0) > 1 else 0
    kernel(grid=((output_rows + 7) // 8, 1, 1), block=(256, 1, 1),
           args=[x, weight, cos, sin, x if dy is None else dy, inv, out,
                 rows, x.size(2), period, int(dy is not None), output_rows])
    return out


class _NormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cos, sin, kernel, tail):
        if tail and (x.size(0) != 1 or not 0 < tail < 64):
            raise ValueError("Aligned queries require a single image and less than 64 extra rows")
        inv = x.new_empty(x.shape[:-1], dtype=torch.float32)
        out = _launch(kernel, x, weight, cos, sin, inv, tail=tail)
        ctx.kernel = kernel
        ctx.save_for_backward(x, weight, cos, sin, inv)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        grad = grad.contiguous()
        if grad.data_ptr() % 8:
            grad = grad.clone()
        # The original inverse RMS length excludes any padded suffix. For
        # one image the valid part of a contiguous BSHD gradient is a prefix.
        dx = _launch(ctx.kernel, *ctx.saved_tensors, grad)
        return dx, None, None, None, None, None


def _supported(x, norm, angles):
    weight = norm.weight
    return (cuda_ops.can_rotate(x, angles)
            and weight is not None and weight.shape == (128,) and not weight.requires_grad
            and weight.dtype == x.dtype and weight.device == x.device
            and all(a.is_contiguous() and a.data_ptr() % 8 == 0 for a in (x, weight, *angles))
            and norm.training and not norm._forward_hooks and not norm._forward_pre_hooks
            and not norm._backward_hooks and not norm._backward_pre_hooks
            and ((type(norm) is torch.nn.RMSNorm and norm.eps == 1e-6 and norm.normalized_shape == (128,))
                 or getattr(norm, "fused", False)))


def normalized_rotary(x, norm, angles, kernels, *, query_tail=0):
    """Fold only frozen head gains. Other widths and trainable norms keep native autograd."""
    fast = kernels and torch.is_grad_enabled()
    if fast and "norm_rope" in kernels:
        usage = kernels.get("norm_usage")
        if _supported(x, norm, angles):
            if usage:
                usage.used += 1
            return _NormRoPE.apply(x, norm.weight, *angles, kernels["norm_rope"], query_tail)
        if usage:
            usage.skipped += 1
    x = norm(x)
    if fast and cuda_ops.can_rotate(x, angles):
        return cuda_ops.Rotate.apply(x, *angles, kernels["rotate"])
    return rotate(x, angles)
