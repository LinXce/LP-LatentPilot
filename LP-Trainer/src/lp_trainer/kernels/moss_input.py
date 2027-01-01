"""Optional MOSS joint-block input fusion, one 192-thread CTA per token."""
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ..models.int8_sources import QUANTIZE16
from ..models.nvrtc import compile_kernel

# Every lane owns 16 consecutive channels. The 12 Hadamard groups fit in six warps.
# Preserve BF16 rounding after RMSNorm, after (1 + scale), and after addcmul.
_SOURCE = QUANTIZE16 + r"""
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
__device__ __forceinline__ void load16(const uint4 *src, int index, float *v) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint4 b = src[2 * index + j];
        unsigned pairs[4] = {b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            v[8*j + 2*p] = read_bf(pairs[p]);
            v[8*j + 2*p + 1] = read_bf(pairs[p] >> 16);
        }
    }
}
extern "C" __global__ void lp_moss_input(
        const uint4 *x, const uint4 *weight, const uint4 *mod,
        uint4 *out, float *rstd, uint4 *codes, float *steps, int tokens, int slot, int rotate) {
    int t = threadIdx.x, row = blockIdx.x, i = row*192 + t;
    int m = ((row / tokens)*6 + slot)*192 + t;
    float v[16], w[16], shift[16], scale[16];
    load16(x, i, v);
    float sq = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) sq = fmaf(v[k], v[k], sq);
    __shared__ float partial[6];
    sq = warp_sum(sq);
    if (!(t & 31)) partial[t >> 5] = sq;
    __syncthreads();
    float sum = warp_sum((t & 31) < 6 ? partial[t & 31] : 0.f);
    float inv = rsqrtf(sum / 3072.f + 1.e-6f);
    if (!t) rstd[row] = inv;
    load16(weight, t, w);
    load16(mod, m, shift);
    load16(mod, m+192, scale);
    unsigned pairs[8] = {};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float n = read_bf(write_bf(v[k]*inv*w[k]));
        float gain = read_bf(write_bf(1.f + scale[k]));
        unsigned short y = write_bf(fmaf(n, gain, shift[k]));
        pairs[k / 2] |= (unsigned)y << (16*(k & 1));
        v[k] = read_bf(y) * (rotate ? .0625f : 1.f);
    }
    out[2*i] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    out[2*i+1] = make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
    if (rotate) rotate_group(v);
    quantize16(v, codes, steps);
}
"""


@lru_cache(maxsize=8)
def _compile(device):
    with torch.cuda.device(device):
        return compile_kernel(_SOURCE, "lp_moss_input")


class _Input(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mod, slot, base, plan):
        batch, tokens, width = x.shape
        rows = batch * tokens
        y = torch.empty_like(x)
        inv = x.new_empty((batch, tokens, 1), dtype=torch.float32)
        codes = x.new_empty((rows, width), dtype=torch.int8)
        steps = x.new_empty((rows, 1), dtype=torch.float32)
        plan.kernel(grid=(rows, 1, 1), block=(192, 1, 1),
                    args=[x, weight, mod, y, inv, codes, steps, tokens, slot, int(bool(base.rotation))])
        # Count the launch before checkpointing can stop recomputation.
        plan.record(slot, base)
        ctx.slot = slot
        ctx.save_for_backward(x, weight, mod, inv)
        ctx.mark_non_differentiable(codes, steps)
        ctx.set_materialize_grads(False)
        return y, codes, steps

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _codes, _steps):
        x, weight, mod, inv = ctx.saved_tensors
        gain = 1 + mod[:, ctx.slot+1:ctx.slot+2]
        dx = torch.ops.aten._fused_rms_norm_backward(grad * gain, x, [3072], inv, weight, [True, False])[0]
        return dx, None, None, None, None, None


def _supported(x, weight, mod, slot):
    return (slot in (0, 3) and x.is_cuda and x.ndim == 3 and x.size(-1) == 3072
            and 0 < x.numel() < 2**31 and weight.shape == (3072,) and mod.shape == (x.size(0), 6, 3072)
            and not (weight.requires_grad or mod.requires_grad)
            and all(t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == x.device
                    and not t.data_ptr() % 16 for t in (x, weight, mod)))


class Plan:
    def __init__(self, kernel, failure="compiler"):
        self.kernel = kernel
        self.failure = failure
        self.attention = self.ffn = self.rotated = 0
        self.fallbacks = Counter()

    def summary(self):
        used = self.attention + self.ffn
        return dict(used=used, calls=used + sum(self.fallbacks.values()), attention=self.attention,
                    ffn=self.ffn, rotated=self.rotated, fallbacks=dict(self.fallbacks))

    def apply(self, x, mod, norm, slot, projection):
        from ..models.quant import FrozenProjection

        base = getattr(projection, "base", projection)
        if self.kernel is None:
            self.fallbacks[self.failure] += 1
            return None
        if getattr(getattr(base, "rotation_plan", None), "status", None) == "disabled":
            self.fallbacks["rotation"] += 1
            return None
        if (not isinstance(base, FrozenProjection) or not base.kernels or base.weight.dtype != torch.int8
                or base.rotation not in (0, 256) or not norm.training or not norm.fused
                or norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks
                or not _supported(x, norm.weight, mod, slot)):
            self.fallbacks["layout"] += 1
            return None
        y, codes, steps = _Input.apply(x, norm.weight, mod, slot, base, self)
        return y, (base.rotation, id(base.kernels), (codes, steps))

    def record(self, slot, base):
        if slot:
            self.ffn += 1
        else:
            self.attention += 1
        if base.rotation:
            self.rotated += 1
            if report := getattr(base, "rotation_plan", None):
                report.used += 1


def _matches(kernel, model, device):
    """Check the local backward ABI and activation codes without advancing training RNG or counters."""
    from ..models import cuda_ops
    from ..models.quant import FrozenProjection

    tables = {}
    for block in model.layers:
        for name in ("q", "ffn_up_gate"):
            layer = block.proj[name]
            base = getattr(layer, "base", layer)
            if (isinstance(base, FrozenProjection) and base.kernels and base.rotation in (0, 256)
                    and base.weight.dtype == torch.int8 and base.in_features == 3072):
                tables.setdefault(base.rotation, base.kernels)
    if not tables:
        return False
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cuda", enabled=False):
        rng = torch.Generator(device=device).manual_seed(325)
        opts = dict(device=device, dtype=torch.bfloat16, generator=rng)
        x = torch.randn((1, 17, 3072), **opts, requires_grad=True)
        w = torch.randn((3072,), **opts)
        mod = torch.randn((1, 6, 3072), **opts)
        dy = torch.randn(x.shape, **opts)
        ref = torch.addcmul(mod[:, 3:4], F.rms_norm(x, (3072,), w, 1e-6), 1 + mod[:, 4:5])
        dx = torch.autograd.grad(ref, x, dy)[0]
        for rotation, kernels in tables.items():
            y, codes, steps = _Input.apply(x, w, mod, 3, SimpleNamespace(rotation=rotation), Plan(kernel))
            grad = torch.autograd.grad(y, x, dy)[0]
            q, s = cuda_ops._encode(y.detach(), w.float(), False, kernels, rotation)
            if not (torch.equal(q, codes) and torch.equal(s, steps)
                    and (y.float() - ref.float()).norm() <= .002 * ref.float().norm()
                    and (grad.float() - dx.float()).norm() <= .002 * dx.float().norm()):
                return False
    return True


def enable(model, device, emit):
    try:
        if not hasattr(torch.ops.aten, "_fused_rms_norm_backward"):
            raise RuntimeError("missing RMSNorm backward")
        kernel = _compile(device)
        if _matches(kernel, model, device):
            plan = Plan(kernel)
        else:
            emit("warning", message="MOSS 输入融合未通过本机数值核对，沿用分步运算")
            plan = Plan(None, "mismatch")
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"MOSS 输入融合不可用（{type(exc).__name__}），沿用分步运算")
        plan = Plan(None)
    for block in model.layers:
        block.input_plan = plan
    return plan
