"""BF16 small-factor adjoint with a bounded FP32 reduction workspace."""
from functools import lru_cache

import torch

from ..models.cuda_sources import _CONVERT, _MMA
from ..models.nvrtc import compile_kernel
from .validation import Dispatch


_SOURCE = _CONVERT + _MMA + r"""
using bf = unsigned short;
__device__ __forceinline__ unsigned gather(const bf *p, int stride) {
    return unsigned(p[0]) | (unsigned(p[stride]) << 16);
}

// Each warp accumulates a factor-by-factor outer product over a strided
// stream of 16 channels. The token and factor layout never gets transposed.
extern "C" __global__ void lp_factor_grad(const bf *x, const bf *g, const bf *w,
                                        bf *dx, float *part, int width, int n, int input_grad) {
    constexpr int F = LP_FACTOR;
    int warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    int r = (threadIdx.x & 31) >> 2, c = (threadIdx.x & 3) * 2;
    float dw[F/8][4] = {};
    unsigned wt[F/8][2] = {};
    #pragma unroll
    for (int i = 0; i < F/8; ++i) {
        #pragma unroll
        for (int k = 0; k < F/8; ++k)
            wt[i][k] = gather(w + (c+8*k)*F + r+8*i, F);
    }
    for (int t = 16*warp; t < n; t += 64*gridDim.x) {
        int base = t + (t / width) * (F-1) * width;
        int a = base + r*width + c;
        unsigned ga[2][2] = {};
        #pragma unroll
        for (int i = 0; i < F/8; ++i) {
            int row = a + i*8*width;
            ga[i][0] = gather(g + row, 1);
            ga[i][1] = gather(g + row + 8, 1);
        }
        #pragma unroll
        for (int i = 0; i < F/8; ++i) {
            const bf *p = x + a + i*8*width;
            mma(dw[i], ga[0][0], ga[1][0], ga[0][1], ga[1][1], gather(p,1), gather(p+8,1));
        }
        if (input_grad) {
            // G^T W stores dX in native [token, factor, channel] layout.
            int b = base + c*width + r;
            unsigned gt[2][2] = {};
            #pragma unroll
            for (int k = 0; k < F/8; ++k) {
                gt[k][0] = gather(g + b + k*8*width, width);
                gt[k][1] = gather(g + b + k*8*width+8, width);
            }
            #pragma unroll
            for (int j = 0; j < F/8; ++j) {
                float d[4] = {};
                mma(d, gt[0][0], gt[0][1], gt[1][0], gt[1][1], wt[j][0], wt[j][1]);
                int pos = b + j*8*width;
                dx[pos] = write_bf(d[0]);
                dx[pos+width] = write_bf(d[1]);
                dx[pos+8] = write_bf(d[2]);
                dx[pos+8+width] = write_bf(d[3]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < F/8; ++i) {
        #pragma unroll
        for (int j = 0; j < F/8; ++j) {
            int at = warp*F*F + (r+8*i)*F + c+8*j;
            part[at] = dw[j][2*i];
            part[at+1] = dw[j][2*i+1];
        }
    }
}
"""


@lru_cache(maxsize=8)
def _compile(device, factor):
    with torch.cuda.device(device):
        return compile_kernel(f"#define LP_FACTOR {factor}\n" + _SOURCE, "lp_factor_grad")


def _grad(kernel, x, grad, w, need_input):
    factor = w.size(0)
    n = x.numel() // factor
    blocks = min(512, (n + 63) // 64)
    scratch = torch.empty((blocks * 4, factor, factor), device=x.device, dtype=torch.float32)
    dx = torch.empty_like(x) if need_input else None
    kernel(grid=(blocks, 1, 1), block=(128, 1, 1),
           args=[x, grad, w, dx if need_input else x, scratch, x.size(-1), n, int(need_input)])
    return dx, scratch.sum(0).to(w.dtype)


def _matches(kernel, device, factor, width):
    rng = torch.Generator(device=device).manual_seed(984)
    opts = dict(device=device, dtype=torch.bfloat16, generator=rng)
    x = torch.randn(19, factor, width, **opts)
    g = torch.randn(x.shape, **opts)
    w = torch.randn(factor, factor, **opts)
    dx, dw = _grad(kernel, x, g, w, True)
    ref = g.mT.reshape(-1, factor).float().T @ x.mT.reshape(-1, factor).float()
    # Splitting the FP32 reduction changes the last bits before BF16 rounding.
    return (torch.equal(dx, (g.mT @ w).mT)
            and bool((dw.float() - ref).norm() <= .003 * ref.norm()))


class FactorBackward:
    def __init__(self, device, factors, emit):
        self.kernels = {}
        self.dispatch = Dispatch()
        for f in factors:
            try:
                self.kernels[f] = _compile(device, f)
            except torch.cuda.OutOfMemoryError:
                raise
            except (OSError, RuntimeError, ImportError, ValueError, TypeError, AttributeError) as exc:
                emit("warning", message=f"LoKr 因子 {f} 反向编译失败（{type(exc).__name__}），沿用原计算")

    def run(self, x, g, w, need_input):
        factor, width = x.shape[-2:]
        kernel = self.kernels.get(factor)
        if kernel is None:
            return self.dispatch.skip("unavailable")
        if torch.are_deterministic_algorithms_enabled():
            return self.dispatch.skip("deterministic")
        if self.dispatch.accept((factor, width), lambda: _matches(kernel, x.device, factor, width)):
            return _grad(kernel, x, g, w, need_input)
        return None

    def summary(self):
        return self.dispatch.summary()
