"""ConvRot-256 with BF16 tensor cores and FP32 accumulation.

The implicit matrix has entries +/-1/16. Each 16x16 input tile maps one
group per row. Keep the original BF16 boundaries on both sides of the MM.
"""

from functools import lru_cache

import torch

from .cuda_sources import _CONVERT, _MMA
from .nvrtc import compile_kernel

# For H4 the sign flips when two indices XOR to 3. H16 = H4 x H4, so an
# odd number of flips occurs at XOR values 3, 7, 11, 12, 13, 14 (0x7888).
# H256 factors again into high and low nibbles. 0x3d80 is BF16 +1/16.
SIGNS = r"""
__device__ __forceinline__ unsigned signs(int index) {
    unsigned a = 0x7888u >> index;
    unsigned b = 0x7888u >> (index ^ 1);
    return 0x3d803d80u ^ ((a & 1u) << 15) ^ ((b & 1u) << 31);
}

"""

_SOURCE = _CONVERT + _MMA + SIGNS + r"""
__device__ __forceinline__ unsigned read_pair(const unsigned *x, int i, float s) {
#if REVERSE == 1
    int2 z = ((const int2 *)x)[i];
    return write_bf(z.x * s) | ((unsigned)write_bf(z.y * s) << 16);
#else
    return x[i];
#endif
}

__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

// One CTA per token. All supported widths end in at least eight complete
// groups in the last 16-group tile. Mask the second eight where necessary.
extern "C" __global__ void lp_convrot_mma(
        const unsigned *x, float *steps, unsigned short *out, int width) {
    int t = threadIdx.x, warp = t / 32, pair = t & 3, group = (t & 31) >> 2;
    int tile = warp / (256 / COLUMNS), col = (warp % (256 / COLUMNS)) * COLUMNS;
    int row = tile * 16 + group;
    int offset = blockIdx.x * (width / 2) + row * 128 + pair;
    bool second = row + 8 < width / 256;
    float step = REVERSE == 1 ? steps[blockIdx.x] : 0.f;
    unsigned lo = signs(group ^ (2 * pair)), hi = signs(group ^ (2 * pair) ^ 8);
    float acc[COLUMNS / 8][4] = {};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = offset + 8 * k;
        unsigned a0 = read_pair(x, i, step), a1 = second ? read_pair(x, i + 1024, step) : 0;
        unsigned a2 = read_pair(x, i + 4, step), a3 = second ? read_pair(x, i + 1028, step) : 0;
        #pragma unroll
        for (int n = 0; n < COLUMNS / 16; ++n) {
            unsigned mask = ((0x7888u >> ((col / 16 + n) ^ k)) & 1u) * 0x80008000u;
            mma(acc[2 * n], a0, a1, a2, a3, lo ^ mask, hi ^ mask);
            mma(acc[2 * n + 1], a0, a1, a2, a3, hi ^ mask, lo ^ mask);
        }
    }
#if !REVERSE
    float peak = 0.f;
    #pragma unroll
    for (int n = 0; n < COLUMNS / 8; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = read_bf(write_bf(acc[n][j]));
            acc[n][j] = v;
            peak = fmaxf(peak, isfinite(v) ? fabsf(v) : __int_as_float(0x7f800000));
        }
    }
    __shared__ float peaks[32];
    peak = warp_max(peak);
    if (!(t & 31)) peaks[warp] = peak;
    __syncthreads();
    peak = warp_max((t & 31) < (blockDim.x >> 5) ? peaks[t & 31] : 0.f);
    float scale = fmaxf(peak, 1.e-30f) / 127.f;
    if (!t) steps[blockIdx.x] = scale;
    float inv = 1.f / scale;
#elif REVERSE == 2
    // The INT8 GEMM already wrote BF16. Two warps read the same input
    // fragment. Finish both reads before rotating that buffer in place.
    __syncthreads();
#endif
    #pragma unroll
    for (int n = 0; n < COLUMNS / 8; ++n) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (j && !second) continue;
            float a = acc[n][2 * j], b = acc[n][2 * j + 1];
            int idx = offset + col / 2 + n * 4 + 1024 * j;
#if REVERSE
            ((unsigned *)out)[idx] = write_bf(a) | ((unsigned)write_bf(b) << 16);
#else
            out[idx] = (__float2int_rn(a * inv) & 255) | ((__float2int_rn(b * inv) & 255) << 8);
#endif
        }
    }
}
"""


def build(reverse, *, inplace=False):
    # SM 12.x can reuse the same input registers across the whole 256-wide
    # encoding tile. The inverse reads INT32 and benefits from two warps.
    columns = 128 if reverse else (256 if torch.cuda.get_device_capability()[0] == 12 else 64)
    if inplace and not reverse:
        raise ValueError("only the BF16 inverse can be in-place")
    defines = f"#define REVERSE {2 if inplace else int(reverse)}\n#define COLUMNS {columns}\n"
    kernel = compile_kernel(defines + _SOURCE, "lp_convrot_mma")

    def launch(x, steps, out):
        width = out.size(-1)
        warps = (256 // columns) * ((width + 4095) // 4096)
        kernel(grid=(out.size(0), 1, 1), block=(32 * warps, 1, 1), args=[x, steps, out, width])

    return launch


@lru_cache(maxsize=16)
@torch.no_grad()
def matches_native(device, widths, encode, backward, quantize, dequantize):
    """Compare against the installed MM implementation without advancing the run's RNG."""
    from . import cuda_ops
    from .int8_ops import rotate_groups, rotation_matrix

    rng = torch.Generator(device=device).manual_seed(719)
    original = {"quantize": quantize, "dequantize": dequantize}
    weights = torch.ones((1, 1), device=device)
    for width in widths:
        x = torch.randn((65, width), device=device, dtype=torch.bfloat16, generator=rng)
        x[0].zero_()
        q, steps = cuda_ops._encode(rotate_groups(x, 256), weights, False, original)
        codes = torch.empty_like(q)
        scales = torch.empty_like(steps)
        encode(x, scales, codes)
        if not torch.equal(q, codes) or not torch.equal(scales, steps):
            return False
        accum = torch.randint(-400000, 400000, x.shape, device=device, dtype=torch.int32, generator=rng)
        dx = cuda_ops._decode(accum, steps, weights, True, original)
        ref = dx.view(-1, 256) @ rotation_matrix(256, device, x.dtype).T
        out = torch.empty_like(dx)
        backward(accum, steps, out)
        if not torch.equal(out, ref.view_as(out)):
            return False
    return True
