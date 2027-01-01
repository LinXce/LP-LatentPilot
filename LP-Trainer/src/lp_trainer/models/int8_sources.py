"""Optional NVRTC kernels for ConvRot-256 and INT32 to BF16 epilogues."""

from .cuda_sources import _CONVERT, _ROW_STEP

# Four adjacent BF16 gradients and four channel scales per lane. Keep the
# FP32 product for the row reduction, then store four byte codes together.
GRAD_WIDTHS = (3072, 6144, 8192, 16384)
_GRAD = _CONVERT + _ROW_STEP + r"""
template<int width>
__device__ __forceinline__ void encode_grad(
        const uint2 *x, const float4 *weights, unsigned *codes, float *steps) {
    const int start = blockIdx.x * (width / 4) + threadIdx.x;
    constexpr int repeats = (width + 1023) / 1024;
    float values[repeats][4], peak = 0.f;
    #pragma unroll
    for (int j = 0; j < repeats; ++j) {
        if (threadIdx.x + j * 256 >= width / 4) continue;
        uint2 q = x[start + j * 256];
        float4 w = weights[threadIdx.x + j * 256];
        float v[4] = {read_bf(q.x) * w.x, read_bf(q.x >> 16) * w.y,
                      read_bf(q.y) * w.z, read_bf(q.y >> 16) * w.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            values[j][k] = v[k];
            peak = fmaxf(peak, isfinite(v[k]) ? fabsf(v[k]) : __int_as_float(0x7f800000));
        }
    }
    float step = row_step(peak, steps);
#if !LP_GRAD_FP8
    float inv = 1.f / step;
#endif
    #pragma unroll
    for (int j = 0; j < repeats; ++j) {
        if (threadIdx.x + j * 256 >= width / 4) continue;
#if LP_GRAD_FP8
        unsigned packed = encode_four(values[j][0], values[j][1], values[j][2], values[j][3], step);
#else
        unsigned packed = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            packed |= (__float2int_rn(values[j][k] * inv) & 255u) << (8 * k);
#endif
        codes[start + j * 256] = packed;
    }
}
extern "C" __global__ void lp_int8_grad(const uint2 *x, const float4 *weights, unsigned *codes,
                                        float *steps, int width) {
"""


def _gradient(widths):
    return _GRAD + "".join(
        f"    if (width == {w}) encode_grad<{w}>(x, weights, codes, steps);\n" for w in widths
    ) + "}\n"


GRADIENT = _gradient(GRAD_WIDTHS)


def fp8_gradient():
    from .pack_source import _ENCODE, ROW_WIDTHS

    return "#define FP8 1\n#define LP_GRAD_FP8 1\n" + _ENCODE + _gradient(ROW_WIDTHS)


# H4 has -1/2 on the anti-diagonal and +1/2 elsewhere. With 16 consecutive
# channels per lane, H256 = H4 ⊗ H4 ⊗ H4 ⊗ H4 takes two register butterflies
# and two within the same half warp. The matrix is symmetric and orthogonal.
_ROTATION = _CONVERT + r"""
__device__ __forceinline__ void four(float &a, float &b, float &c, float &d) {
    float ab = a + b, cd = c + d, left = a - b, right = c - d;
    a = ab + right;
    b = ab - right;
    c = cd + left;
    d = cd - left;
}
__device__ __forceinline__ float across(float x, int stride) {
    float neighbor = __shfl_xor_sync(0xffffffff, x, stride);
    return (x + neighbor) + __shfl_xor_sync(0xffffffff, x - neighbor, 2 * stride);
}
__device__ __forceinline__ void rotate_group(float *v) {
    #pragma unroll
    for (int j = 0; j < 16; j += 4) four(v[j], v[j + 1], v[j + 2], v[j + 3]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) four(v[j], v[j + 4], v[j + 8], v[j + 12]);
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = across(across(v[j], 1), 4);
}
__device__ __forceinline__ void read_scaled(const uint4 *x, int index, float *v) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint4 pack = x[2 * index + j];
        unsigned int pairs[4] = {pack.x, pack.y, pack.z, pack.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            v[8 * j + 2 * p] = read_bf(pairs[p] & 65535u) * .0625f;
            v[8 * j + 2 * p + 1] = read_bf(pairs[p] >> 16) * .0625f;
        }
    }
}
"""

# Scale by 1/16 before the sums. Round to BF16 *before* choosing the
# per-token quantization scale, as in the original rotated activation.
_ENCODE = r"""
extern "C" __global__ void __launch_bounds__(1024) lp_convrot_encode(
        const uint4 *x, uint4 *codes, float *steps) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    float v[16];
    read_scaled(x, index, v);
    rotate_group(v);
    quantize16(v, codes, steps);
}
"""

QUANTIZE16 = _ROTATION + r"""
__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}
__device__ __forceinline__ void quantize16(float *v, uint4 *codes, float *steps) {
    int t = threadIdx.x, index = blockIdx.x * blockDim.x + t;
    float peak = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = read_bf(write_bf(v[j]));
        peak = fmaxf(peak, isfinite(v[j]) ? fabsf(v[j]) : __int_as_float(0x7f800000));
    }
    __shared__ float peaks[32];
    peak = warp_max(peak);
    if (!(t & 31)) peaks[t >> 5] = peak;
    __syncthreads();
    peak = warp_max((t & 31) < (blockDim.x >> 5) ? peaks[t & 31] : 0.f);
    float step = fmaxf(peak, 1.e-30f) / 127.f;
    if (!t) steps[blockIdx.x] = step;
    float inv = 1.f / step;
    unsigned int packed[4] = {};
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        unsigned int q = __float2int_rn(v[j] * inv) & 255u;
        packed[j / 4] |= q << (8 * (j & 3));
    }
    codes[index] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}
"""

ENCODE = QUANTIZE16 + _ENCODE

# dY is already scaled by the frozen weights when encoded. Apply only its
# row step to the INT32 accumulator, round, then apply the inverse rotation.
# One block processes up to 4096 features. The tail is always whole warps.
BACKWARD = _ROTATION + r"""
extern "C" __global__ void lp_convrot_backward(
        const int4 *accum, const float *steps, uint4 *out, int width) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= width / 16) return;
    int index = blockIdx.y * (width / 16) + lane;
    float v[16];
#if LP_INPLACE
    // The byte GEMM already applied the step and rounded to BF16.
    // Each lane reads and writes the same two vectors, without a second output.
    read_scaled(out, index, v);
#else
    float step = steps[blockIdx.y];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int4 a = accum[4 * index + j];
        int values[4] = {a.x, a.y, a.z, a.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            v[4 * j + p] = read_bf(write_bf((float)values[p] * step)) * .0625f;
    }
#endif
    rotate_group(v);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned int pairs[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            unsigned int a = write_bf(v[8 * j + 2 * p]);
            unsigned int b = write_bf(v[8 * j + 2 * p + 1]);
            pairs[p] = a | (b << 16);
        }
        out[2 * index + j] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    }
}
"""

# Four column-aligned accumulators per thread, scalar or per-channel scales.
DECODE = _CONVERT + r"""
extern "C" __global__ void lp_int8_decode(
        const int4 *accum, const float *steps, const float *weights, int count,
        uint2 *out, int columns) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= columns) return;
    int index = blockIdx.y * columns + col;
    int4 a = accum[index];
    float s = steps[blockIdx.y];
    float x = (float)a.x * s, y = (float)a.y * s, z = (float)a.z * s, w = (float)a.w * s;
    if (count) {
        float4 f;
        if (count == 1) {
            float alpha = weights[0];
            f = make_float4(alpha, alpha, alpha, alpha);
        } else {
            f = ((const float4 *)weights)[col];
        }
        x *= f.x; y *= f.y; z *= f.z; w *= f.w;
    }
    unsigned int lo = write_bf(x) | ((unsigned int)write_bf(y) << 16);
    unsigned int hi = write_bf(z) | ((unsigned int)write_bf(w) << 16);
    out[index] = make_uint2(lo, hi);
}
"""
