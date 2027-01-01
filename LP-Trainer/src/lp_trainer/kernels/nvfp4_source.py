"""Blackwell W4A4 operands for the frozen input gradient, compiled on demand.

The low nibble is the even K coordinate. The scale bytes use cuBLAS's
128-row, 4-group swizzle. These are transient GPU buffers, not file formats.
"""

from ..models.cuda_sources import _CONVERT

_COMMON = _CONVERT + r"""
__device__ __forceinline__ int sf_index(int row, int group, int groups) {
    // (M/128, K/64, 32, 4, 4). A group contains 16 consecutive values.
    return ((row >> 7) * (groups >> 2) + (group >> 2)) * 512
         + (row & 31) * 16 + ((row >> 5) & 3) * 4 + (group & 3);
}

__device__ __forceinline__ unsigned char block_scale(float peak, float tensor, float &inv, float &step) {
    // Quantize using the *rounded* scale the tensor cores will actually read.
    float value = (peak / 6.f) / tensor;
    unsigned short code;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(code) : "f"(value));
    unsigned halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(code));
    asm("cvt.f32.f16 %0, %1;" : "=f"(step) : "h"((unsigned short)halves));
    step *= tensor;
    inv = step == 0.f ? 0.f : 1.f / step;
    return (unsigned char)code;
}

__device__ __forceinline__ unsigned char block_scale(float peak, float tensor, float &inv) {
    float step;
    return block_scale(peak, tensor, inv, step);
}

__device__ __forceinline__ unsigned pack8(const float *a, float inv) {
    unsigned y;
    asm("{.reg .b8 p<4>;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p3, %8, %7;\n"
        "mov.b32 %0, {p0,p1,p2,p3}; }"
        : "=r"(y) : "f"(a[0]*inv), "f"(a[1]*inv), "f"(a[2]*inv), "f"(a[3]*inv),
                    "f"(a[4]*inv), "f"(a[5]*inv), "f"(a[6]*inv), "f"(a[7]*inv));
    return y;
}
"""

PEAK = r"""
// Non-negative BF16 bit patterns sort as unsigned integers, including Inf
// and NaN above every finite value. Reduce eight values per vector load.
// Each warp publishes the final FP32 tensor scale, no host synchronization.
extern "C" __global__ void lp_fp4_peak(const uint4 *src, unsigned *out, int count) {
    unsigned peak = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        uint4 v = src[i];
        unsigned high = max(max(v.x & 0x7fff0000u, v.y & 0x7fff0000u),
                            max(v.z & 0x7fff0000u, v.w & 0x7fff0000u)) >> 16;
        unsigned low = max(max(v.x & 0x7fffu, v.y & 0x7fffu),
                           max(v.z & 0x7fffu, v.w & 0x7fffu));
        peak = max(peak, max(high, low));
    }
    peak = __reduce_max_sync(0xffffffff, peak);
    if (!(threadIdx.x & 31)) {
        float value = __uint_as_float(peak << 16);
        float scale = (value < 1.e-30f ? 1.e-30f : value) * (1.f / (448.f * 6.f));
        atomicMax(out, __float_as_uint(scale));
    }
}
"""

GRADIENT = _COMMON + r"""
// Two neighboring lanes own one complete block. The last CTA may be short.
extern "C" __global__ void lp_fp4_gradient(
        const uint4 *src, unsigned *dst, unsigned char *sf, const float *alpha,
        int groups, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint4 v = src[i];
    float a[8], peak = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        a[j] = read_bf(((unsigned short *)&v)[j]);
        peak = fmaxf(fabsf(a[j]), peak);
    }
    peak = fmaxf(peak, __shfl_xor_sync(__activemask(), peak, 1));
    float inv;
    unsigned char code = block_scale(peak, alpha[0], inv);
    dst[i] = pack8(a, inv);
    if (!(i & 1)) sf[sf_index((i / 2) / groups, (i / 2) % groups, groups)] = code;
}
"""

WEIGHT = _COMMON + r"""
// [N, K] INT8 -> [K, N/2] FP4 in one pass. Dequantize each original row
// before finding the peak across 16 rows. Discard the tile after dX.
extern "C" __global__ void lp_fp4_weight(
        const char4 *src, const float *row, uint2 *dst, unsigned char *sf,
        const float *alpha, int n, int k, int channels) {
    int x = threadIdx.x % 32, y = threadIdx.x / 32;
    int r = blockIdx.y * 128 + y * 16, c = blockIdx.x * 128 + x * 4;
    char4 w[16];
    __shared__ uint2 tile[128][9];
    __shared__ unsigned codes[128][2];
    #pragma unroll
    for (int j = 0; j < 16; j++) w[j] = src[(r+j) * (k/4) + c/4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float a[16], peak = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            a[j] = float(((signed char *)&w[j])[i]) * row[channels ? r+j : 0];
            peak = fmaxf(fabsf(a[j]), peak);
        }
        float inv;
        unsigned char code = block_scale(peak, alpha[0], inv);
        tile[x*4+i][y] = make_uint2(pack8(a, inv), pack8(a+8, inv));
        ((unsigned char *)codes[x*4+i])[y] = code;
    }
    __syncthreads();
    int i = threadIdx.x % 8;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int z = threadIdx.x / 8 + 32*j;
        dst[(blockIdx.x*128+z) * (n/16) + blockIdx.y*8+i] = tile[z][i];
    }
    int z = threadIdx.x / 2, half = threadIdx.x % 2;
    int idx = sf_index(blockIdx.x*128+z, blockIdx.y*8+half*4, n/16);
    *(unsigned *)(sf + idx) = codes[z][half];
}
"""
