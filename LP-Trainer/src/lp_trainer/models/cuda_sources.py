"""Optional, header-free NVRTC kernels used only for opted-in accelerated training.

The wrappers in cuda_ops.py validate shapes, dtypes and layouts before dispatch.
The native PyTorch path remains usable without a CUDA compiler.
"""

_CONVERT = r"""
__device__ __forceinline__ float read_bf(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}
__device__ __forceinline__ unsigned short write_bf(float x) {
    unsigned short b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
    return b;
}
"""

_MMA = r"""
__device__ __forceinline__ void mma(float *d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                    unsigned b0, unsigned b1) {
#if LP_LORA_K8
    // Some wide BLAS shapes accumulate in groups of eight. Keep FP32
    // accumulators across both instructions and round only in the epilogue.
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a2), "r"(a3), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
"""

# Each CTA owns one token. In dX = (dY * scale_w) @ W_int8, apply weight
# scales BEFORE finding the gradient range. In the forward pass, do so after MM.
ROW_WIDTHS = (1024, 1536, 2048, 2560, 3072, 6144, 6912, 8192, 16384)
_ROW_STEP = r"""
// Exactly 256 threads. Scalar encoding and vector dY encoding share the
// same peak reduction, nonzero floor and division order.
__device__ __forceinline__ float row_step(float peak, float *scale) {
    const int lane = threadIdx.x;
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta));

    __shared__ float warp_peak[8];
    if ((lane & 31) == 0) warp_peak[lane >> 5] = peak;
    __syncthreads();
    peak = warp_peak[lane & 7];
    #pragma unroll
    for (int delta = 4; delta; delta >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta));

#if LP_GRAD_FP8
    float step = fmaxf(peak, 1.e-30f) * (1.f / 448.f);
#else
    float step = fmaxf(peak, 1.e-30f) / 127.f;
#endif
    if (!lane) scale[blockIdx.x] = step;
    return step;
}
"""

QUANTIZE = _CONVERT + _ROW_STEP + r"""
template<int width>
__device__ __forceinline__ void encode(const unsigned short *x, const float *weights,
                                       int count, signed char *q, float *scale) {
    const int lane = threadIdx.x;
    const int start = blockIdx.x * width;
    float values[width / 256];
    float peak = 0.f;
    #pragma unroll
    for (int j = 0; j < width / 256; ++j) {
        int col = j * 256 + lane;
        float v = read_bf(x[start + col]);
        if (count) v *= weights[count == 1 ? 0 : col];
        // Keep NaN/Inf visible to the engine's normal non-finite checks.
        peak = fmaxf(peak, isfinite(v) ? fabsf(v) : __int_as_float(0x7f800000));
        values[j] = v;
    }
    float step = row_step(peak, scale);
    float inv = 1.f / step;
    #pragma unroll
    for (int j = 0; j < width / 256; ++j)
        q[start + j * 256 + lane] = (signed char)__float2int_rn(values[j] * inv);
}
extern "C" __global__ void quantize(const unsigned short *x, const float *weights,
                                    int count, signed char *q, float *scale, int width) {
""" + "".join(
    f"    if (width == {w}) encode<{w}>(x, weights, count, q, scale);\n" for w in ROW_WIDTHS
) + "}\n"

DEQUANTIZE = _CONVERT + r"""
extern "C" __global__ void dequantize(const int *accum, const float *scale, const float *weights,
                                     int count, unsigned short *out, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    int i = row * width + col;
    if (col < width) {
        float v = (float)accum[i] * scale[row];
        if (count) v *= weights[count == 1 ? 0 : col];
        out[i] = write_bf(v);
    }
}
"""

# One packed [hidden, gate] input for the 8192-channel MOSS feed-forward layer.
# The gradient kernel writes both halves directly, avoiding a large concatenation.
SITU = r"""
__device__ __forceinline__ unsigned short situ_bf(unsigned short hidden, unsigned short gate) {
    float h = read_bf(hidden), g = read_bf(gate);
    float a = tanhf(g * .25f);
    float b = 1.f / (1.f + __expf(-g));
    float c = tanhf(h * .04f);
    return write_bf(100.f * a * b * c);
}
"""

GATE = _CONVERT + SITU + r"""
extern "C" __global__ void gate(const unsigned short *x, unsigned short *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + (i & ~8191);
    y[i] = situ_bf(x[j], x[j + 8192]);
}
"""

GATE_GRAD = _CONVERT + r"""
extern "C" __global__ void gate_grad(const unsigned short *x, const unsigned short *dy,
                                     unsigned short *dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + (i & ~8191);
    float h = read_bf(x[j]), g = read_bf(x[j + 8192]);
    float a = tanhf(g * .25f);
    float b = 1.f / (1.f + __expf(-g));
    float c = tanhf(h * .04f);
    float d = read_bf(dy[i]);
    dx[j] = write_bf(d * 4.f * a * b * (1.f - c * c));
    dx[j + 8192] = write_bf(d * 100.f * c * b * (.25f * (1.f - a * a) + a * (1.f - b)));
}
"""

# A rotation's input derivative is the transposed rotation. One thread owns
# a pair of channels in a 128-channel head, with angles shared across heads.
ROTATE = _CONVERT + r"""
extern "C" __global__ void rotate(const unsigned short *x, const unsigned short *c,
                                  const unsigned short *s, unsigned short *y, int pairs, int reverse,
                                  int heads, int repeat_tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int head = i / 64, lane = i % 64;
    int pos = head / heads;
    if (repeat_tokens) pos %= repeat_tokens;
    int j = pos * 64 + lane, k = head * 128 + lane;
    float a = read_bf(x[k]), b = read_bf(x[k + 64]);
    float cs = read_bf(c[j]), sn = read_bf(s[j]);
    if (reverse) sn = -sn;
    y[k] = write_bf(a * cs - b * sn);
    y[k + 64] = write_bf(b * cs + a * sn);
}
"""


# Keep the backward GEMM's right operand column-major without saving a second
# backbone. Every source byte is copied once, including signed INT8 extremes.
TRANSPOSE = r"""
extern "C" __global__ void transpose(const unsigned int *src, unsigned int *dst,
                                     int rows, int cols) {
    // A 128x128 tile is laid out as 32x32 groups of four 32-bit words.
    // One extra column avoids bank conflicts when reading across rows.
    __shared__ unsigned int tile[4][32][33];
    int x = threadIdx.x, y = threadIdx.y;
    int i = blockIdx.y * 128, j = blockIdx.x * 128;
    #pragma unroll
    for (int p = y; p < 32; p += 8) {
        #pragma unroll
        for (int k = 0; k < 4; k++)
            tile[k][p][x] = src[(i + 4*p + k) * (cols / 4) + j/4 + x];
    }
    __syncthreads();
    #pragma unroll
    for (int p = y; p < 32; p += 8) {
        unsigned int a = tile[0][x][p], b = tile[1][x][p];
        unsigned int c = tile[2][x][p], d = tile[3][x][p];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned int ab = __byte_perm(a, b, 0x0040 + 0x11*k);
            unsigned int cd = __byte_perm(c, d, 0x0040 + 0x11*k);
            dst[(j + 4*p + k) * (rows / 4) + i/4 + x] = __byte_perm(ab, cd, 0x5410);
        }
    }
}
"""
