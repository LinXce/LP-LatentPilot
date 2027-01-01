"""Header-free NVRTC code for Krea 2's frozen normalization and split gates.

Keep all BF16 rounding points used in the ordinary graph. In particular the
normalization weights and the rotary coefficients are FP32, but the inputs to
RoPE, the time modulation and the SiLU product are already rounded to BF16.
"""

from ...models.cuda_sources import _CONVERT

_COMMON = _CONVERT + r"""
__device__ __forceinline__ float bf(float x) {
    return read_bf(write_bf(x));
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, bit);
    return v;
}
"""

# One 256-thread block per image/text token. The derivative of RMSNorm is
# inv_rms * (g - xn * mean(xn * g)), where xn = x * inv_rms and the weight
# and time factors have already been applied to g. Both factors are frozen.
MOD = _COMMON + r"""
extern "C" __global__ void k2_mod(const unsigned short *x, const float *w,
                                  const unsigned short *m, const unsigned short *dy,
                                  float *inv, unsigned short *out, int tokens,
                                  int offset, int backward) {
    int start = blockIdx.x * 6144;
    int base = ((blockIdx.x / tokens) * 6 + offset) * 6144;
    int lane = threadIdx.x;
    float val[24], grad[24], sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        int j = lane + 256 * i;
        float a = read_bf(x[start + j]);
        val[i] = a;
        if (backward) {
            float s = bf(1.f + read_bf(m[base + j]));
            float g = bf(read_bf(dy[start + j]) * s) * (1.f + w[j]);
            grad[i] = g;
            sum += a * g;
        } else {
            sum += a * a;
        }
    }
    __shared__ float sums[8];
    sum = warp_sum(sum);
    if (!(lane & 31)) sums[lane >> 5] = sum;
    __syncthreads();
    sum = sums[lane & 7];
    #pragma unroll
    for (int bit = 4; bit; bit >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, bit);
    float mean = sum / 6144.f;
    float r = backward ? inv[blockIdx.x] : rsqrtf(mean + 1.e-5f);
    if (!backward && !lane) inv[blockIdx.x] = r;
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        int j = lane + 256 * i;
        float result;
        if (backward) {
            result = (grad[i] - (val[i] * r) * (mean * r)) * r;
        } else {
            float normal = bf((val[i] * r) * (1.f + w[j]));
            float s = bf(1.f + read_bf(m[base + j]));
            result = bf(normal * s) + read_bf(m[base + 6144 + j]);
        }
        out[start + j] = write_bf(result);
    }
}
"""

# One warp owns one 128-channel head. Each lane handles two adjacent pairs,
# preserving Krea's interleaved (real, imaginary) layout. In dX apply the
# transpose of that rotation before the RMSNorm derivative.
ROPE = _COMMON + r"""
extern "C" __global__ void k2_rope(const unsigned short *x, const float *w,
                                   const float *c, const float *s, const unsigned short *dy,
                                   float *inv, unsigned short *out, int rows, int heads,
                                   int tokens, int backward) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    int start = row * 128;
    int angle = (row / heads % tokens) * 128;
    float a[2], b[2], da[2], db[2], sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int j = 2 * lane + 64 * i;
        a[i] = read_bf(x[start + j]);
        b[i] = read_bf(x[start + j + 1]);
        if (backward) {
            float g = read_bf(dy[start + j]), h = read_bf(dy[start + j + 1]);
            float u = bf(bf(g * c[angle + j]) + bf(h * s[angle + j + 1]));
            float v = bf(bf(h * c[angle + j + 1]) - bf(g * s[angle + j]));
            da[i] = u * (1.f + w[j]);
            db[i] = v * (1.f + w[j + 1]);
            sum += a[i] * da[i] + b[i] * db[i];
        } else {
            sum += a[i] * a[i] + b[i] * b[i];
        }
    }
    float mean = warp_sum(sum) / 128.f;
    float r = backward ? inv[row] : rsqrtf(mean + 1.e-5f);
    if (!backward && !lane) inv[row] = r;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int j = 2 * lane + 64 * i;
        float u, v;
        if (backward) {
            u = (da[i] - (a[i] * r) * (mean * r)) * r;
            v = (db[i] - (b[i] * r) * (mean * r)) * r;
        } else {
            float p = bf((a[i] * r) * (1.f + w[j]));
            float q = bf((b[i] * r) * (1.f + w[j + 1]));
            u = __fmul_rn(p, c[angle + j]) - __fmul_rn(q, s[angle + j]);
            v = __fmul_rn(q, c[angle + j + 1]) + __fmul_rn(p, s[angle + j + 1]);
        }
        out[start + j] = write_bf(u);
        out[start + j + 1] = write_bf(v);
    }
}
"""

# Attention gates use sigmoid, FFN gates use SiLU. Both load separate gate
# and value projections so no temporary concatenation or split is needed.
GATE = _COMMON + r"""
extern "C" __global__ void k2_gate(const unsigned short *x, const unsigned short *v,
                                   const unsigned short *dy, unsigned short *first,
                                   unsigned short *second, int n, int silu, int backward) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float a = read_bf(x[j]);
    float s = 1.f / (1.f + expf(-a));
    float act = bf(silu ? a * s : s);
    if (!backward) {
        first[j] = write_bf(act * read_bf(v[j]));
    } else {
        float g = read_bf(dy[j]);
        if (backward & 1) {
            float incoming = bf(g * read_bf(v[j]));
            // Sigmoid backward multiplies in BF16. SiLU uses FP32.
            float dx = silu ? incoming * s * (1.f + a * (1.f - s))
                            : bf(incoming * bf(1.f - act)) * act;
            first[j] = write_bf(dx);
        }
        if (backward & 2) second[j] = write_bf(g * act);
    }
}
"""
