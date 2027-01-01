"""Fuse an INT8 base projection's epilogue with the BF16 LoRA up projection.

One warp owns a 16x16 output tile. Accumulate two 16x8 tiles using BF16 tensor
cores and FP32 accumulators. The frozen result still rounds to BF16 before the
adapter is added. The caller has checked rank, divisibility and alignment.
"""

from ..models.cuda_sources import _CONVERT, _MMA

UP = _CONVERT + _MMA + r"""
extern "C" __global__ void lp_lora_up(const int2 *accum, const float *steps, const float *weights,
                                      int per_channel, const unsigned *low, const unsigned *up,
                                      unsigned *out, int rows, int cols, double alpha) {
    int group = threadIdx.x / 4, pair = threadIdx.x % 4;
    // Eight horizontal warps read adjacent accumulator tiles for the same
    // tokens. Four vertical warps retain the original layout everywhere else.
    bool horizontal = blockDim.y == 8;
    int start = (horizontal ? blockIdx.y : blockIdx.y * 4 + threadIdx.y) * 16;
    if (start >= rows) return;
    int row = start + group;
    int col = (horizontal ? blockIdx.x * 8 + threadIdx.y : blockIdx.x) * 16;
    float d[2][4] = {};
    // A and B are packed as pairs of consecutive BF16 values along the rank.
    // Tail rows are zeroed so the whole warp executes every MMA.
    #pragma unroll
    for (int k = 0; k < RANK / 16; ++k) {
        int offset = k * 8 + pair;
        int i = row * (RANK / 2) + offset;
        unsigned a0 = row < rows ? low[i] : 0;
        unsigned a1 = row + 8 < rows ? low[i + 4 * RANK] : 0;
        unsigned a2 = row < rows ? low[i + 4] : 0;
        unsigned a3 = row + 8 < rows ? low[i + 4 * RANK + 4] : 0;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            int j = (col + group + 8 * n) * (RANK / 2) + offset;
            mma(d[n], a0, a1, a2, a3, up[j], up[j + 4]);
        }
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        int j = col / 2 + 4 * n + pair;
        float2 w = per_channel ? ((const float2 *)weights)[j] : make_float2(weights[0], weights[0]);
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            int i = row + 8 * m;
            if (i < rows) {
                float s = steps[i];
                int pos = i * (cols / 2) + j;
                int2 z = accum[pos];
                float x = read_bf(write_bf((float)z.x * s * w.x));
                float y = read_bf(write_bf((float)z.y * s * w.y));
                unsigned lo = write_bf(x + d[n][2 * m] * (float)alpha);
                unsigned hi = write_bf(y + d[n][2 * m + 1] * (float)alpha);
                out[pos] = lo | (hi << 16);
            }
        }
    }
}
"""
