"""Accumulate the BF16 LoRA input gradient without a transpose or a full dX temporary."""
from ..models.cuda_sources import _CONVERT, _MMA

BF16_PAIR = r"""
__device__ __forceinline__ unsigned pack(float x, float y) {
    unsigned u;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(y), "f"(x));
    return u;
}

__device__ __forceinline__ unsigned add(unsigned x, unsigned y) {
#if __CUDA_ARCH__ >= 900
    unsigned u;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(u) : "r"(x), "r"(y));
    return u;
#else
    return pack(read_bf(x) + read_bf(y), read_bf(x >> 16) + read_bf(y >> 16));
#endif
}

"""

DX = _CONVERT + _MMA + BF16_PAIR + r"""
extern "C" __global__ void lp_lora_dx(const unsigned *low, const float *weight,
                                       unsigned *out, int rows, int cols) {
    // 128 threads, 128x128 output. Pack the FP32 parameter once in shared
    // memory in the same BF16 precision used by the original linear op.
    int t = threadIdx.x, pair = t % 4, group = (t & 31) / 4;
    int r = blockIdx.y * 128 + (t / 32) * 32;
    int col = blockIdx.x * 128;
    __shared__ unsigned mat[RANK/2][128];
    #pragma unroll
    for (int k = 0; k < RANK/2; ++k) {
        int index = 2 * k * cols + col + t;
        mat[k][t ^ ((k & 3) * 8)] = pack(weight[index], weight[index + cols]);
    }
    __syncthreads();
    float acc[2][16][4] = {};
    #pragma unroll
    for (int k = 0; k < RANK/2; k += 8) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int row = r + group + 16 * i;
            int offset = row * (RANK/2) + k + pair;
            unsigned a = row < rows ? low[offset] : 0;
            unsigned b = row + 8 < rows ? low[offset + 4*RANK] : 0;
            unsigned c = row < rows ? low[offset + 4] : 0;
            unsigned d = row + 8 < rows ? low[offset + 4*RANK + 4] : 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int channel = (j * 8 + group) ^ (pair * 8);
                mma(acc[i][j], a, b, c, d, mat[k+pair][channel], mat[k+4+pair][channel]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = r + group + 16*i + 8*h;
            if (row >= rows) continue;
            int start = row * (cols/2) + col/2 + pair;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                // Round the adapter product first, then add the frozen dX.
                int idx = start + j * 4;
                unsigned grad = pack(acc[i][j][2*h], acc[i][j][2*h+1]);
                out[idx] = add(out[idx], grad);
            }
        }
    }
}
"""
