"""Fused inverse of NVFP4 dX and the detached BF16 LoRA input gradient."""

from ..models.convrot_mma import SIGNS
from ..models.cuda_sources import _CONVERT, _MMA
from .grad_source import BF16_PAIR

# The previous BLAS probe chooses K=8 or K=16 only for the low-rank product.
# ConvRot always uses the K=16 rotation defined by convrot_mma.build().
DX = _CONVERT + SIGNS + BF16_PAIR + "\nnamespace rotation {\n" + _MMA + """
}
#define LP_LORA_K8 NARROW
""" + _MMA + r"""
// Each CTA owns entire 256-channel groups. The two warps for a 16-row strip
// share the same input, so stage all reads before any in-place stores.
extern "C" __global__ void lp_convrot_lora_dx(
        const unsigned *low, const float *weight, unsigned *dx, int rows, int cols) {
    constexpr int warps = TILE_ROWS / 8;
    int t = threadIdx.x, warp = t / 32, lane = t & 31;
    int group = lane / 4, pair = lane & 3;
    int base = blockIdx.y * TILE_ROWS;
    int col = blockIdx.x * 256;
    __shared__ __align__(16) unsigned tile[TILE_ROWS][128];
    __shared__ unsigned mat[RANK/2][256];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int y = j * warps + warp;
        int offset = (base+y) * (cols/8) + col/8 + lane;
        uint4 v = base+y < rows ? ((const uint4 *)dx)[offset] : make_uint4(0,0,0,0);
        ((uint4 *)tile[y])[lane ^ (y & 7)] = v;
    }
    #pragma unroll
    for (int c = t; c < 256; c += warps * 32) {
        #pragma unroll
        for (int k = 0; k < RANK/2; ++k) {
            int offset = 2 * k * cols + col + c;
            mat[k][c ^ ((k & 3) * 8)] = pack(weight[offset], weight[offset + cols]);
        }
    }
    __syncthreads();

    int y = (warp >> 1) * 16 + group, row = base + y;
    int half_col = (warp & 1) * 128;
    float delta[16][4] = {};
    #pragma unroll
    for (int k = 0; k < RANK/2; k += 8) {
        int offset = row * (RANK/2) + k + pair;
        unsigned a = row < rows ? low[offset] : 0;
        unsigned b = row+8 < rows ? low[offset + 4*RANK] : 0;
        unsigned c = row < rows ? low[offset+4] : 0;
        unsigned d = row+8 < rows ? low[offset+4 + 4*RANK] : 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int channel = (half_col + j*8 + group) ^ (pair * 8);
            mma(delta[j], a, b, c, d, mat[k+pair][channel], mat[k+4+pair][channel]);
        }
    }
    unsigned addend[16][2];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        addend[j][0] = pack(delta[j][0], delta[j][1]);
        addend[j][1] = pack(delta[j][2], delta[j][3]);
    }
    unsigned lo = signs(group ^ (2 * pair)), hi = signs(group ^ (2 * pair) ^ 8);
    float acc[16][4] = {};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int p = (8*k + pair) ^ (group*4);
        unsigned a = tile[y][p], b = tile[y+8][p];
        unsigned c = tile[y][p ^ 4], d = tile[y+8][p ^ 4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned mask = ((0x7888u >> ((half_col / 16 + j) ^ k)) & 1u) * 0x80008000u;
            rotation::mma(acc[2*j], a, b, c, d, lo ^ mask, hi ^ mask);
            rotation::mma(acc[2*j+1], a, b, c, d, hi ^ mask, lo ^ mask);
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (row + 8*h < rows) {
                int i = (row + 8*h) * (cols/2) + (col+half_col)/2 + j*4 + pair;
                dx[i] = add(pack(acc[j][2*h], acc[j][2*h+1]), addend[j][h]);
            }
        }
    }
}
"""
