"""Byte tensor-core GEMM with a BF16 (optionally LoRA/LoKr) epilogue.

The caller checks contiguous operands, 16-byte alignment, whole output tiles
and K steps. Only the token dimension is ragged. No global INT32/FP32 output.
The FP8 path is separately requested, compiled and checked on SM89+.
"""
from ..models.cuda_sources import _CONVERT, _MMA, SITU
from .moss_split_source import RESTORE

SOURCE = _CONVERT + _MMA + "\n#if LP_PAIRED\n" + SITU + "\n#endif\n" + "\n#if LP_SPLIT\n" + RESTORE + "\n#endif\n" + r"""
// One 128x128 tile, four warps. Each shared row contains four 16-byte
// vectors. XOR the vector number so eight consecutive rows use all 32 banks.
__device__ __forceinline__ int swizzle(int row, int vec) {
    return row * 4 + (vec ^ ((row >> 1) & 3));
}

__device__ __forceinline__ void stage(unsigned sm, const int4 *a, const int4 *b,
                                       int rows, int k4, int tile, int n4) {
    int t = threadIdx.x;
    int off = (t & 3) + tile * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = (t >> 2) + j * 32;
        unsigned dst = sm + swizzle(row, t & 3) * 16;
        int n = row < rows ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(a + (row < rows ? row : 0) * k4 + off), "r"(n));
#if LP_DIRECT
        // dX reads W[K,N] as-is. Coalesce eight vectors per K row and
        // swizzle their destinations for the transposing matrix load.
        int kr = (t >> 3) + 16 * j, v = t & 7;
        unsigned bt = sm + 8192 + (kr * 8 + (v ^ (kr & 7))) * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(bt), "l"(b + (tile * 64 + kr) * n4 + v));
#else
#if LP_PAIRED
        // Neighboring warps compute the SiTU factors of the same channels.
        int weight_row = (row & 63) + (row >> 6) * 8192;
#else
        int weight_row = row;
#endif
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst + 8192), "l"(b + weight_row * k4 + off));
#endif
    }
}

__device__ __forceinline__ uint4 fragment(unsigned addr) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

#if LP_DIRECT
__device__ __forceinline__ uint4 fragment_transposed(unsigned base, int row, int vec) {
    // A .b16 transposing load also works on SM80/89. The first 8 lanes
    // supply K = 0,1,4,5,... and the next 8 supply K = 2,3,6,7,...
    row = (row & ~15) | ((row & 6) << 1) | ((row & 8) >> 2) | (row & 1);
    unsigned addr = base + 8192 + (row * 8 + (vec ^ (row & 7))) * 16;
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    // Separate even and odd columns. Each register now holds four K bytes.
    return make_uint4(__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.x, v.y, 0x7531),
                      __byte_perm(v.z, v.w, 0x6420), __byte_perm(v.z, v.w, 0x7531));
}
#endif

#if LP_FP8
using Accumulator = float;
#define LP_REG "+f"
#if LP_E5
#define LP_MMA "f32.e4m3.e5m2.f32 "
#else
#define LP_MMA "f32.e4m3.e4m3.f32 "
#endif
#else
using Accumulator = int;
#define LP_REG "+r"
#define LP_MMA "s32.s8.s8.s32 "
#endif
__device__ __forceinline__ void imul(Accumulator *d, uint4 a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col." LP_MMA
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : LP_REG(d[0]), LP_REG(d[1]), LP_REG(d[2]), LP_REG(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned pack(float x, float y) {
    unsigned u;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(y), "f"(x));
    return u;
}

extern "C" __global__ void __launch_bounds__(128) lp_int8_gemm(
        const int4 *a, const int4 *b, const float *s, const float *weights,
        unsigned *out, int rows, int cols, int k4, int count
#if LP_ADD_GATE
        , const unsigned *residual, const unsigned *gain, int tokens, int stride
#elif LP_DIRECT && RANK
        , const unsigned *low, const float *down, double alpha
#elif RANK
        , const unsigned *low, const unsigned *up, double alpha
#elif LOKR
        , double alpha
#endif
#if LP_SPLIT
        , const float2 *high, const char2 *columns
#endif
        ) {
    int t = threadIdx.x, lane = t & 31;
#if LP_GROUPED || LP_DIRECT
    // A slab keeps only gridDim.x token tiles live as we visit the columns.
    // The final slab may contain padding blocks. The whole CTA exits together.
    int r = (blockIdx.z * gridDim.x + blockIdx.x) * 128, c = blockIdx.y * 128;
    if (r >= rows) return;
#else
    // Reuse the same projection weights across adjacent token tiles.
    int id = blockIdx.y * gridDim.x + blockIdx.x;
    int r = (id % gridDim.y) * 128, c = (id / gridDim.y) * 128;
#endif
#if LP_PAIRED
    c /= 2;
#endif
    int wm = (t >> 6) * 64, wn = ((t >> 5) & 1) * 64;
    a += r * k4;
#if LP_DIRECT
    b += c / 16;
#else
    b += c * k4;
#endif
    __shared__ int4 buf[3 * 1024];
    unsigned sm = (unsigned)__cvta_generic_to_shared(buf);
    Accumulator d[4][8][4] = {};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        stage(sm + j * 16384, a, b, rows - r, k4, j, cols/16);
        asm volatile("cp.async.commit_group;");
    }
    int ld = swizzle(lane & 15, lane >> 4) * 16;
    // On SM 120, unroll two rotations of the three-stage pipeline. K may
    // still be any multiple of 64. NVRTC emits the residual iterations.
#if __CUDA_ARCH__ == 1200
    #pragma unroll 6
#else
    #pragma unroll 1
#endif
    for (int k = 0; k < k4 / 4; ++k) {
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        if (k + 2 < k4 / 4)
            stage(sm + ((k + 2) % 3) * 16384, a, b, rows - r, k4, k + 2, cols/16);
        asm volatile("cp.async.commit_group;");
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned src = sm + (k % 3) * 16384 + (ld ^ (h * 32));
            uint4 x[4], y[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = fragment(src + 64 * (wm + i * 16));
#if LP_DIRECT
                y[i] = fragment_transposed(sm + (k % 3) * 16384, lane + 32*h, wn/16 + i);
#else
                y[i] = fragment(src + 8192 + 64 * (wn + i * 16));
#endif
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    imul(d[i][2*j], x[i], y[j].x, y[j].z);
                    imul(d[i][2*j+1], x[i], y[j].y, y[j].w);
                }
            }
        }
    }

    // Recycle both input tiles for a bank-swizzled 128x128 BF16 tile.
    __syncthreads();
    int group = lane >> 2, pair = lane & 3;
#if LP_DIRECT && RANK
    // Last 16 KiB of the staging buffer, disjoint from the BF16 output.
    // Cast the FP32 LoRA parameter just once per tile.
    static_assert(RANK <= 64, "input-gradient tile exceeds remaining shared memory");
    unsigned (*mat)[128] = (unsigned (*)[128])(buf + 2048);
    #pragma unroll
    for (int k = 0; k < RANK/2; ++k) {
        int index = 2 * k * cols + c + t;
        mat[k][t ^ ((k & 3) * 8)] = pack(down[index], down[index + cols]);
    }
    __syncthreads();
#endif
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
#if LP_DIRECT
        // The two MMAs cover the even and odd columns of the same 16-wide
        // tile. Reassemble column pairs just once, outside the K loop.
        int pos = (c+wn)/2 + (j/2)*8 + 2*pair + (j&1);
#else
        int col = c + wn + 8*j;
        int pos = col/2 + pair;
#endif
        #if LP_PAIRED
        const int weight_pos = pos + (wn ? (8192-64)/2 : 0);
#else
        const int weight_pos = pos;
#endif
        float2 w = count > 1 ? ((const float2 *)weights)[weight_pos] : make_float2(1.f, 1.f);
        if (count == 1) w = make_float2(weights[0], weights[0]);
#if LP_SPLIT
        char2 wx = columns[pos*2], wy = columns[pos*2+1];
#endif
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = r + wm + group + 16*i;
#if RANK
            float u[4] = {};
            #pragma unroll
            for (int t = 0; t < RANK/2; t += 8) {
                int p = row * (RANK/2) + pair + t;
#if LP_DIRECT
                // Match the even/odd pairs assembled for the byte accumulator.
                int channel = (wn + (j/2)*16 + (j&1)*2 + (group/2)*4+(group&1)) ^ (pair*8);
                unsigned b0 = mat[t+pair][channel], b1 = mat[t+4+pair][channel];
#else
                int q = (col + group) * (RANK/2) + pair + t;
                unsigned b0 = up[q], b1 = up[q+4];
#endif
                mma(u, row < rows ? low[p] : 0, row+8 < rows ? low[p+4*RANK] : 0,
                    row < rows ? low[p+4] : 0, row+8 < rows ? low[p+4*RANK+4] : 0,
                    b0, b1);
            }
#endif
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int m = row + h * 8;
                if (m < rows) {
                    float step = s[m];
#if LP_SPLIT
                    // The two BF16 inputs were excluded from the activation
                    // scale. Restore them before scaling W and rounding to BF16.
                    float2 v = high[m];
                    float x = restore_channel(d[i][j][2*h], step, v, wx) * w.x;
                    float y = restore_channel(d[i][j][2*h+1], step, v, wy) * w.y;
#elif LP_DIRECT
                    float x = (float)d[i][j&~1][2*h+(j&1)] * step * w.x;
                    float y = (float)d[i][j|1][2*h+(j&1)] * step * w.y;
#else
                    float x = (float)d[i][j][2*h] * step * w.x;
                    float y = (float)d[i][j][2*h+1] * step * w.y;
#endif
#if LOKR
                    // Each CTA owns its output tile. Read the native BF16
                    // projection before the block barrier and final store.
                    unsigned base = pack(x, y);
                    unsigned low = out[m * (cols/2) + pos];
                    unsigned delta = pack(read_bf(low) * (float)alpha, read_bf(low >> 16) * (float)alpha);
                    x = read_bf(base) + read_bf(delta);
                    y = read_bf(base >> 16) + read_bf(delta >> 16);
#elif LP_DIRECT && RANK
                    // dLow already includes alpha. Preserve both BF16 roundings
                    // before the sum, exactly as in the two separate launches.
                    unsigned base = pack(x, y), delta = pack(u[2*h], u[2*h+1]);
                    x = read_bf(base) + read_bf(delta);
                    y = read_bf(base >> 16) + read_bf(delta >> 16);
#elif RANK
                    unsigned base = pack(x, y);
                    x = read_bf(base) + u[2*h] * (float)alpha;
                    y = read_bf(base >> 16) + u[2*h+1] * (float)alpha;
#endif
                    int dest = (m-r)*64 + ((pos-c/2) ^ (((m-r)&7)*4));
#if LP_ADD_GATE
                    const unsigned orig = residual[m*(cols/2) + pos];
                    const unsigned g = gain[(m/tokens)*stride + pos];
                    unsigned z = pack(x, y);
                    x = fmaf(read_bf(z), read_bf(g), read_bf(orig));
                    y = fmaf(read_bf(z >> 16), read_bf(g >> 16), read_bf(orig >> 16));
#endif
                    ((unsigned *)buf)[dest] = pack(x, y);
                }
            }
        }
    }
    // Store full 16-byte vectors, including an incomplete final token tile.
    __syncthreads();
#if LP_PAIRED
    #pragma unroll
    for (int base = 0; base < 128; base += 16) {
        int row = base + t/8;
        if (r+row >= rows) continue;
        int index = row*16 + ((t&7) ^ (row&7));
        int4 h = buf[index], g = buf[index+8];
        unsigned left[4] = {(unsigned)h.x, (unsigned)h.y, (unsigned)h.z, (unsigned)h.w};
        unsigned right[4] = {(unsigned)g.x, (unsigned)g.y, (unsigned)g.z, (unsigned)g.w};
        unsigned dest[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned a = situ_bf(left[j], right[j]);
            unsigned b = situ_bf(left[j]>>16, right[j]>>16);
            dest[j] = a | (b<<16);
        }
        ((uint4 *)out)[(r+row)*1024 + c/8 + (t&7)] = make_uint4(dest[0], dest[1], dest[2], dest[3]);
    }
#else
    #pragma unroll
    for (int y = 0; y < 128; y += 8) {
        int row = y + t/16;
        if (r + row < rows) {
            int4 v = buf[row*16 + ((t&15) ^ (row&7))];
            ((int4 *)out)[(r+row)*(cols/8) + c/8 + (t&15)] = v;
        }
    }
#endif
}
"""
