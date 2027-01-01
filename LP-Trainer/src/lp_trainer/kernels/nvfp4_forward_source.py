"""SM12x NVFP4 GEMM. Two activation terms share W and accumulate in FP32."""

from .nvfp4_source import _COMMON

ENCODE = _COMMON + r"""
extern "C" __global__ void lp_fp4_acts(
        const uint4 *src, unsigned *dst, unsigned char *sf, float *alpha,
        int groups, unsigned *resid, unsigned char *sf2) {
    // One row per CTA. The two operands use the very same FP32 row
    // multiplier so both terms can accumulate before a single BF16 cast.
    int r=blockIdx.x, t=threadIdx.x;
    int vectors=groups*2, off=r*vectors;
    unsigned top=0;
    for(int j=t;j<vectors;j+=blockDim.x){
        uint4 v=src[off+j];
        unsigned high = max(max(v.x & 0x7fff0000u, v.y & 0x7fff0000u),
                            max(v.z & 0x7fff0000u, v.w & 0x7fff0000u)) >> 16;
        unsigned low = max(max(v.x & 0x7fffu, v.y & 0x7fffu),
                           max(v.z & 0x7fffu, v.w & 0x7fffu));
        top = max(top, max(high, low));
    }
    top=__reduce_max_sync(0xffffffff,top);
    __shared__ unsigned peaks[8];
    __shared__ float factor;
    if(!(t&31)) peaks[t>>5]=top;
    __syncthreads();
    if(t<32){
        top=__reduce_max_sync(0xffffffff,t<(blockDim.x>>5)?peaks[t]:0u);
        if(!t){
            float high=__uint_as_float(top<<16);
            factor=(high<1.e-30f?1.e-30f:high)*(1.f/2688.f);
            alpha[r]=factor;
        }
    }
    __syncthreads();
    for (int j0=t; j0<vectors; j0+=blockDim.x) {
        int i = off+j0;
        uint4 v = src[i];
        float a[8], peak = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            // The checkpoint and this vector both place even columns in
            // the high nibble. No need to permute the paged weight.
            a[j] = read_bf(((unsigned short *)&v)[j^1]);
            peak = fmaxf(fabsf(a[j]), peak);
        }
        unsigned mask = __activemask();
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1));
        int index = sf_index(r, j0/2, groups);
        float inv, step;
        unsigned char code = block_scale(peak, factor, inv, step);
        unsigned packed = pack8(a, inv);
        dst[i] = packed;
        if (!(i & 1)) sf[index] = code;
        // Lookup twice the E2M1 magnitude and subtract the actual rounded
        // first term. No global intermediate or second peak pass.
        peak = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned e = (packed >> (4*j)) & 15;
            float mag = float(__byte_perm(0x03020100, 0x0c080604, e & 7) & 255);
            a[j] = fmaf((e & 8) ? mag : -mag, .5f*step, a[j]);
            peak = fmaxf(fabsf(a[j]), peak);
        }
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1));
        code = block_scale(peak, factor, inv);
        resid[i] = pack8(a, inv);
        if (!(i & 1)) sf2[index] = code;
    }
}
"""

GEMM = r"""
// Stage 128 rows of each of X0, X1 and W (64 nibbles per row),
// followed by 128 x 4 block scales per matrix. A three-stage pipeline
// consumes 41,472 bytes, smaller than the static shared-memory limit.
__device__ __forceinline__ int layout(int row, int vec) {
    return row * 2 + (vec ^ ((row >> 2) & 1));
}

__device__ __forceinline__ void cp4(unsigned dst, const unsigned *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src));
}

__device__ __forceinline__ void stage(unsigned sm, const int4 *a, const int4 *a1, const int4 *b,
        const unsigned *sa, const unsigned *sa1, const unsigned *sb, int rows, int tiles, int k) {
    int t = threadIdx.x;
    int off = (t & 1) + k * 2;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int row = (t >> 1) + j * 64;
        unsigned dst = sm + layout(row, t & 1) * 16;
        int n = row < rows ? 16 : 0;
        int pos = (row < rows ? row : 0) * (tiles*2) + off;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(a+pos), "r"(n));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst+4096), "l"(a1+pos), "r"(n));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst+8192), "l"(b+row*(tiles*2)+off));
    }
    int offset=k*128+t;
    cp4(sm+12288+t*4,sa+offset);
    cp4(sm+12800+t*4,sa1+offset);
    cp4(sm+13312+t*4,sb+offset);
}

__device__ __forceinline__ uint4 fragment(unsigned addr) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}
template<int A, int B>
__device__ __forceinline__ void mul4(float *d, uint4 a, unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, %12}, %11, {0, %13};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1),
                   "r"(sa), "r"(sb), "n"(A), "n"(B));
}
template<int I, int J>
__device__ __forceinline__ void product(float d[4][8][4], uint4 a, uint4 b, unsigned sa, unsigned sb) {
    mul4<I%2,(2*J)%4>(d[I][J*2],a,b.x,b.z,sa,sb);
    mul4<I%2,(2*J+1)%4>(d[I][J*2+1],a,b.y,b.w,sa,sb);
}
__device__ __forceinline__ unsigned pack(float x, float y) {
    unsigned u;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(y), "f"(x));
    return u;
}

extern "C" __global__ void __launch_bounds__(128) lp_nvfp4_residual(
        const int4 *a, const int4 *a1, const int4 *b,
        const unsigned *sa, const unsigned *sa1, const unsigned *sb,
        const float *ax, const float *aw, int4 *out, int rows, int cols, int tiles) {
    int t = threadIdx.x, lane = t & 31;
    int r = blockIdx.x * 128, c = blockIdx.y * 128;
    int wm = (t >> 6) * 64, wn = ((t >> 5) & 1) * 64;
    a += r*tiles*2;
    a1 += r*tiles*2;
    b += c*tiles*2;
    sa += r*tiles;
    sa1 += r*tiles;
    sb += c*tiles;
    __shared__ int4 buf[3*864];
    unsigned sm = (unsigned)__cvta_generic_to_shared(buf);
    float d[4][8][4] = {};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        stage(sm + j * 13824, a,a1,b,sa,sa1,sb,rows-r,tiles,j);
        asm volatile("cp.async.commit_group;");
    }
    int ld = layout(lane & 15, lane >> 4) * 16;
    // Each quad contributes the four scale bytes of one row per lane.
    // A selects rows g, g+8 then g+16, g+24. B selects one of the four.
    int sf = ((lane & 3)*8+(lane >> 2))*4;
    #pragma unroll 3
    for (int k = 0; k < tiles; ++k) {
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        if (k + 2 < tiles)
            stage(sm + ((k + 2) % 3)*13824, a,a1,b,sa,sa1,sb,rows-r,tiles,k+2);
        asm volatile("cp.async.commit_group;");
        unsigned src = sm + (k % 3)*13824 + ld;
        unsigned *scale = ((unsigned*)buf)+(k%3)*3456+3072+sf;
        uint4 y[4];
        unsigned sy0=scale[256+wn/32], sy1=scale[256+wn/32+1];
        #pragma unroll
        for (int j = 0; j < 4; j++) y[j] = fragment(src+8192+32*(wn+j*16));
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned sx0=scale[h*128+wm/32],sx1=scale[h*128+wm/32+1];
            uint4 x[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) x[i] = fragment(src+4096*h+32*(wm+i*16));
// PTX scale selectors are immediate operands, hence compile-time indices.
#define PAIR(I,J) product<I,J>(d, x[I], y[J], I < 2 ? sx0 : sx1, J < 2 ? sy0 : sy1)
#define ROW(I) PAIR(I,0);PAIR(I,1);PAIR(I,2);PAIR(I,3)
            ROW(0); ROW(1); ROW(2); ROW(3);
#undef ROW
#undef PAIR
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            #pragma unroll
            for (int h=0;h<2;h++) {
                int row=wm + (lane>>2) + i*16 + h*8;
                int pos=wn/2+4*j+(lane&3);
                float mult = (r+row < rows ? ax[r+row] : 0.f)*aw[0];
                int dest=row*64+(pos^((row&7)*4));
                ((unsigned*)buf)[dest]=pack(mult*d[i][j][h*2],mult*d[i][j][h*2+1]);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int y = 0; y < 128; y+=8) {
        int row=y+t/16;
        if (r+row < rows)
            out[(r+row)*(cols/8) + c/8 + (t&15)] = buf[row*16+((t&15)^(row&7))];
    }
}
"""
