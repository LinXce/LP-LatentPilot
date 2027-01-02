"""Single-image BF16 attention adjoint, head width 128, no padding or dropout."""
from ..models.cuda_sources import _CONVERT, _MMA


DELTA = _CONVERT + r"""
extern "C" __global__ void lp_row_dot(const unsigned short *out, const unsigned short *dy,
                                      float *delta, int n) {
    int row = blockIdx.x*4 + threadIdx.x/32, h = blockIdx.y, lane = threadIdx.x & 31;
    if (row >= n) return;
    int a = (row*24+h)*128 + lane;
    float s = 0.f;
    #pragma unroll
    for (int d = 0; d < 128; d += 32) s += read_bf(out[a+d]) * read_bf(dy[a+d]);
    for (int i = 16; i; i /= 2) s += __shfl_down_sync(0xffffffff, s, i);
    if (!lane) delta[h*n+row] = s;
}
"""


# The Q pass owns queries and streams K,V. The KV pass owns keys and streams
# Q,dO, reconstructing the transposed probabilities in registers. No dQ
# atomics, quadratic workspace, input copies, or dependence on CTA ordering.
ADJOINT = _CONVERT + _MMA + r"""
using bf = unsigned short;
constexpr int D = 128, S = 24*D, P = D+8;
__device__ __forceinline__ unsigned two(const bf *p) {
    return *reinterpret_cast<const unsigned*>(p);
}
__device__ __forceinline__ unsigned column(const bf *p) {
    return unsigned(p[0]) | (unsigned(p[P]) << 16);
}
__device__ __forceinline__ unsigned pack(float a, float b) {
    return unsigned(write_bf(a)) | (unsigned(write_bf(b)) << 16);
}
__device__ __forceinline__ void save(bf *out, int row, int n, int c, const float *val) {
    if (row < n)
        *reinterpret_cast<unsigned*>(out + row*S + c) = pack(val[0], val[1]);
    if (row+8 < n)
        *reinterpret_cast<unsigned*>(out + (row+8)*S + c) = pack(val[2], val[3]);
}
extern "C" __global__ void __launch_bounds__(128) lp_attn_vjp(
        const bf *x, const bf *y, const bf *u, const bf *v, const float *z,
        const float *delta, bf *dx, bf *dv, int n, int zstride) {
    __shared__ __align__(16) bf tile[2][16*P];
    int t = threadIdx.x, r = (t&31)/4, c = 2*(t&3);
    int head = blockIdx.y, row = blockIdx.x*64 + 16*(t>>5) + r;
    x += head*D; y += head*D; u += head*D; v += head*D;
    dx += head*D; dv += head*D;
    z += head*zstride; delta += head*n;
    unsigned left[2][2][16];
    #pragma unroll
    for (int a=0; a<2; ++a) {
        int i = row + 8*a;
        #pragma unroll
        for (int k=0; k<16; ++k) {
            int pos = i*S + k*8 + c;
            left[0][a][k] = i < n ? two(x+pos) : 0u;
            left[1][a][k] = i < n ? two(y+pos) : 0u;
        }
    }
    float acc[16][4] = {};
#if LP_KV
    float val[16][4] = {};
#endif
    for (int start=0; start<n; start+=16) {
        // Coalesced loads for the 16 streamed rows, padded in shared memory
        // so gathering a transposed BF16 pair does not hit one bank.
        #pragma unroll
        for (int a=0; a<2; ++a) {
            int tr = t/16 + 8*a, tc = (t&15)*8;
            int pos = (start+tr)*S + tc;
            int to = tr*P + tc;
            *reinterpret_cast<uint4*>(tile[0]+to) = start+tr < n ?
                *reinterpret_cast<const uint4*>(u+pos) : make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(tile[1]+to) = start+tr < n ?
                *reinterpret_cast<const uint4*>(v+pos) : make_uint4(0,0,0,0);
        }
        __syncthreads();
        float a[2][4] = {}, b[2][4] = {};
        #pragma unroll
        for (int k=0; k<16; k+=2) {
            #pragma unroll
            for (int j=0; j<2; ++j) {
                int at = (r+8*j)*P + 8*k + c;
                mma(a[j],left[0][0][k],left[0][1][k],left[0][0][k+1],left[0][1][k+1],
                    two(tile[0]+at),two(tile[0]+at+8));
                mma(b[j],left[1][0][k],left[1][1][k],left[1][0][k+1],left[1][1][k+1],
                    two(tile[1]+at),two(tile[1]+at+8));
            }
        }
        unsigned ds[4], pr[4];
        constexpr float scale = 0.08838834764831845f;
        #pragma unroll
        for (int j=0; j<2; ++j) {
            #pragma unroll
            for (int i=0; i<4; ++i) {
                int l = row + 8*(i/2), m = start + 8*j + c + (i&1);
                int query = LP_KV ? m : l;
                float prob = (l<n && m<n) ? __expf(a[j][i]*scale - z[query]) : 0.f;
                a[j][i] = prob;
                b[j][i] = (l<n && m<n) ? prob * (b[j][i]-delta[query]) * scale : 0.f;
            }
            #pragma unroll
            for (int i=0; i<2; ++i) {
                ds[2*j+i] = pack(b[j][2*i],b[j][2*i+1]);
                pr[2*j+i] = pack(a[j][2*i],a[j][2*i+1]);
            }
        }
        #pragma unroll
        for (int i=0; i<16; ++i) {
            int at = c*P + i*8 + r;
            mma(acc[i],ds[0],ds[1],ds[2],ds[3],column(tile[0]+at),column(tile[0]+at+8*P));
#if LP_KV
            mma(val[i],pr[0],pr[1],pr[2],pr[3],column(tile[1]+at),column(tile[1]+at+8*P));
#endif
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j=0; j<16; ++j) {
        save(dx,row,n,c+8*j,acc[j]);
#if LP_KV
        save(dv,row,n,c+8*j,val[j]);
#endif
    }
}
"""
