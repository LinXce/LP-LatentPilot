"""LoKr mixing in [token, factor, channel] layout. Specialize for 8 or 16."""
from ..models.cuda_sources import _CONVERT, _MMA

MIX = _CONVERT + _MMA + r"""
__device__ __forceinline__ unsigned pair_bf(unsigned short a, unsigned short b) {
    return (unsigned)a | ((unsigned)b << 16);
}

// A warp owns 16 channels of one token. Multiply X^T by W1^T (or W1
// in backward). Factor 8 zero-pads the high K half as before. Factor 16
// uses the whole K tile twice, sharing X between the two output groups.
// Keep the output in the native layout for both adjacent projections.
extern "C" __global__ void lp_lokr_mix(
        const unsigned short *x, const unsigned short *w, unsigned short *out,
        int width, int channels, int backward, const unsigned short *saved,
        unsigned *packed_grad, unsigned *packed_input) {
    int offset = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (offset >= channels) return;
    int group = (threadIdx.x & 31) / 4, pair = threadIdx.x & 3;
    int token = offset / width;
    constexpr int F = LP_LOKR_FACTOR;
    int start = token * (F - 1) * width + offset + group;
    int a = start + 2 * pair * width;
    unsigned lo[2] = {}, hi[2] = {};
    #pragma unroll
    for (int i = 0; i < F / 8; ++i) {
        int src = a + i * 8 * width;
        lo[i] = pair_bf(x[src], x[src+width]);
        hi[i] = pair_bf(x[src+8], x[src+8+width]);
        if (backward) {
            // Pack inputs for dW1 in [token, channel, factor] order.
            // Keep the original full-length GEMM and BF16 boundary.
            int dest = (offset + group) * (F / 2) + pair + 4 * i;
            packed_grad[dest] = lo[i];
            packed_grad[dest+4*F] = hi[i];
            packed_input[dest] = pair_bf(saved[src], saved[src+width]);
            packed_input[dest+4*F] = pair_bf(saved[src+8], saved[src+8+width]);
        }
    }
    #pragma unroll
    for (int j = 0; j < F / 8; ++j) {
        int col = group + 8 * j;
        unsigned wt[2] = {};
        #pragma unroll
        for (int i = 0; i < F / 8; ++i) {
            int k = pair * 2 + 8 * i;
            wt[i] = backward ? pair_bf(w[k*F+col], w[(k+1)*F+col])
                             : pair_bf(w[col*F+k], w[col*F+k+1]);
        }
        float acc[4] = {};
        mma(acc, lo[0], hi[0], lo[1], hi[1], wt[0], wt[1]);
        int dst = a + j * 8 * width;
        out[dst] = write_bf(acc[0]);
        out[dst+width] = write_bf(acc[1]);
        out[dst+8] = write_bf(acc[2]);
        out[dst+8+width] = write_bf(acc[3]);
    }
}
"""
