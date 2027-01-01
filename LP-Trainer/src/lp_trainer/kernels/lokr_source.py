"""Eight-way LoKr mixing in [token, factor, channel] layout."""
from ..models.cuda_sources import _CONVERT, _MMA


MIX = _CONVERT + _MMA + r"""
__device__ __forceinline__ unsigned pair_bf(unsigned short a, unsigned short b) {
    return (unsigned)a | ((unsigned)b << 16);
}

// A warp owns 16 channels of one token. Multiply X^T by W1^T (or W1
// in backward). The upper half of the tensor-core contraction is zero.
// Keep the output in the native layout for both adjacent projections.
extern "C" __global__ void lp_lokr_mix(
        const unsigned short *x, const unsigned short *w, unsigned short *out,
        int width, int channels, int backward, const unsigned short *saved,
        unsigned *packed_grad, unsigned *packed_input) {
    int offset = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (offset >= channels) return;
    int group = (threadIdx.x & 31) / 4, pair = threadIdx.x & 3;
    int token = offset / width;
    int start = token * 7 * width + offset + group;
    int a = start + 2 * pair * width;
    unsigned x0 = pair_bf(x[a], x[a+width]);
    unsigned x1 = pair_bf(x[a+8], x[a+8+width]);
    unsigned wt = backward ? pair_bf(w[16*pair+group], w[16*pair+group+8])
                           : pair_bf(w[8*group+2*pair], w[8*group+2*pair+1]);
    float acc[4] = {};
    mma(acc, x0, x1, 0, 0, wt, 0);
    out[a] = write_bf(acc[0]);
    out[a+width] = write_bf(acc[1]);
    out[a+8] = write_bf(acc[2]);
    out[a+8+width] = write_bf(acc[3]);
    if (backward) {
        // Pack the two inputs for the original dW1 GEMM in the same pass.
        // This keeps its full reduction length, order and BF16 boundary.
        int dest = (offset + group) * 4 + pair;
        packed_grad[dest] = x0;
        packed_grad[dest+32] = x1;
        packed_input[dest] = pair_bf(saved[a], saved[a+width]);
        packed_input[dest+32] = pair_bf(saved[a+8], saved[a+8+width]);
    }
}
"""
