"""CUDA pieces for the MOSS projection boundaries. All inputs use LP's BF16 rounding."""

from ..models.cuda_sources import _CONVERT, _ROW_STEP


# One warp handles 64 channels at a time. Preserve the BF16 edge for the
# adapter's parameter gradients. Only the frozen dX uses the scaled INT8 side.
GRADIENT = _CONVERT + _ROW_STEP + r"""
extern "C" __global__ void lp_moss_gradient(
        const unsigned *input, const unsigned *dy, const float *weights,
        unsigned *grad, unsigned short *q, float *steps, int tokens, int per_channel) {
    const int row = blockIdx.x, t = threadIdx.x;
#if LP_SITU
    constexpr int width = 8192, groups = 16, halves = 2;
#else
    constexpr int width = 3072, groups = 6, halves = 1;
#endif
    constexpr int pairs = width/2;
    float values[halves][groups][2], peak = 0.f;
    #pragma unroll
    for (int j = 0; j < groups; ++j) {
        const int col = j*256+t;
        const int a = row*(halves*pairs) + col;
        const unsigned upstream = dy[row*pairs+col];
#if LP_SITU
        const unsigned left = input[a], right = input[a+pairs];
#else
        const unsigned gain = input[(row/tokens)*pairs+col];
#endif
        unsigned bits[halves] = {};
        #pragma unroll
        for (int e=0; e<2; ++e) {
            const float delta = read_bf(upstream >> (16*e));
            unsigned short rounded[halves];
#if LP_SITU
            float h = read_bf(left >> (16*e)), g = read_bf(right >> (16*e));
            float window = tanhf(.25f * g), p = 1.f / (1.f + __expf(-g));
            float z = tanhf(.04f * h);
            rounded[0] = write_bf(delta * 4.f * window * p * (1.f - z*z));
            rounded[1] = write_bf(delta * 100.f * z * p * (.25f * (1.f - window*window) + window * (1.f - p)));
#else
            rounded[0] = write_bf(delta * read_bf(gain >> (16*e)));
#endif
            #pragma unroll
            for (int side=0; side<halves; ++side) {
                bits[side] |= (unsigned)rounded[side] << (16*e);
                float value = read_bf(rounded[side]) * weights[per_channel ? side*width+2*col+e : 0];
                peak = fmaxf(peak, isfinite(value) ? fabsf(value) : __int_as_float(0x7f800000));
                values[side][j][e] = value;
            }
        }
        #pragma unroll
        for (int side=0; side<halves; ++side)
            grad[a+side*pairs] = bits[side];
    }
    const float inv = 1.f / row_step(peak, steps);
    #pragma unroll
    for (int side=0; side<halves; ++side) {
        #pragma unroll
        for (int j = 0; j < groups; ++j) {
            unsigned u = __float2int_rn(values[side][j][0]*inv) & 255;
            unsigned v = __float2int_rn(values[side][j][1]*inv) & 255;
            q[(row*halves+side)*pairs+j*256+t] = u | (v<<8);
        }
    }
}
"""


def projection_source(pair):
    """Select a paired output tile or a residual epilogue in our byte GEMM."""
    from .gemm_source import SOURCE

    return (f"#define LP_PAIRED {int(pair)}\n#define LP_ADD_GATE {int(not pair)}\n"
            + SOURCE)
