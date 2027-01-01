"""NVRTC input encoding and restoration for MOSS W8A8 projections."""
from ..models.cuda_sources import _CONVERT, _ROW_STEP

RESTORE = r"""
__device__ __forceinline__ float restore_channel(int value, float step, float2 v, char2 w) {
    return __fadd_rn(__fmul_rn((float)value, step), v.x * w.x + v.y * w.y);
}
"""

# The ordinary torch._int_mm path also needs the correction before rounding.
DECODE = _CONVERT + RESTORE + r"""
extern "C" __global__ void lp_split_decode(const int2 *acc, const float *steps,
        const float *scale, int count, const float2 *high, const char2 *columns,
        unsigned *out, int pairs) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;
    int row = blockIdx.y, idx = row * pairs + pair, col = 2 * pair;
    int2 d = acc[idx];
    float2 v = high[row];
    float step = steps[row];
    float x = restore_channel(d.x, step, v, columns[col]) * scale[count == 1 ? 0 : col];
    float y = restore_channel(d.y, step, v, columns[col+1]) * scale[count == 1 ? 0 : col+1];
    out[idx] = (unsigned)write_bf(x) | ((unsigned)write_bf(y) << 16);
}
"""

ENCODE = _CONVERT + _ROW_STEP + r"""
extern "C" __global__ void lp_split_encode(const unsigned short *x, signed char *q,
                                            float *steps, float2 *high) {
    int lane = threadIdx.x, start = blockIdx.x * WIDTH;
    float values[WIDTH/256], peak = 0.f;
    if (!lane)
        high[blockIdx.x] = make_float2(read_bf(x[start+FIRST]), read_bf(x[start+SECOND]));
    #pragma unroll
    for (int j = 0; j < WIDTH/256; ++j) {
        int col = j*256 + lane;
        float v = col == FIRST || col == SECOND ? 0.f : read_bf(x[start+col]);
        peak = fmaxf(peak, isfinite(v) ? fabsf(v) : __int_as_float(0x7f800000));
        values[j] = v;
    }
    float inv = 1.f / row_step(peak, steps);
    #pragma unroll
    for (int j = 0; j < WIDTH/256; ++j)
        q[start+j*256+lane] = (signed char)__float2int_rn(values[j] * inv);
}
"""
