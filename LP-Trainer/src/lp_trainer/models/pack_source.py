"""Single pass per frozen matrix row. Four adjacent 16-bit values per lane."""

from .cuda_sources import ROW_WIDTHS

_READ = r"""
__device__ __forceinline__ float to_fp32(unsigned short raw) {
#if IS_BF
    return __uint_as_float((unsigned)raw << 16);
#else
    float h;
    asm("cvt.f32.f16 %0, %1;" : "=f"(h) : "h"(raw));
    return h;
#endif
}
"""

_ENCODE = r"""
__device__ __forceinline__ unsigned encode_pair(float a, float b) {
#if FP8
    unsigned short q;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q) : "f"(b), "f"(a));
    return q;
#else
    return (__float2int_rn(a) & 255u) | ((__float2int_rn(b) & 255u) << 8);
#endif
}
__device__ __forceinline__ unsigned encode_four(float a, float b, float c, float d, float s) {
    return encode_pair(__fdiv_rn(a,s), __fdiv_rn(b,s)) |
          (encode_pair(__fdiv_rn(c,s), __fdiv_rn(d,s)) << 16);
}
"""

_SOURCE = _READ + _ENCODE + r"""
template<int width>
__device__ __forceinline__ void pack_row(const uint2 *src, unsigned *codes, float *steps) {
    constexpr int repeats = (width + 1023) / 1024;
    constexpr float bound = FP8 ? 448.f : 127.f;
    int lane = threadIdx.x;
    int first = blockIdx.x * (width / 4) + lane;
    // Absolute FP16/BF16 bit patterns are monotonic, including Inf/NaN.
    // Reducing packed magnitudes avoids storing a row of expanded floats.
    unsigned peak = 0;
    uint2 values[repeats];
    #pragma unroll
    for (int j=0;j<repeats;++j) {
        if (lane+j*256 < width/4) {
            uint2 x = src[first+j*256];
            values[j] = x;
            peak = max(peak, max(max(x.x & 32767u,(x.x>>16)&32767u),
                                 max(x.y & 32767u,(x.y>>16)&32767u)));
        }
    }
    #pragma unroll
    for (int d=16;d;d>>=1)
        peak = max(peak,__shfl_xor_sync(0xffffffff,peak,d));
    __shared__ unsigned sh[8];
    if (!(lane & 31)) sh[lane>>5]=peak;
    __syncthreads();
    peak=sh[lane&7];
    #pragma unroll
    for (int d=4;d;d>>=1)
        peak = max(peak,__shfl_xor_sync(0xffffffff,peak,d));
    float v=to_fp32((unsigned short)peak);
    constexpr float floor_value = LP_ACTIVATION ? 1.e-30f : 1.e-12f;
    v = v < floor_value ? floor_value : v;
    // aten::div_ by a host scalar multiplies by the rounded reciprocal.
    // In contrast, the normalization below divides by a tensor element.
    float s = v * (1.f / bound);
    if (!lane) steps[blockIdx.x]=s;
    #pragma unroll
    for (int j=0;j<repeats;++j) {
        if (lane+j*256 < width/4) {
            uint2 x=values[j];
            codes[first+j*256]=encode_four(to_fp32(x.x), to_fp32(x.x>>16),
                                            to_fp32(x.y), to_fp32(x.y>>16), s);
        }
    }
}
extern "C" __global__ void pack_rows(const uint2 *src, unsigned *codes, float *steps, int width) {
""" + "".join(
    f"    if (width == {width}) pack_row<{width}>(src, codes, steps);\n" for width in ROW_WIDTHS
) + "}\n"


def source(bf16, fp8, *, activation=False):
    return (f"#define IS_BF {int(bf16)}\n#define FP8 {int(fp8)}\n"
            f"#define LP_ACTIVATION {int(activation)}\n" + _SOURCE)
