"""NVRTC load-time packer. High nibble first, row-major FP8 block scales."""

from .pack_source import _READ

_PACK = r"""
// Ada has E4M3 conversion, but no native E2M1 conversion. The three
// intervals give the same nearest-even code at every representable tie.
__device__ __forceinline__ unsigned nibble(float x) {
    float a=fminf(6.f,fabsf(x));
    unsigned c=a<2.f ? __float2uint_rn(a*2.f) :
               a<4.f ? __float2uint_rn(a)+2u : __float2uint_rn(a*.5f)+4u;
    return c | ((__float_as_uint(x)>>28)&8u);
}

__device__ __forceinline__ unsigned packed(const float *a) {
#if NATIVE_CODES
    unsigned y;
    asm("{.reg .b8 p<4>;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p0, %1, %2;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p1, %3, %4;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p2, %5, %6;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p3, %7, %8;\n"
        "mov.b32 %0, {p0,p1,p2,p3}; }"
        : "=r"(y) : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
                    "f"(a[4]), "f"(a[5]), "f"(a[6]), "f"(a[7]));
    return y;
#else
    unsigned y=0;
    #pragma unroll
    for(int j=0;j<8;++j) y|=nibble(a[j])<<((j^1)*4);
    return y;
#endif
}

extern "C" __global__ void lp_nv4_pack(
    const uint4 *src, unsigned *dst, unsigned char *scales, double scalar, int vectors) {
    // torch.cuda._compile_kernel binds Python floating scalars as doubles.
    const float factor=static_cast<float>(scalar);
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=vectors) return;
    if(factor==0.f) {
        dst[i]=0;
        if(!(i&1)) scales[i>>1]=0;
        return;
    }
    float a[8], peak=0.f;
#if IS_FLOAT
    uint4 v[2]={src[2*i],src[2*i+1]};
#else
    uint4 v=src[i];
#endif
    #pragma unroll
    for(int j=0;j<8;++j) {
#if IS_FLOAT
        a[j]=__uint_as_float(((unsigned*)v)[j]);
#else
        a[j]=to_fp32(((unsigned short*)&v)[j]);
#endif
        peak=fmaxf(peak,fabsf(a[j]));
    }
    peak=fmaxf(peak,__shfl_xor_sync(__activemask(),peak,1));
    // Follow the CPU file writer's two divisions and its rounded E4M3
    // step exactly. Multiplication by reciprocals changes some ties.
    float value=__fdiv_rn(__fdiv_rn(peak,6.f),factor);
    unsigned short code;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(code) : "f"(value));
    if(!(i&1)) scales[i>>1]=(unsigned char)code;
    unsigned halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(code));
    float scale;
    asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"((unsigned short)halves));
    float denom=__fmul_rn(scale,factor);
    if(denom==0.f) denom=__uint_as_float(0x7f800000u);
    #pragma unroll
    for(int j=0;j<8;++j) a[j]=__fdiv_rn(a[j],denom);
    dst[i]=packed(a);
}
"""


def source(bf16, fp32, native):
    flags = f"#define IS_BF {int(bf16)}\n#define IS_FLOAT {int(fp32)}\n#define NATIVE_CODES {int(native)}\n"
    return flags + _READ + _PACK
