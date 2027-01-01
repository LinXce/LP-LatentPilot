"""Muon pointwise kernels. Keep Newton–Schulz in the installed batched BLAS."""
from ..models.cuda_sources import _CONVERT
from ..optimizer_spec import MUON_BLOCK_SIZE

# Pointers are launch arguments so the same plan also works with host paging.
GROUP = 32


def _arguments(prefix, width, dtype="float"):
    return ", ".join(f"{dtype} *{prefix}{i}" for i in range(width))


def _select(width, *names):
    return "switch (blockIdx.y) {\n" + "".join(
        f"    case {i}: " + " ".join(f"{n} = {n}{i};" for n in names) + " break;\n"
        for i in range(width)
    ) + "    default: return;\n}\n"


_DENSE = r"""
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= length) return;
    float grad = g[i];
    float value = blend(v[i], grad, (float)mix);
    v[i] = value;
"""

# A warp owns exactly one scale. In a partial warp participate with zero
# values, and only write the valid lanes. Never read past a short LoKr factor.
_INT8 = r"""
    static_assert(LP_BLOCK == 32, "Expected one scale per CUDA warp");
    int i = blockIdx.x * 256 + threadIdx.x;
    int block = i / LP_BLOCK;
    if (block * LP_BLOCK >= length) return;
    float grad = i < length ? g[i] : 0.f;
    float old = i < length ? __fmul_rn((float)v[i], s[block]) : 0.f;
    float value = blend(old, grad, (float)mix);
    float a = fabsf(value);
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, stride));
    if (i >= length) return;
    float scale = __fmul_rn(a, 1.f / 127.f);
    if (i % LP_BLOCK == 0) s[block] = scale;
    float code = scale == 0.f ? 0.f : __fdiv_rn(value, scale);
    v[i] = (signed char)__float2int_rn(fmaxf(-127.f, fminf(127.f, code)));
"""


def pack(width, *, int8=False, fp32=False):
    output = "float" if fp32 else "unsigned short"
    store = "x" if fp32 else "write_bf(x)"
    args = [_arguments("g", width)]
    if int8:
        args.extend((_arguments("v", width, "signed char"), _arguments("s", width)))
        pointers = "float *g, *s; signed char *v;"
        select = _select(width, "g", "v", "s")
    else:
        args.append(_arguments("v", width))
        pointers = "float *g, *v;"
        select = _select(width, "g", "v")
    return _CONVERT + f"""
#define LP_BLOCK {MUON_BLOCK_SIZE}
__device__ __forceinline__ float blend(float a, float b, float w) {{
    return fabsf(w) < 0.5f ? a + w * (b - a) : b - (b - a) * (1.f - w);
}}

extern "C" __global__ void lp_muon_pack({output} *out, int length,
            double momentum, double mix, int nesterov, {", ".join(args)}) {{
    {pointers}
    {select}
    {_INT8 if int8 else _DENSE}
    float x = nesterov ? blend(grad, value, (float)momentum) : value;
    out[blockIdx.y * length + i] = {store};
}}
"""


def apply(width, *, fp32=False):
    dtype = "float" if fp32 else "unsigned short"
    load = "x[idx]" if fp32 else "read_bf(x[idx])"
    return _CONVERT + f"""
extern "C" __global__ void lp_muon_apply(const {dtype} *delta, int length,
        int columns, int row_stride, int col_stride, double decay, double alpha,
        {_arguments("p", width)}) {{
    float *p;
    {_select(width, "p")}
    int i = blockIdx.x * 256 + threadIdx.x;
    const {dtype} *x = delta + blockIdx.y * length;
    if (i >= length) return;
    int idx = i;
    if (col_stride != 1)
        idx = (i / columns) * row_stride + (i % columns) * col_stride;
    float d = {load};
    // Match the separate FP32 decay before the scaled addition.
    float old = __fmul_rn(p[i], (float)decay);
    p[i] = old + d * (float)alpha;
}}
"""
