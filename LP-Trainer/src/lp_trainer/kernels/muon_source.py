"""Muon pointwise kernels. Keep Newton–Schulz in the installed batched BLAS."""
from ..models.cuda_sources import _CONVERT

# Use launch arguments for the small tensor list. This also works with
# optimizer paging, where the gradient and state pointers change on each step.
GROUP = 32


def _arguments(prefix, width):
    return ", ".join(f"float *{prefix}{i}" for i in range(width))


def _select(width, *names):
    return "switch (blockIdx.y) {\n" + "".join(
        f"    case {i}: " + " ".join(f"{n} = {n}{i};" for n in names) + " break;\n"
        for i in range(width)
    ) + "    default: return;\n}\n"


def pack(width):
    return _CONVERT + r"""
__device__ __forceinline__ float blend(float a, float b, float w) {
    return fabsf(w) < 0.5f ? a + w * (b - a) : b - (b - a) * (1.f - w);
}

extern "C" __global__ void lp_muon_pack(unsigned short *out, int length,
            double momentum, double mix, int nesterov,
""" + _arguments("g", width) + ", " + _arguments("v", width) + r""") {
    float *g, *v;
""" + _select(width, "g", "v") + r"""
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= length) return;
    float grad = g[i];
    float value = blend(v[i], grad, (float)mix);
    v[i] = value;
    float x = nesterov ? blend(grad, value, (float)momentum) : value;
    out[blockIdx.y * length + i] = write_bf(x);
}
"""



def apply(width):
    return _CONVERT + r"""
extern "C" __global__ void lp_muon_apply(const unsigned short *delta, int length,
        int columns, int row_stride, int col_stride, double decay, double alpha,
""" + _arguments("p", width) + r""") {
    float *p;
""" + _select(width, "p") + r"""
    int i = blockIdx.x * 256 + threadIdx.x;
    const unsigned short *x = delta + blockIdx.y * length;
    if (i >= length) return;
    int idx = i;
    if (col_stride != 1)
        idx = (i / columns) * row_stride + (i % columns) * col_stride;
    float d = read_bf(x[idx]);
    // Match the separate FP32 decay before the scaled addition.
    float old = __fmul_rn(p[i], (float)decay);
    p[i] = old + d * (float)alpha;
}
"""
