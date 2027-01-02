"""Optional GPU decode to BF16. FP32 scale multiplication before a single rounding."""
from functools import lru_cache

import torch

from ..kernels.hardware import indexed_device, native_bf16
from .nf4 import NF4Projection, decode, tables
from .nvrtc import compile_kernel

_SOURCE = r"""
__device__ __forceinline__ unsigned nf4_pair(unsigned pair, float scale, const float* levels) {
    float a = levels[(pair >> 4) & 15] * scale;
    float b = levels[pair & 15] * scale;
    unsigned result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(b), "f"(a));
    return result;
}

extern "C" __global__ void unpack_nf4(
        const unsigned* __restrict__ source, const float* __restrict__ scales,
        const float* __restrict__ levels, uint4* __restrict__ dense, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float scale = scales[i >> 3];
    const unsigned codes = source[i];
    dense[i] = make_uint4(nf4_pair(codes, scale, levels), nf4_pair(codes >> 8, scale, levels),
                          nf4_pair(codes >> 16, scale, levels), nf4_pair(codes >> 24, scale, levels));
}
"""


def run(kernel, codes, scales, dense):
    n = codes.numel() // 4
    kernel(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), args=[codes, scales, tables(codes.device)[0], dense, n])


@lru_cache(maxsize=4)
def program(device):
    with torch.cuda.device(device):
        kernel = compile_kernel(_SOURCE, "unpack_nf4")
        data = torch.arange(256, device=device, dtype=torch.uint8).repeat(8, 1)
        scales = torch.arange(64, device=device, dtype=torch.float32).reshape(8, 8).div_(79).view(torch.uint8)
        dense = torch.empty((8, 512), dtype=torch.bfloat16, device=device)
        run(kernel, data, scales, dense)
        if not torch.equal(dense, decode(data, scales, 512, dense.dtype)):
            raise RuntimeError("NF4 BF16 numerical probe failed")
        return kernel


def enable(model, device, emit, usage):
    layers = [layer for layer in model.modules() if isinstance(layer, NF4Projection)]
    if not layers or device.type != "cuda" or torch.version.hip:
        return False
    try:
        if not native_bf16(torch.cuda.get_device_capability(device)):
            return False
        kernel = program(indexed_device(device))
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, RuntimeError, OSError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"NF4 解码加速不可用（{type(exc).__name__}），使用分片解码")
        return False
    for layer in layers:
        layer.unpack, layer.usage = kernel, usage
    return True
