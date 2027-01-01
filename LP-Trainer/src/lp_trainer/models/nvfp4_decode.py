"""Vectorized CUDA decoding of aligned, high-nibble-first NVFP4 weights."""
from functools import lru_cache

import torch

from .nvrtc import compile_kernel

_UNPACK = r"""
__device__ __forceinline__ unsigned scale_pair(unsigned values, unsigned scale) {
    // BF16 pair multiplication on SM80+. An addend of -0 keeps signed zero.
    unsigned result;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;"
        : "=r"(result) : "r"(values), "r"(scale), "r"(0x80008000u));
    return result;
}

__device__ __forceinline__ uint2 decode_four(unsigned bytes, unsigned scale) {
    // Each 3-bit magnitude selects one byte of each BF16 word in registers.
    // Magnitude indices 0..7 map to 0, 1/2, 1, 3/2, 2, 3, 4, 6.
    unsigned index = bytes & 0x7777u;
    unsigned low = __byte_perm(0xc0800000u, 0xc0804000u, index);
    unsigned high = __byte_perm(0x3f3f3f00u, 0x40404040u, index);
    unsigned signs = __byte_perm(bytes, bytes >> 4, 0x5140u);
    high |= (signs << 4) & 0x80808080u;
    // The first column is the HIGH nibble, unlike native packed FP4x2.
    unsigned first = __byte_perm(low, high, 0x4051u);
    unsigned last = __byte_perm(low, high, 0x6273u);
    return make_uint2(scale_pair(first, scale), scale_pair(last, scale));
}

extern "C" __global__ void unpack_nvfp4(
        const unsigned* __restrict__ data, const unsigned char* __restrict__ scales,
        const unsigned short* __restrict__ levels, uint4* __restrict__ output, int words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    unsigned value = data[i];
    unsigned scale = levels[scales[i / 2] & 127u] * 65537u;
    uint2 first = decode_four(value, scale);
    uint2 last = decode_four(value >> 16, scale);
    output[i] = make_uint4(first.x, first.y, last.x, last.y);
}
"""


def unpack(kernel, data, block, levels, dense):
    words = data.numel() // 4
    kernel(grid=((words + 255) // 256, 1, 1), block=(256, 1, 1),
           args=[data, block, levels, dense, words])


def _levels(device):
    return torch.arange(128, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).bfloat16()


@lru_cache(maxsize=4)
def program(device):
    """Once per device, compare all 256 byte pairs at every valid group scale."""
    with torch.cuda.device(device):
        kernel = compile_kernel(_UNPACK, "unpack_nvfp4")
        data = torch.arange(256, device=device, dtype=torch.uint8).repeat(127, 1)
        block = torch.arange(127, device=device, dtype=torch.uint8)[:, None].repeat(1, 32)
        levels = _levels(device) * .00126
        actual = torch.empty((127, 512), device=device, dtype=torch.bfloat16)
        unpack(kernel, data, block, levels, actual)
        grid = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=device, dtype=torch.bfloat16)
        signed = torch.cat([grid, -grid])
        expected = torch.cartesian_prod(signed, signed).flatten() * levels[:127, None]
        if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
            raise RuntimeError("NVFP4 BF16 byte/scale validation failed")
        return kernel


def tables(layers, device):
    """Batch scalar transfers and multiply once per scale code, outside the hot path."""
    from collections import defaultdict

    groups = defaultdict(list)
    for layer in layers:
        groups[layer.factor.device].append(layer)
    levels = _levels(device)
    for group in groups.values():
        factors = torch.stack([layer.factor for layer in group]).to(device=device, dtype=torch.bfloat16)
        rows = factors[:, None] * levels
        yield from zip(group, rows.unbind(), strict=True)
