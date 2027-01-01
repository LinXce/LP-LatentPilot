"""CUDA-only E4M3 activations. Weight conversion has a separate floor and never uses dY."""
from functools import lru_cache

import torch

from . import int8_sources, pack_source
from .nvrtc import compile_kernel

WIDTHS = pack_source.ROW_WIDTHS


def encode(kernel, x, scale=None):
    """Aligned contiguous BF16 [tokens, width], optional contiguous FP32 [width, 1]."""
    rows, width = x.shape
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    steps = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    inputs = [x] if scale is None else [x, scale]
    kernel(grid=(rows, 1, 1), block=(256, 1, 1), args=[*inputs, codes, steps, width])
    return codes, steps


@lru_cache(maxsize=8)
def encoder(device, scaled=False):
    """Compile and check both signed E4M3 bits and steps without consuming the training RNG."""
    with torch.cuda.device(device), torch.no_grad():
        if scaled:
            kernel = compile_kernel(int8_sources.fp8_gradient(), "lp_int8_grad")
        else:
            kernel = compile_kernel(pack_source.source(True, True, activation=True), "pack_rows")
        # Half-full final warp group, tiny values and the largest FFN width.
        for width in (1536, 16384):
            t = torch.arange(width, device=device)
            row = (t.remainder(127) - 63).bfloat16()
            x = torch.stack((row, row * 1.e-18, row * 0))
            scale = (t.remainder(31) + 1).float().view(-1, 1) / 512 if scaled else None
            codes, steps = encode(kernel, x, scale)
            values = x.float() * scale.T if scaled else x.float()
            expected = values.abs().amax(1, keepdim=True).clamp_min_(1.e-30).div_(448)
            ref = (values / expected).to(torch.float8_e4m3fn)
            if not torch.equal(steps, expected) or not torch.equal(codes.view(torch.uint8), ref.view(torch.uint8)):
                raise ValueError("FP8 行量化校验失败")
        return kernel
