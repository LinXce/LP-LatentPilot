"""Use a device-local conversion table to apply an FP8 scale and store BF16 once."""

from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import torch

from ..kernels.hardware import native_bf16
from .cuda_sources import _CONVERT
from .nvrtc import compile_kernel
from .quant import FrozenProjection

_DECODE = _CONVERT + r"""
extern "C" __global__ void unpack_f8(const unsigned int *input, const float *table,
                                      const float *scales, unsigned int *out,
                                      int row_width, int words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    unsigned int packed = input[i];
    float s = scales[row_width ? i / row_width : 0];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned int a = write_bf(table[packed & 255u] * s);
        unsigned int b = write_bf(table[(packed >> 8) & 255u] * s);
        out[2 * i + j] = a | (b << 16);
        packed >>= 16;
    }
}
"""


class _Decoder(NamedTuple):
    """One cached kernel and table per device. Unsupported layouts use the regular fallback."""

    kernel: Callable
    table: torch.Tensor

    def try_decode(self, weight, scale, dtype):
        if (weight.is_cuda and dtype == torch.bfloat16
                and weight.dtype == torch.float8_e4m3fn and weight.device == self.table.device
                and weight.is_contiguous() and 0 < weight.numel() < 2**31 and not weight.data_ptr() % 4
                and weight.shape[1] % 4 == 0 and scale.is_contiguous()
                and scale.shape in ((1, 1), (weight.shape[0], 1)) and scale.dtype == torch.float32):
            return decode(weight, scale, self)
        return None


@lru_cache(maxsize=4)
def _kernel(device):
    with torch.cuda.device(device):
        kernel = compile_kernel(_DECODE, "unpack_f8")
        table = torch.arange(256, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        return _Decoder(kernel, table)


def decode(weight, scale, state):
    kernel, table = state
    words = weight.numel() // 4
    row = 0 if scale.numel() == 1 else weight.shape[1] // 4
    result = torch.empty_like(weight, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
    kernel(grid=((words + 255) // 256, 1, 1), block=(256, 1, 1),
           args=[weight, table, scale, result, row, words])
    return result


def enable(model, device, emit, *, usage=None):
    projections = [
        m for m in model.modules()
        if type(m) is FrozenProjection and m.weight.dtype == torch.float8_e4m3fn
        and m.scale is not None and not m.embedding and m.relative is None
    ]
    if not projections or device.type != "cuda":
        return 0
    try:
        if torch.version.hip or not native_bf16(torch.cuda.get_device_capability(device)):
            return 0
        decoder = _kernel(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"无法启用 FP8 加速解码（{type(exc).__name__}），使用分块转换")
        return 0
    for m in projections:
        m.fp8_decoder = decoder
        m.fp8_usage = usage
    emit("fp8_decode", projections=len(projections))
    return len(projections)
