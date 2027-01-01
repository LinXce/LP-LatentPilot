"""Use a device-local conversion table to apply an FP8 scale and store BF16 once."""

from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import torch

from ..kernels.hardware import native_bf16
from .nvrtc import compile_kernel
from .quant import FrozenProjection

_DECODE = r"""
__device__ __forceinline__ unsigned decode_pair(unsigned packed, const float *table, float scale) {
    float a = table[packed & 255u] * scale;
    float b = table[(packed >> 8) & 255u] * scale;
    unsigned y;
    // PTX places the first source in the high half. Keep FP32 until the single rounding.
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(y) : "f"(b), "f"(a));
    return y;
}
extern "C" __global__ void unpack_f8(const unsigned int * __restrict__ input, const float * __restrict__ table,
                                      const float * __restrict__ scales, uint2 * __restrict__ out,
                                      int row_width, int words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    unsigned int packed = input[i];
    float s = scales[row_width ? i / row_width : 0];
    out[i] = make_uint2(decode_pair(packed, table, s), decode_pair(packed >> 16, table, s));
}
"""


class _Decoder(NamedTuple):
    """One cached kernel and table per device. Unsupported layouts use the regular fallback."""

    kernel: Callable
    table: torch.Tensor
    source_dtype: torch.dtype

    def try_decode(self, weight, scale, dtype, out=None):
        if (weight.is_cuda and dtype == torch.bfloat16
                and weight.dtype == self.source_dtype and weight.device == self.table.device
                and scale.device == self.table.device and weight.ndim == 2
                and weight.is_contiguous() and 0 < weight.numel() < 2**31 and not weight.data_ptr() % 4
                and weight.shape[1] % 4 == 0 and scale.is_contiguous()
                and scale.shape in ((1, 1), (weight.shape[0], 1)) and scale.dtype == torch.float32):
            if out is not None and (out.device != self.table.device or out.dtype != dtype
                                    or out.shape != weight.shape or not out.is_contiguous() or out.data_ptr() % 8):
                return None
            return decode(weight, scale, self, out)
        return None


@lru_cache(maxsize=4)
def _program(device):
    with torch.cuda.device(device):
        return compile_kernel(_DECODE, "unpack_f8")


@lru_cache(maxsize=8)
def _kernel(device, source_dtype=torch.float8_e4m3fn):
    with torch.cuda.device(device):
        table = torch.arange(256, device=device, dtype=torch.uint8).view(source_dtype).float()
        return _Decoder(_program(device), table, source_dtype)


def decode(weight, scale, state, result=None):
    kernel, table = state.kernel, state.table
    words = weight.numel() // 4
    row = 0 if scale.numel() == 1 else weight.shape[1] // 4
    if result is None:
        result = torch.empty_like(weight, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
    kernel(grid=((words + 255) // 256, 1, 1), block=(256, 1, 1),
           args=[weight, table, scale, result, row, words])
    return result


def enable(model, device, emit, *, usage=None, text=False):
    projections = [
        m for m in model.modules()
        if type(m) is FrozenProjection and m.weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        and m.scale is not None and not m.embedding and m.relative is None
    ]
    if not projections or device.type != "cuda":
        return 0
    try:
        if torch.version.hip or not native_bf16(torch.cuda.get_device_capability(device)):
            return 0
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        decoders = {dtype: _kernel(device, dtype) for dtype in {p.weight.dtype for p in projections}}
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"无法启用 FP8 加速解码（{type(exc).__name__}），使用分块转换")
        return 0
    for m in projections:
        m.fp8_decoder = decoders[m.weight.dtype]
        m.fp8_usage = usage
    if text:
        emit("fp8_text", projections=len(projections), message=f"文本编码器 · {len(projections)} 个投影可直接解码到 BF16")
    else:
        emit("fp8_decode", projections=len(projections))
    return len(projections)
