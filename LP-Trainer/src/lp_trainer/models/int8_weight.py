"""Vectorized, once-rounded W8A16 weights. Independent of W8A8 output rescaling."""
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import torch

from ..kernels.hardware import native_bf16
from .nvrtc import compile_kernel
from .quant import FrozenProjection

# On short projections the ordinary CUDA multiply costs less than a custom launch.
_MIN_BYTES = 5 * 2**20

_SOURCE = r"""
__device__ __forceinline__ unsigned pair(unsigned code, float scale) {
    float first = float((signed char)code) * scale;
    float second = float((signed char)(code >> 8)) * scale;
    unsigned v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(second), "f"(first));
    return v;
}
extern "C" __global__ void unpack_i8(const unsigned * __restrict__ input,
                                      const float * __restrict__ scales, uint2 * __restrict__ out,
                                      int row_words, int words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    unsigned group = input[i];
    float s = scales[row_words ? i / row_words : 0];
    out[i] = make_uint2(pair(group, s), pair(group >> 16, s));
}
"""


class Decoder(NamedTuple):
    device: torch.device
    kernel: Callable

    def unpack(self, weight, scale, result):
        count = weight.numel() // 4
        stride = weight.shape[1] // 4 if scale.numel() > 1 else 0
        self.kernel(grid=((count + 255) // 256, 1, 1), block=(256, 1, 1),
                    args=[weight, scale, result, stride, count])

    def accepts(self, weight, scale, result):
        return (weight.device == self.device == scale.device == result.device
                and weight.dtype == torch.int8 and result.dtype == torch.bfloat16
                and scale.dtype == torch.float32 and weight.ndim == 2 and weight.shape == result.shape
                and _MIN_BYTES <= weight.numel() < 2**31 and weight.shape[1] % 4 == 0
                and scale.shape in ((1, 1), (weight.shape[0], 1))
                and weight.is_contiguous() and result.is_contiguous() and scale.is_contiguous()
                and not weight.data_ptr() % 4 and not result.data_ptr() % 8)


@lru_cache(maxsize=8)
def program(device):
    with torch.cuda.device(device), torch.no_grad():
        decoder = Decoder(device, compile_kernel(_SOURCE, "unpack_i8"))
        # Include -128, ties and a partial CTA. Do not consume the user's RNG.
        codes = torch.arange(-128, 128, device=device, dtype=torch.int8).repeat(7, 1)
        scales = torch.tensor([1., 1.125, .0001271, .000977, 1.e-20, .5, .03125], device=device)[:, None]
        for scale in (scales, scales[:1]):
            target = torch.empty_like(codes, dtype=torch.bfloat16)
            decoder.unpack(codes, scale, target)
            ref = torch.mul(codes, scale, out=torch.empty_like(target))
            if not torch.equal(target.view(torch.int16), ref.view(torch.int16)):
                raise ValueError("INT8 权重转换自检失败")
        return decoder


def enable(model, device, runtime, emit, *, scope):
    mode = runtime.get("compute_mode")
    if (device.type != "cuda" or torch.version.hip or mode not in ("fast_bf16", "fast_int8")
            or (scope == "transformer" and mode != "fast_bf16")
            or runtime.get("kernel_mode") == "legacy" or runtime.get("int8_decode") == "legacy"):
        return 0
    layers = [m for m in model.modules() if type(m) is FrozenProjection and not m.embedding
              and m.relative is None and m.weight.dtype == torch.int8 and m.scale is not None
              and m.weight.numel() >= _MIN_BYTES and m.in_features % 4 == 0]
    if not layers:
        return 0
    try:
        if not native_bf16(torch.cuda.get_device_capability(device)):
            return 0
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        decode = program(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, RuntimeError, OSError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"INT8 权重解码不可用（{type(exc).__name__}），使用原生乘法")
        return 0
    for m in layers:
        m.int8_decoder = decode
    label = "文本编码器" if scope == "text_encoder" else "底模主干"
    emit("int8_weight", projections=len(layers), component=scope,
         message=f"{label} · {len(layers)} 个大投影可直接解码到 BF16")
    return len(layers)
