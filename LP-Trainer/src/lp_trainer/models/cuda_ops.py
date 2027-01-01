"""Opt-in GPU kernels for frozen INT8 projections, rotary positions and MOSS gates."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from ..files import UserError
from . import cuda_sources

_ROW_WIDTHS = (3072, 8192, 16384)
_MAX_ELEMENTS = 2**31 - 1


@lru_cache(maxsize=4)
def _compile(device, int8):
    names = ["rotate", "gate", "gate_grad"]
    if int8:
        names.extend(("quantize", "dequantize", "transpose"))
    with torch.cuda.device(device):
        return {name: torch.cuda._compile_kernel(getattr(cuda_sources, name.upper()), name)
                for name in names}


def build_kernels(device, int8, emit):
    """Compile once in the training worker. Never download a compiler or a package."""
    if int8 and not callable(getattr(torch, "_int_mm", None)):
        raise UserError("当前 PyTorch 缺少 INT8 矩阵乘法，请选 BF16 加速或确定性模式")
    try:
        if torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("unsupported CUDA capability")
        return _compile(device, int8)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"无法启用 NVRTC 融合算子（{type(exc).__name__}），改用 PyTorch 运算")
        return {}


def _launch(kernel, elements, *args):
    kernel(grid=((elements + 255) // 256, 1, 1), block=(256, 1, 1), args=[*args, elements])


def _bf16_cuda(x):
    return x.is_cuda and x.dtype == torch.bfloat16 and 0 < x.numel() <= _MAX_ELEMENTS


def can_rotate(x, angles):
    cos, sin = angles
    return (_bf16_cuda(x) and x.ndim == 4 and x.shape[0] == 1 and x.shape[2:] == (24, 128)
            and cos.shape == sin.shape == (1, x.size(1), 1, 64)
            and cos.device == sin.device == x.device and cos.dtype == sin.dtype == x.dtype
            and not cos.requires_grad and not sin.requires_grad)


def _rotate(x, cos, sin, reverse, kernel):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    kernel(grid=((x.numel() // 2 + 255) // 256, 1, 1), block=(256, 1, 1),
           args=[x.contiguous(), cos.contiguous(), sin.contiguous(), out, x.numel() // 2, reverse])
    return out


class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, kernel):
        if not can_rotate(x, (cos, sin)):
            raise UserError("融合旋转的位置编码形状或类型不匹配")
        ctx.save_for_backward(cos, sin)
        ctx.kernel = kernel
        return _rotate(x, cos, sin, 0, kernel)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _rotate(grad, *ctx.saved_tensors, 1, ctx.kernel), None, None, None


def can_gate(x):
    return _bf16_cuda(x) and x.ndim > 0 and x.is_contiguous() and x.size(-1) == 16384


class PackedGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kernels):
        if not can_gate(x):
            raise UserError("融合门控要求连续的 CUDA BF16 双通道输入")
        ctx.save_for_backward(x)
        ctx.kernel = kernels["gate_grad"]
        out = x.new_empty((*x.shape[:-1], 8192))
        _launch(kernels["gate"], out.numel(), x, out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        result = torch.empty_like(x)
        _launch(ctx.kernel, grad.numel(), x, grad.contiguous(), result)
        return result, None


def _encode(x, scale, backward, kernels):
    rows = x.reshape(-1, x.size(-1)).contiguous()
    n, width = rows.shape
    if kernels and _bf16_cuda(rows) and width in _ROW_WIDTHS:
        codes = torch.empty_like(rows, dtype=torch.int8)
        steps = torch.empty((n, 1), dtype=torch.float32, device=x.device)
        kernels["quantize"](grid=(n, 1, 1), block=(256, 1, 1),
                           args=[rows, scale, scale.numel() if backward else 0, codes, steps, width])
        return codes, steps
    values = rows.float()
    if backward:
        values = values * scale.T
    steps = values.abs().amax(dim=1, keepdim=True).clamp_min_(1e-30) / 127
    return (values / steps).round_().clamp_(-127, 127).to(torch.int8), steps


def _decode(accum, steps, scale, backward, kernels):
    rows, width = accum.shape
    if kernels and accum.is_cuda and rows <= 65535 and accum.numel() <= _MAX_ELEMENTS:
        out = torch.empty_like(accum, dtype=torch.bfloat16)
        kernels["dequantize"](grid=((width + 255) // 256, rows, 1), block=(256, 1, 1),
                              args=[accum, steps, scale, 0 if backward else scale.numel(), out, width])
        return out
    values = accum * steps
    if not backward:
        values.mul_(scale.T)
    return values.bfloat16()


def _backward_weight(weight, kernels):
    rows, cols = weight.shape
    if (kernels and weight.is_cuda and weight.dtype == torch.int8 and weight.is_contiguous()
            and 0 < weight.numel() <= _MAX_ELEMENTS and not (rows % 128 or cols % 128)
            and weight.data_ptr() % 4 == 0):
        out = weight.new_empty((cols, rows))
        kernels["transpose"](grid=(cols // 128, rows // 128, 1), block=(32, 8, 1),
                             args=[weight, out, rows, cols])
        return out.T
    return weight.T.contiguous().T


def int8_product(x, module, backward):
    """Forward uses X @ W.T. Backward uses (dY * weight_scale) @ W_codes."""
    if (module.scale is None or module.weight.ndim != 2 or not x.ndim or not x.numel()
            or any(n % 8 or not 0 < n <= 65536 for n in module.weight.shape)):
        raise UserError("INT8 加速的输入或权重尺寸不受支持")
    weight = module.stored_weight(x.device)
    scale = module.scale.to(x.device).contiguous()
    expected = weight.shape[0 if backward else 1]
    if (x.dtype != torch.bfloat16 or x.size(-1) != expected or weight.dtype != torch.int8
            or scale.dtype != torch.float32 or scale.shape not in ((1, 1), (weight.size(0), 1))):
        raise UserError("INT8 加速的输入、权重或缩放形状不匹配")
    codes, steps = _encode(x, scale, backward, module.kernels)
    # Column-major RHS is much faster on CUDA. Transpose just this projection,
    # never retain a full second copy of the backbone, including when offloaded.
    rhs = _backward_weight(weight, module.kernels) if backward else weight.contiguous().T
    try:
        accum = torch._int_mm(codes, rhs)
    except torch.cuda.OutOfMemoryError:
        raise
    except (NotImplementedError, RuntimeError) as exc:
        raise UserError("当前设备或 PyTorch 无法执行 INT8 矩阵乘法，请改用 BF16 加速") from exc
    result = _decode(accum, steps, scale, backward, module.kernels)
    return result.view(*x.shape[:-1], -1)


class Int8Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        return int8_product(x, module, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return int8_product(grad, ctx.module, True), None
