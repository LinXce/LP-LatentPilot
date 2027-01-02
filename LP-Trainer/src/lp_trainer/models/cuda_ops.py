"""Opt-in GPU kernels for frozen INT8 projections, rotary positions and MOSS gates."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from ..files import UserError
from ..kernels.hardware import native_bf16
from . import cuda_sources, int8_ops, int8_sources
from .nvrtc import compile_kernel

_ROW_WIDTHS = cuda_sources.ROW_WIDTHS
_MAX_ELEMENTS = 2**31 - 1


@lru_cache(maxsize=4)
def _compile(device, int8):
    names = ["rotate", "gate", "gate_grad"]
    if int8:
        names.extend(("quantize", "dequantize", "transpose"))
    with torch.cuda.device(device):
        return {name: compile_kernel(getattr(cuda_sources, name.upper()), name)
                for name in names}


def build_kernels(device, int8, emit):
    """Compile once in the training worker. Never download a compiler or a package."""
    if int8 and not callable(getattr(torch, "_int_mm", None)):
        raise UserError("当前 PyTorch 缺少 INT8 矩阵乘法，请选 BF16 加速或确定性模式")
    try:
        if torch.version.hip or not native_bf16(torch.cuda.get_device_capability(device)):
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
    return (_bf16_cuda(x) and x.ndim == 4 and x.size(3) == 128
            and cos.shape == sin.shape and cos.ndim == 4 and cos.size(0) in (1, x.size(0))
            and cos.shape[1:] == (x.size(1), 1, 64)
            and cos.device == sin.device == x.device and cos.dtype == sin.dtype == x.dtype
            and not cos.requires_grad and not sin.requires_grad)


def _rotate(x, cos, sin, reverse, kernel):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    kernel(grid=((x.numel() // 2 + 255) // 256, 1, 1), block=(256, 1, 1),
           args=[x.contiguous(), cos.contiguous(), sin.contiguous(), out, x.numel() // 2, reverse,
                 x.size(2), x.size(1) if cos.size(0) == 1 and x.size(0) > 1 else 0])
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


def gate_gradient(x, grad, kernel, encoding=None):
    if encoding:
        plan, base = encoding
        value = plan.gradient(base, True, x, grad)
        if value is not None:
            return value
    result = torch.empty_like(x)
    _launch(kernel, grad.numel(), x, grad.contiguous(), result)
    return result


class PackedGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kernels, encoding=None):
        ctx.encoding = encoding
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
        return (gate_gradient(x, grad, ctx.kernel, ctx.encoding), None, None)[:len(ctx.needs_input_grad)]


def _encode_rows(rows, scale, backward, kernels, codes, steps):
    """Write to caller-owned contiguous buffers on the current stream."""
    n, width = rows.shape
    if (backward and "gradient4" in kernels and width in int8_sources.GRAD_WIDTHS
            and scale.device == rows.device and scale.dtype == torch.float32
            and scale.numel() == width and scale.is_contiguous()
            and not rows.data_ptr() % 8 and not scale.data_ptr() % 16):
        kernels["gradient4"](grid=(n, 1, 1), block=(256, 1, 1), args=[rows, scale, codes, steps, width])
    else:
        kernels["quantize"](grid=(n, 1, 1), block=(256, 1, 1),
                           args=[rows, scale, scale.numel() if backward else 0, codes, steps, width])


def _encode(x, scale, backward, kernels, rotation=0, report=None):
    if rotation:
        if rotation == 256:
            pair = int8_ops.encode(x, kernels)
            if pair is not None:
                if report:
                    report.used += 1
                return pair
        if report:
            report.miss(rotation, x.size(-1))
        x = int8_ops.rotate_groups(x, rotation)
    rows = x.reshape(-1, x.size(-1)).contiguous()
    n, width = rows.shape
    if kernels and _bf16_cuda(rows) and width in _ROW_WIDTHS:
        codes = torch.empty_like(rows, dtype=torch.int8)
        steps = torch.empty((n, 1), dtype=torch.float32, device=x.device)
        _encode_rows(rows, scale, backward, kernels, codes, steps)
        return codes, steps
    values = rows.float()
    if backward:
        values = values * scale.T
    steps = values.abs().amax(dim=1, keepdim=True).clamp_min_(1e-30) / 127
    return (values / steps).round_().clamp_(-127, 127).to(torch.int8), steps


def _decode(accum, steps, scale, backward, kernels):
    result = int8_ops.decode(accum, steps, scale, backward, kernels, 0)
    if result is not None:
        return result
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


class _EncodedInput:
    """Only the current projection group owns these two scratch tensors."""

    def __init__(self, tensor, seed, grouped):
        self.input = tensor
        self.grouped = grouped
        self.key = self.pair = None
        if seed is not None:
            rotation, table, self.pair = seed
            self.key = (tensor._version, rotation, table)


_active = ContextVar("lp_projection_input", default=None)


@contextmanager
def share_input(x, seed=None, *, grouped=True):
    """One activation per input and basis. Only opt-in LoRA reductions read its codes."""
    if not torch.is_grad_enabled() or x.is_inference():
        yield
        return
    token = _active.set(_EncodedInput(x, seed, grouped))
    try:
        yield
    finally:
        _active.reset(token)


def shared(x):
    current = _active.get()
    return current is not None and current.input is x and current.grouped


def input_group(x):
    """A scratch entry scoped to the exact source tensor, never to a storage pointer."""
    current = _active.get()
    return current if current is not None and current.input is x else None


class _RotatedInput(torch.autograd.Function):
    """Share the forward value but round each projection's input gradient separately."""

    @staticmethod
    def forward(ctx, x, size, group):
        ctx.save_for_backward(int8_ops.rotation_matrix(size, x.device, x.dtype))
        key = (x._version, size)
        if getattr(group, "rotation_key", None) != key:
            group.rotated = int8_ops.rotate_groups(x, size)
            group.rotation_key = key
        # A distinct view per edge keeps the scratch value free of grad_fn.
        return group.rotated.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        table, = ctx.saved_tensors
        return (grad.reshape(-1, table.size(0)) @ table.t()).reshape_as(grad), None, None


def rotated_input(x, size):
    group = input_group(x)
    if (size != 256 or group is None or not group.grouped or x.dtype != torch.bfloat16 or not x.is_cuda
            or torch.is_autocast_enabled("cuda")):
        return int8_ops.rotate_groups(x, size)
    return _RotatedInput.apply(x, size, group)


def _encode_input(x, module, scale):
    report = getattr(module, "rotation_plan", None) if module.rotation else None
    return _encode(x, scale, False, module.kernels, module.rotation, report)


def _activation(x, module, scale):
    # Forward quantization is per input row and does not depend on output
    # width or weight scales. Never share dY, which depends on both.
    current = input_group(x)
    if current is None:
        return _encode_input(x, module, scale)
    key = (x._version, module.rotation, id(module.kernels))
    if current.key != key:
        current.pair = _encode_input(x, module, scale)
        current.key = key
    return current.pair


def int8_operands(x, module, backward, *, activation=None, native_rhs=False):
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
    codes, steps = (_encode(x, scale, True, module.kernels) if backward else
                    activation if activation is not None else _activation(x, module, scale))
    # Only the direct dX tile reads W as-is. Other GEMMs expect a column-major RHS.
    if backward:
        rhs = weight if native_rhs else _backward_weight(weight, module.kernels)
    else:
        rhs = weight.contiguous().T
    return codes, rhs, steps, scale


def int8_mm(codes, rhs):
    try:
        # Some CUDA builds require M > 16. Extra rows never affect the real tokens.
        rows = codes.size(0)
        if rows <= 16:
            padded = torch.nn.functional.pad(codes, (0, 0, 0, 32 - rows))
            return torch._int_mm(padded, rhs)[:rows]
        return torch._int_mm(codes, rhs)
    except torch.cuda.OutOfMemoryError:
        raise
    except (NotImplementedError, RuntimeError) as exc:
        raise UserError("当前设备或 PyTorch 无法执行 INT8 矩阵乘法，请改用 BF16 加速") from exc


def int8_tile_rows(width):
    """At most 16 MiB of INT32, aligned to complete 64-row output tiles."""
    return max(64, (2**22 // width) // 64 * 64)


def _tiled_result(codes, rhs, steps, scale, backward, kernels, rotation, report=None):
    """Limit INT32 storage to 16 MiB. Always reduce over the full input width.

    Decode directly to disjoint views of a single output, including inverse
    ConvRot for dX. Unsupported inverse transforms use one full-shape GEMM
    after decoding to preserve the installed BLAS reduction order.
    """
    rows, width = codes.size(0), rhs.size(1)
    tile = int8_tile_rows(width)
    out = torch.empty((rows, width), device=codes.device, dtype=torch.bfloat16)
    inverse = int8_ops.has_inverse(kernels, width, rotation)
    fused = inverse
    for start in range(0, rows, tile):
        r = slice(start, start + tile)
        accum = int8_mm(codes[r], rhs)
        target = out[r]
        if int8_ops.decode(accum, steps[r], scale, backward, kernels,
                           rotation if inverse else 0, out=target) is None:
            decoded = _decode(accum, steps[r], scale, backward, kernels)
            if inverse:
                fused = False
                decoded = int8_ops.rotate_groups(decoded, rotation)
            target.copy_(decoded)
            del decoded
        del accum
    if report:
        report.inverse["decode" if fused else "native"] += 1
    if rotation and not inverse:
        matrix = int8_ops.rotation_matrix(rotation, out.device, out.dtype)
        return (out.reshape(-1, rotation) @ matrix.T).reshape_as(out)
    return out


def int8_product(x, module, backward, *, parts=None, lora=None):
    rotation = module.rotation if backward else 0
    report = getattr(module, "rotation_plan", None) if rotation else None
    if backward and parts is None and (fp4 := getattr(module, "nvfp4_plan", None)) is not None:
        out = fp4.input_gradient(x, module, lora=lora)
        if out is not None:
            if report:
                report.inverse["nvfp4"] += 1
            return out
    plan = getattr(module, "gemm_plan", None) if module.training else None
    direct = getattr(plan, "input_gradient", None) if backward and parts is None else None
    if direct is not None:
        encoded = None
        if hasattr(x, "_lp_row_codes"):
            from ..kernels.moss_boundary import take_gradient
            encoded = take_gradient(x, module)
        if encoded is None and getattr(plan, "gradient_rows", 0):
            out = plan.stream_native(x, module, lora)
            if out is not None:
                if report:
                    report.inverse["int8_gemm"] += 1
                return out.view(*x.shape[:-1], -1)
        if encoded is not None:
            codes, steps = encoded
            rhs = module.stored_weight(x.device)
            scale = module.scale
        else:
            codes, rhs, steps, scale = int8_operands(x, module, True, native_rhs=True)
        out = direct((codes, rhs, steps, scale), module, lora=lora)
        if out is not None:
            if report:
                report.inverse["int8_gemm"] += 1
            return out.view(*x.shape[:-1], -1)
        # Reuse the transferred weight and dY codes. A rejected direct call
        # leaves the complete adapter gradient with the conventional path.
        parts = codes, _backward_weight(rhs, module.kernels), steps, scale
        del codes, rhs, steps, scale
    out = _int8_result(x, module, backward, parts, rotation, report, plan)
    if lora is not None:
        # A short sequence or rejected FP4 layout still owns this gradient edge.
        module.lora_grad.add_input(out, lora)
    return out


def _int8_result(x, module, backward, parts, rotation, report, plan):
    codes, rhs, steps, scale = parts if parts is not None else int8_operands(x, module, backward)
    if plan is not None:
        out = plan.project((codes, rhs, steps, scale), module, backward)
        if out is not None:
            if report:
                report.inverse["int8_gemm"] += 1
            return out.view(*x.shape[:-1], -1)
    if (getattr(module, "low_vram", False) and codes.is_cuda
            and codes.size(0) * rhs.size(1) > 2**22):
        result = _tiled_result(codes, rhs, steps, scale, backward, module.kernels, rotation, report)
        return result.view(*x.shape[:-1], -1)
    accum = int8_mm(codes, rhs)
    del codes, rhs
    result = (int8_ops.decode(accum, steps, scale, True, module.kernels, rotation)
              if rotation else None)
    if report:
        report.inverse["decode" if result is not None else "native"] += 1
    if result is None:
        result = _decode(accum, steps, scale, backward, module.kernels)
        if rotation:
            matrix = int8_ops.rotation_matrix(rotation, x.device, x.dtype)
            result = (result.reshape(-1, rotation) @ matrix.T).reshape_as(result)
    return result.view(*x.shape[:-1], -1)


class Int8Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        if (split := getattr(module, "channel_split", None)) is not None:
            return split.project(x, module)
        return int8_product(x, module, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        # Each projection applies its own inverse before dX is accumulated.
        return int8_product(grad, ctx.module, True), None
