"""Optional vector epilogues and 256-channel ConvRot for fast INT8 training."""

from functools import lru_cache

import torch

from . import convrot_mma, int8_sources
from .nvrtc import compile_kernel
from .quant import FrozenProjection

# Whole half-warps (butterfly) and at least eight groups per final MMA tile.
_WIDTHS = (3072, 6144, 8192, 16384)
_MAX_ELEMENTS = 2**31 - 1
_ERRORS = (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError)


@lru_cache(maxsize=12)
def _compile(device, kind):
    with torch.cuda.device(device):
        if kind == "gradient":
            return {"gradient4": compile_kernel(int8_sources.GRADIENT, "lp_int8_grad")}
        if kind == "mma":
            return {
                "convrot_impl": "mma",
                "convrot_encode": convrot_mma.build(False),
                "convrot_backward": convrot_mma.build(True),
            }
        if kind == "butterfly":
            return {
                "convrot_impl": "butterfly",
                "convrot_encode": compile_kernel(int8_sources.ENCODE, "lp_convrot_encode"),
                "convrot_backward": compile_kernel(int8_sources.BACKWARD, "lp_convrot_backward"),
            }
        return {"decode4": compile_kernel(int8_sources.DECODE, "lp_int8_decode")}


def enable(model, device, emit, *, experimental=False):
    """Extend this session's dispatch tables only. Preserve sharing across Q/K/V."""
    if device.type != "cuda":
        return
    layers = [m for m in model.modules() if type(m) is FrozenProjection and m.kernels
              and m.weight.dtype == torch.int8 and not m.embedding and m.relative is None]
    if not layers:
        return
    widths = [m.in_features for m in layers if m.rotation == 256 and m.in_features in _WIDTHS]
    extra = {}
    variant = "butterfly" if experimental else "mma"
    candidates = {"vector": "INT8 向量反量化"}
    if widths:
        candidates[variant] = "ConvRot"
    if any(m.out_features in int8_sources.GRAD_WIDTHS and m.scale is not None
           and m.scale.numel() == m.out_features for m in layers):
        candidates["gradient"] = "INT8 梯度量化"
    for kind, name in candidates.items():
        try:
            compiled = _compile(device, kind)
        except torch.cuda.OutOfMemoryError:
            raise
        except _ERRORS as exc:
            emit("warning", message=f"{name} 算子编译失败（{type(exc).__name__}），此项沿用原运算")
            continue
        if kind == "mma":
            original = layers[0].kernels
            if not convrot_mma.matches_native(
                device, tuple(sorted(set(widths))), compiled["convrot_encode"], compiled["convrot_backward"],
                original["quantize"], original["dequantize"],
            ):
                emit("warning", message="ConvRot 融合与本机原算子对照不一致，沿用原旋转和量化路径")
                continue
        extra.update(compiled)
    if not extra:
        return
    tables = {}
    for layer in layers:
        key = id(layer.kernels)
        if key not in tables:
            tables[key] = {**layer.kernels, **extra}
        layer.kernels = tables[key]
    emit("int8_kernels", vector_decode="decode4" in extra, vector_gradient="gradient4" in extra,
         convrot_projections=len(widths) if "convrot_encode" in extra else 0,
         convrot_impl=extra.get("convrot_impl"))


def encode(x, kernels):
    """Return None when alignment or layout requires the regular rotation."""
    if (not kernels or "convrot_encode" not in kernels or not x.is_cuda or x.dtype != torch.bfloat16
            or not x.ndim or x.shape[-1] not in _WIDTHS or not 0 < x.numel() <= _MAX_ELEMENTS
            or not x.is_contiguous() or x.data_ptr() % 16):
        return None
    width = x.shape[-1]
    rows = x.numel() // width
    codes = x.new_empty((rows, width), dtype=torch.int8)
    steps = x.new_empty((rows, 1), dtype=torch.float32)
    if kernels.get("convrot_impl") == "mma":
        kernels["convrot_encode"](x, steps, codes)
    else:
        kernels["convrot_encode"](grid=(rows, 1, 1), block=(width // 16, 1, 1), args=[x, codes, steps])
    return codes, steps


def has_inverse(kernels, width, rotation):
    return rotation == 256 and width in _WIDTHS and bool(kernels) and "convrot_backward" in kernels


def decode(accum, steps, scale, backward, kernels, rotation, *, out=None):
    """Try to fuse inverse rotation for dX or use vector loads for plain outputs."""
    if (not kernels or not accum.is_cuda or accum.dtype != torch.int32 or accum.ndim != 2
            or not 0 < accum.numel() <= _MAX_ELEMENTS or not accum.is_contiguous()
            or accum.data_ptr() % 16 or accum.shape[0] > 65535):
        return None
    rows, width = accum.shape
    if (steps.dtype != torch.float32 or steps.device != accum.device
            or steps.numel() != rows or not steps.is_contiguous()):
        return None
    if out is not None and (out.device != accum.device or out.dtype != torch.bfloat16 or out.shape != accum.shape
                            or not out.is_contiguous() or out.data_ptr() % (16 if rotation else 8)):
        return None
    if rotation:
        if not backward or not has_inverse(kernels, width, rotation):
            return None
        if out is None:
            out = torch.empty_like(accum, dtype=torch.bfloat16)
        if kernels.get("convrot_impl") == "mma":
            kernels["convrot_backward"](accum, steps, out)
        else:
            kernels["convrot_backward"](grid=((width + 4095) // 4096, rows, 1), block=(256, 1, 1),
                                        args=[accum, steps, out, width])
        return out
    if ("decode4" not in kernels or width < 2048 or width % 4 or scale.device != accum.device
            or scale.dtype != torch.float32 or not scale.is_contiguous()
            or (not backward and (scale.numel() not in (1, width) or scale.data_ptr() % 16))):
        return None
    if out is None:
        out = torch.empty_like(accum, dtype=torch.bfloat16)
    columns = width // 4
    kernels["decode4"](grid=((columns + 127) // 128, rows, 1), block=(128, 1, 1),
                       args=[accum, steps, scale, 0 if backward else scale.numel(), out, columns])
    return out
