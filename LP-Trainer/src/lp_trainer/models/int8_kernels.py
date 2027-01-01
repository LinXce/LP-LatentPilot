"""Optional vector epilogues and 256-channel ConvRot for fast INT8 training."""

from functools import lru_cache

import torch

from . import convrot_mma, int8_sources
from .int8_ops import CONVROT_WIDTHS as _WIDTHS
from .int8_ops import decode as decode
from .int8_ops import encode as encode
from .int8_ops import has_inverse as has_inverse
from .nvrtc import compile_kernel
from .quant import FrozenProjection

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
