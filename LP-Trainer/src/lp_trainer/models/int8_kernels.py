"""Optional vector epilogues and 256-channel ConvRot for fast INT8 training."""

from collections import Counter
from functools import lru_cache

import torch

from ..kernels.stats import Usage
from . import convrot_mma, int8_sources
from .formats import CONVROT_WIDTHS as _WIDTHS
from .int8_ops import decode as decode
from .int8_ops import encode as encode
from .int8_ops import has_inverse as has_inverse
from .nvrtc import compile_kernel
from .quant import FrozenProjection

_ERRORS = (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError)


class RotationPlan:
    """Count real activation encodes, excluding probes, weight packing and QKV cache hits."""

    def __init__(self, layers, eligible):
        self.rotated = sum(bool(m.rotation) for m in layers)
        self.eligible = eligible
        self.status = "ready" if eligible else ("unsupported" if self.rotated else "unrotated")
        self.impl = None
        self.used = 0
        self.fallbacks = Counter()
        self.inverse = Counter()

    def miss(self, rotation, width):
        if rotation != 256:
            reason = "group"
        elif width not in _WIDTHS:
            reason = "width"
        else:
            reason = "layout" if self.impl else self.status
        self.fallbacks[reason] += 1

    def summary(self):
        return dict(status=self.status, implementation=self.impl, rotated=self.rotated, eligible=self.eligible,
                    used=self.used, calls=self.used + sum(self.fallbacks.values()),
                    fallbacks=dict(self.fallbacks), inverse=dict(self.inverse))


def inplace_inverse():
    """Butterfly inverse after GEMM has already produced BF16 dX."""
    kernel = compile_kernel("#define LP_INPLACE 1\n" + int8_sources.BACKWARD, "lp_convrot_backward")

    def launch(x, steps, out):
        width = out.size(-1)
        kernel(grid=((width + 4095) // 4096, out.size(0), 1), block=(256, 1, 1),
               args=[x, steps, out, width])

    return launch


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


def enable(model, device, emit, *, experimental=False, vector=True, convrot=True):
    """Extend this session's dispatch tables only. Preserve sharing across Q/K/V."""
    if device.type != "cuda":
        return
    layers = [m for m in model.modules() if type(m) is FrozenProjection and m.kernels
              and m.weight.dtype == torch.int8 and not m.embedding and m.relative is None]
    if not layers:
        return
    extra, report = extensions(layers, device, emit, layers[0].kernels, experimental=experimental,
                               vector=vector, convrot=convrot)
    for layer in layers:
        if layer.rotation:
            layer.rotation_plan = report
    if not extra:
        return report
    tables = {}
    for layer in layers:
        key = id(layer.kernels)
        if key not in tables:
            tables[key] = {**layer.kernels, **extra}
        layer.kernels = tables[key]
    emit("int8_kernels", vector_decode="decode4" in extra, vector_gradient="gradient4" in extra,
         convrot_projections=report.eligible if "convrot_encode" in extra else 0,
         convrot_impl=report.impl, convrot_status=report.status)
    return report


def extensions(layers, device, emit, original, *, experimental=False, vector=True, convrot=True):
    """Build a checked dispatch extension without marking packed weights as INT8 tensors."""
    widths = [m.in_features for m in layers if m.rotation == 256 and m.in_features in _WIDTHS]
    report = RotationPlan(layers, len(widths))
    if not convrot and report.rotated:
        report.status = "disabled"
    extra = {}
    variant = "butterfly" if experimental else "mma"
    candidates = {"vector": "INT8 向量反量化"} if vector else {}
    if widths and convrot:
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
            if kind == variant:
                report.status = "compiler"
            emit("warning", message=f"{name} 算子编译失败（{type(exc).__name__}），此项沿用原运算")
            continue
        if kind == "mma":
            if not convrot_mma.matches_native(
                device, tuple(sorted(set(widths))), compiled["convrot_encode"], compiled["convrot_backward"],
                original["quantize"], original["dequantize"],
            ):
                report.status = "mismatch"
                emit("warning", message="ConvRot 融合与本机原算子对照不一致，沿用原旋转和量化路径")
                continue
        extra.update(compiled)
    report.impl = extra.get("convrot_impl")
    if "decode4" in extra:
        report.decode_usage = extra["decode_usage"] = Usage()
    return extra, report
