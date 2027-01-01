"""Opt-in W4/W6 training path. Only the frozen product sees quantized activations."""

from collections import Counter
from types import SimpleNamespace

import torch
from torch.autograd.function import once_differentiable

from ..models import cuda_ops, cuda_sources, int8_kernels, int8_ops, w4_decode
from ..models.quant import FrozenProjection
from . import gemm_order, int8_gemm
from .hardware import tuned_moss


class _Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, layer, plan):
        # out is computed under no_grad so the caller can still choose the
        # ordinary autograd path on a rejected GEMM. Never save expanded W.
        ctx.layer, ctx.plan = layer, plan
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        layer, plan = ctx.layer, ctx.plan
        dx = None
        if plan.full and grad.dtype == torch.bfloat16:
            dx = plan.product(grad.contiguous(), layer, True)
        if dx is None:
            dx = int8_ops.rotate_groups(grad @ layer.matrix(grad.device, grad.dtype), layer.rotation)
        return dx, None, None, None


class Plan:
    rotation = 256

    def __init__(self, device, emit, mode, kernels, decoders):
        self.device, self.full = device, mode == "full"
        self.kernels, self.decoders = kernels, decoders
        self.gemm = int8_gemm.Plan(device, emit, auto=False)
        if tuned_moss(torch.cuda.get_device_capability(device)):
            self.gemm.gradient_rows = gemm_order.gradient_rows(gemm_order.hardware(device))
        self.plain = SimpleNamespace(rotation=0, kernels=kernels)
        self.fallbacks = Counter()
        self.shared = 0

    def linear(self, x, layer):
        if (x.device != self.device or x.dtype != torch.bfloat16 or not x.ndim
                or x.size(-1) != layer.in_features or not x.is_contiguous()
                or torch.is_autocast_enabled("cuda") or torch.are_deterministic_algorithms_enabled()
                or not 512 <= x.numel() // layer.in_features <= 65535):
            self.fallbacks["layout"] += 1
            return None
        with torch.no_grad():
            out = self.product(x, layer, False)
        return None if out is None else _Product.apply(x, out, layer, self)

    def product(self, x, layer, backward):
        scale = layer.scale.to(self.device).contiguous()
        decoder = self.decoders[layer.w4_decoder.bits]
        if backward:
            weight = decoder.matrix(layer, self.device)
            fused = int8_ops.has_inverse(self.kernels, layer.in_features, self.rotation)
            base = self if fused else self.plain
            if (self.gemm.gradient_rows and weight.shape == (16384, 3072)
                    and x.numel() // 16384 >= 3072):
                out = self.gemm.stream_gradient(x, weight, scale, base)
            else:
                codes, steps = cuda_ops._encode(x, scale, True, self.kernels)
                out = self.gemm.input_gradient((codes, weight, steps, scale), base)
            if out is not None and not fused:
                out = int8_ops.rotate_groups(out, self.rotation)
        else:
            group = cuda_ops.input_group(x)
            if group is not None and group.key == (x._version, self.rotation, id(self.kernels)):
                self.shared += 1
            codes, steps = cuda_ops._activation(x, self, scale)
            weight = decoder.matrix(layer, self.device)
            out = self.gemm.project((codes, weight.T, steps, scale), self, False)
        if out is None:
            self.fallbacks["gemm"] += 1
            return None
        return out.view(*x.shape[:-1], out.size(1))

    def summary(self):
        used = self.gemm.forward + self.gemm.backward
        result = dict(used=used, calls=used + sum(self.fallbacks.values()), forward=self.gemm.forward,
                      backward=self.gemm.backward, shared=self.shared, fallbacks=dict(self.fallbacks))
        if self.gemm.streamed:
            result.update(streamed=self.gemm.streamed, tile_rows=self.gemm.gradient_rows)
        return result


def enable(model, device, mode, emit):
    if (mode not in ("forward", "full") or device.type != "cuda" or torch.version.hip
            or not callable(getattr(torch, "_int_mm", None))):
        return None
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    layers = [m for m in model.modules() if type(m) is FrozenProjection and m.w4_decoder is not None
              and m.w4_decoder.e4m3.device == device and m.rotation == 256
              and m.in_features in cuda_sources.ROW_WIDTHS and m.out_features in cuda_sources.ROW_WIDTHS]
    if not layers:
        emit("warning", message="当前分组权重无适配的 G16、ConvRot 256 投影，继续使用 BF16 运算")
        return None
    kernels = cuda_ops.build_kernels(device, True, emit)
    if not kernels:
        return None
    decoders = {}
    for bits in sorted({m.w4_decoder.bits for m in layers}):
        try:
            decoders[bits] = w4_decode.program(device, bits, integer=True)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            emit("warning", message=f"W{bits}A8 整数解码不可用（{type(exc).__name__}），继续使用 BF16 运算")
    layers = [m for m in layers if m.w4_decoder.bits in decoders]
    if not layers:
        return None
    extra, _ = int8_kernels.extensions(layers, device, emit, kernels, vector=False)
    plan = Plan(device, emit, mode, {**kernels, **extra}, decoders)
    for layer in layers:
        layer.grouped_plan = plan
    emit("grouped_gemm", projections=len(layers), mode=mode, bits=sorted(decoders))
    return plan
