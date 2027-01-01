"""LoKr factor mixing. Only the accelerated training worker loads CUDA."""
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ..models.nvrtc import compile_kernel
from .validation import Dispatch


@lru_cache(maxsize=8)
def _compile(device):
    from .lokr_source import MIX

    with torch.cuda.device(device):
        return compile_kernel(MIX, "lp_lokr_mix")


def _mix(kernel, x, weight, saved=None):
    channels = x.numel() // 8
    out = torch.empty_like(x)
    backward = saved is not None
    if backward:
        grad = x.new_empty((channels, 8))
        rows = torch.empty_like(grad)
    else:
        saved = grad = rows = x  # unused kernel arguments
    kernel(grid=((channels + 63) // 64, 1, 1), block=(128, 1, 1),
           args=[x, weight, out, x.size(-1), channels, int(backward), saved, grad, rows])
    if backward:
        return out, grad, rows
    return out


class _Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, kernel):
        ctx.kernel = kernel
        ctx.save_for_backward(x, weight)
        return _mix(kernel, x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx, dy, rows = _mix(ctx.kernel, grad.contiguous(), weight, x)
        return dx, dy.T @ rows, None


def _matches(kernel, width, device):
    """Bound the probe and use a private generator, including nonzero gradients."""
    rng = torch.Generator(device=device).manual_seed(910)
    opts = dict(device=device, dtype=torch.bfloat16, generator=rng)
    x = torch.randn(17, 8, width, **opts)
    grad = torch.randn(x.shape, **opts)
    w = torch.randn(8, 8, **opts)
    actual = _mix(kernel, x, w)
    dx, dy, rows = _mix(kernel, grad, w, x)
    return (torch.equal(actual, F.linear(x.mT, w).mT)
            and torch.equal(dx, F.linear(grad.mT, w.T).mT)
            and torch.equal(dy.view_as(grad.mT), grad.mT)
            and torch.equal(rows.view_as(x.mT), x.mT))


class Plan:
    def __init__(self, kernel, device):
        self.kernel, self.device = kernel, device
        self.dispatch = Dispatch()
        self.fused_calls = 0

    def mix(self, x, weight):
        if x.ndim < 2:
            return self.dispatch.skip("layout")
        width = x.size(-1)
        if (not x.is_cuda or x.dtype != torch.bfloat16 or x.device != self.device
                or not x.is_contiguous() or x.size(-2) != 8 or not 16 <= width <= 2048
                or width % 16 or not 0 < x.numel() < 2**31 or weight.device != x.device
                or weight.shape != (8, 8) or weight.dtype != x.dtype or not weight.is_contiguous()
                or torch.are_deterministic_algorithms_enabled()):
            return self.dispatch.skip("layout")
        if self.dispatch.accept(width, lambda: _matches(self.kernel, width, x.device)):
            return _Mix.apply(x, weight, self.kernel)
        return None

    def summary(self):
        return dict(**self.dispatch.summary(), fused_projections=self.fused_calls)


def can_project(layer, x):
    from ..models.quant import FrozenProjection
    from .int8_gemm import _auto

    base = layer.base
    gemm = getattr(base, "gemm_plan", None)
    if type(base) is not FrozenProjection or layer.factor != 8 or x.ndim < 2 or gemm is None:
        return False
    if gemm.auto and not _auto(x.numel() // base.in_features, base.in_features,
                               base.out_features, 0, base.low_vram):
        return False
    return (base.training and base.kernels and x.is_cuda and x.dtype == torch.bfloat16 and x.numel() > 0
            and not base._forward_hooks and not base._forward_pre_hooks
            and not base._backward_hooks and not base._backward_pre_hooks
            and base.weight.dtype == torch.int8 and base.bias is None and not base.embedding
            and base.relative is None and base.out_features % 128 == 0
            and not torch.are_deterministic_algorithms_enabled())


def project(layer, x, frozen_input, reduced, up):
    from ..models.cuda_ops import int8_operands

    # Q/K/V must see the same input object for shared quantization. Only
    # the gradient edge uses the earlier view to preserve addition order.
    with torch.no_grad():
        parts = int8_operands(x, layer.base, False)
    return _Projection.apply(frozen_input, reduced, up, layer.base, layer.scale,
                             layer.mix_plan, parts, layer.cache_rows)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, low, up, base, scale, plan, parts, cache_rows):
        from ..models.cuda_ops import int8_product

        ctx.base, ctx.scale = base, scale
        ctx.save_for_backward(low, up)
        out = base.gemm_plan.project(parts, base, False, (low, up, scale, plan),
                                     0 if base.low_vram else cache_rows, factor=8)
        if out is not None:
            return out.view(*x.shape[:-1], base.out_features)
        # The streamed weight was already fetched. Never consume the next
        # prefetch slot or recompute a shared activation on rejection.
        frozen = int8_product(x, base, False, parts=parts)
        return frozen + F.linear(low, up).flatten(-2) * scale

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        from ..models.cuda_ops import int8_product

        low, up = ctx.saved_tensors
        rows = grad.reshape(-1, up.size(0))
        # Match the original derivative, including rounding the scaled
        # BF16 gradient before either matrix multiply.
        if ctx.scale != 1.:
            rows = rows * ctx.scale
        dlow = (rows @ up).view_as(low) if ctx.needs_input_grad[1] else None
        dup = rows.T @ low.reshape(-1, up.size(1)) if ctx.needs_input_grad[2] else None
        del rows
        dx = int8_product(grad, ctx.base, True) if ctx.needs_input_grad[0] else None
        return dx, dlow, dup, None, None, None, None, None


def enable(layers, device, emit):
    if device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    layers = [p for p in layers if p.factor == 8 and not p.dropout
              and (p.rank or p.base.in_features // 8) % 16 == 0
              and 16 <= (p.rank or p.base.in_features // 8) <= 2048]
    if not layers:
        return None
    device = layers[0].lokr_w1.device
    try:
        plan = Plan(_compile(device), device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"LoKr 混合算子编译失败（{type(exc).__name__}），沿用原生计算")
        return None
    for layer in layers:
        layer.mix_plan = plan
    return plan
