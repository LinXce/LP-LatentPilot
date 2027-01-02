"""LoKr factor mixing. Only the accelerated training worker loads CUDA."""
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ..models.nvrtc import compile_kernel
from .hardware import native_bf16
from .validation import Dispatch


@lru_cache(maxsize=8)
def _compile(device, factor):
    from .lokr_source import MIX

    with torch.cuda.device(device):
        return compile_kernel(f"#define LP_LOKR_FACTOR {factor}\n" + MIX, "lp_lokr_mix")


def _mix(kernel, x, weight, saved=None):
    factor = weight.size(0)
    channels = x.numel() // factor
    out = torch.empty_like(x)
    backward = saved is not None
    if backward:
        grad = x.new_empty((channels, factor))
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
    def forward(ctx, x, weight, kernel, backward):
        ctx.factor_backward = backward
        ctx.kernel = kernel
        ctx.save_for_backward(x, weight)
        return _mix(kernel, x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.contiguous()
        if ctx.factor_backward is not None:
            result = ctx.factor_backward.run(x, grad, weight, ctx.needs_input_grad[0])
            if result is not None:
                return *result, None, None
        if weight.size(0) == 16 and (not ctx.needs_input_grad[0] or x.size(-1) >= 512):
            # Full W2 on the 8192-wide down projection would otherwise keep
            # dX alongside two full transposes. Finish dW first so dX can
            # reuse their memory. Its contraction is still a single MMA.
            dw = grad.mT.contiguous().view(-1, 16).T @ x.mT.contiguous().view(-1, 16)
            dx = _mix(ctx.kernel, grad, weight.T.contiguous()) if ctx.needs_input_grad[0] else None
            return dx, dw, None, None
        dx, dy, rows = _mix(ctx.kernel, grad, weight, x)
        return dx, dy.T @ rows, None, None


def _matches(kernel, factor, width, device):
    """Bound the probe and use a private generator, including nonzero gradients."""
    rng = torch.Generator(device=device).manual_seed(910)
    opts = dict(device=device, dtype=torch.bfloat16, generator=rng)
    x = torch.randn(17, factor, width, **opts)
    grad = torch.randn(x.shape, **opts)
    w = torch.randn(factor, factor, **opts)
    actual = _mix(kernel, x, w)
    dx, dy, rows = _mix(kernel, grad, w, x)
    return (torch.equal(actual, F.linear(x.mT, w).mT)
            and torch.equal(dx, F.linear(grad.mT, w.T).mT)
            and torch.equal(dy.view_as(grad.mT), grad.mT)
            and torch.equal(rows.view_as(x.mT), x.mT))


class Plan:
    def __init__(self, kernels, device, *, projection=True):
        self.kernels, self.device = kernels, device
        self.dispatch = Dispatch()
        self.projection = Dispatch() if projection else None
        self.fused_calls = 0
        self.factor16_calls = 0
        self.backward = None

    def mix(self, x, weight):
        if x.ndim < 2:
            return self.dispatch.skip("layout")
        factor, width = x.shape[-2:]
        kernel = self.kernels.get(factor)
        if (not x.is_cuda or x.dtype != torch.bfloat16 or x.device != self.device
                or not x.is_contiguous() or kernel is None or not 16 <= width <= 2048
                or width % 16 or not 0 < x.numel() < 2**31 or weight.device != x.device
                or weight.shape != (factor, factor) or weight.dtype != x.dtype or not weight.is_contiguous()
                or torch.are_deterministic_algorithms_enabled()):
            return self.dispatch.skip("layout")
        if self.dispatch.accept((factor, width), lambda: _matches(kernel, factor, width, x.device)):
            self.factor16_calls += int(factor == 16)
            return _Mix.apply(x, weight, kernel, self.backward)
        return None

    def summary(self):
        return dict(**self.dispatch.summary(), fused_projections=self.fused_calls, factor16_used=self.factor16_calls)

    def record_projection(self, layer, x):
        """Track only training calls. No probes, no extra tensor work or device reads."""
        if self.projection is None:
            return False
        if can_project(layer, x):
            return True
        self.projection.skip("layout" if getattr(layer.base, "gemm_plan", None) else "gemm_unavailable")
        return False


def can_project(layer, x):
    from ..models.quant import FrozenProjection
    from .int8_gemm import _auto

    base = layer.base
    gemm = getattr(base, "gemm_plan", None)
    if type(base) is not FrozenProjection or layer.factor not in (8, 16) or x.ndim < 2 or gemm is None:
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
    # Native W1 returns a transpose. Pack it only for projection-only mode.
    # A failed W1 validation must keep the original unfused fallback intact.
    if not layer.mix_plan.kernels:
        reduced = reduced.contiguous()
    return _Projection.apply(frozen_input, reduced, up, layer.base, layer.scale,
                             layer.mix_plan, parts, layer.cache_rows)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, low, up, base, scale, plan, parts, cache_rows):
        from ..models.cuda_ops import int8_product

        ctx.base, ctx.scale = base, scale
        ctx.save_for_backward(low, up)
        out = base.gemm_plan.project(parts, base, False, (low, up, scale, plan),
                                     0 if base.low_vram else cache_rows, factor=low.size(-2))
        if out is not None:
            plan.projection.counts["used"] += 1
            return out.view(*x.shape[:-1], base.out_features)
        plan.projection.skip("gemm_fallback")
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


def enable(layers, device, emit, *, mix=True, projection=True, backward=False):
    if not (mix or projection) or device.type != "cuda" or torch.version.hip:
        return None
    if not native_bf16(torch.cuda.get_device_capability(device)):
        return None
    layers = [p for p in layers if p.factor in (8, 16)
              and not (p.dropout or p.rank_dropout or p.module_dropout)
              and p.compute_dtype in (None, torch.bfloat16)
              and 16 <= (width := p.rank or p.base.in_features // p.factor) <= 2048 and width % 16 == 0]
    if not layers:
        return None
    device = layers[0].lokr_w1.device
    kernels = {}
    factors = sorted({p.factor for p in layers}) if mix else ()
    for factor in factors:
        try:
            kernels[factor] = _compile(device, factor)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            emit("warning", message=f"LoKr 因子 {factor} 混合算子编译失败（{type(exc).__name__}），沿用原生计算")
    if mix and not kernels:
        return None
    plan = Plan(kernels, device, projection=projection)
    if backward and kernels:
        from .lokr_backward import FactorBackward
        plan.backward = FactorBackward(device, kernels, emit)
    for layer in layers:
        if not mix or layer.factor in kernels:
            layer.mix_plan = plan
    return plan
