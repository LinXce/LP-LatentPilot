"""Opt-in FP8 frozen projections. BF16 adapters, model state and inference are unchanged."""
from collections import Counter
from functools import lru_cache

import torch

from ..models import cuda_ops, fp8_ops
from ..models.nvrtc import compile_kernel
from ..models.quant import FrozenProjection
from . import byte_gemm, gemm_order, hardware

_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_ERRORS = (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError)


@lru_cache(maxsize=16)
def _product(device, dtype, direct=False):
    """Check the MMA layout, both row scales and the ragged last tile once per variant."""
    from .gemm_source import SOURCE

    header = (f"#define LP_FP8 1\n#define LP_E5 {int(dtype == torch.float8_e5m2)}\n"
              f"#define LP_DIRECT {int(direct)}\n")
    with torch.cuda.device(device), torch.no_grad():
        kernel = compile_kernel(header + SOURCE, "lp_int8_gemm")
        # Small exact integers keep this probe independent of cuBLAS precision policy.
        m, k, n = 129, 384, 256
        notches = torch.arange(m * k, device=device).reshape(m, k)
        a = (notches.remainder(7) - 3).to(torch.float8_e4m3fn)
        b = (torch.arange(k * n, device=device).reshape(k, n).remainder(11) - 5).to(dtype)
        steps = (notches[:, :1].remainder(5) + 1).float() / 64
        scales = (torch.arange(n, device=device).remainder(3) + 1).float().view(n, 1) / 16
        ref = (a.bfloat16().float() @ b.bfloat16().float()) * steps
        if not direct:
            ref.mul_(scales.T)
        trial = torch.empty_like(ref, dtype=torch.bfloat16)
        rhs = b if direct else b.T.contiguous().T
        byte_gemm.launch(kernel, a, rhs, steps, scales, trial, direct, group=1 if direct else 0)
        if not torch.equal(trial, ref.bfloat16()):
            raise ValueError("FP8 矩阵算子校验失败")
        return kernel


def _eligible(layer):
    return (type(layer) is FrozenProjection and layer.weight.dtype in _DTYPES
            and layer.scale is not None and layer.scale.dtype == torch.float32
            and layer.scale.shape in ((1, 1), (layer.out_features, 1))
            and not layer.embedding and not layer.rotation and layer.relative is None
            and layer.weight.ndim == 2 and layer.weight.is_contiguous()
            and layer.in_features in fp8_ops.WIDTHS and layer.out_features in fp8_ops.WIDTHS)


class _Product(torch.autograd.Function):
    """Keep no activations, scales or paged matrix views alive until the backward pass."""
    @staticmethod
    def forward(ctx, x, layer, plan):
        ctx.layer, ctx.plan = layer, plan
        return plan.compute(x, layer, backward=False)

    @staticmethod
    def backward(ctx, dy):
        plan, layer = ctx.plan, ctx.layer
        if plan.full and plan.accepts(dy, layer, backward=True):
            return plan.compute(dy, layer, backward=True), None, None
        return dy @ layer.matrix(dy.device, dy.dtype), None, None


class Plan:
    def __init__(self, device, mode):
        self.device = device
        self.full = mode == "full"
        self.products, self.direct = {}, {}
        self.input = self.gradient = None
        self.forward = self.backward = self.shared = self.transposed = 0
        self.gradient_rows = self.streamed = 0
        self.fallbacks = Counter()

    def accepts(self, x, layer, backward):
        width = layer.out_features if backward else layer.in_features
        if (x.dtype != torch.bfloat16 or x.device != self.device or x.ndim < 2 or x.size(-1) != width
                or torch.are_deterministic_algorithms_enabled() or not x.is_contiguous()
                or x.data_ptr() % 8 or layer.weight.data_ptr() % 16
                or (layer.scale.numel() > 1 and layer.scale.data_ptr() % 16)):
            self.fallbacks["layout"] += 1
            return False
        rows = x.numel() // width
        if not 512 <= rows <= 65535:
            self.fallbacks["rows"] += 1
            return False
        if backward:
            if layer.scale.numel() != 1 and self.gradient is None:
                self.fallbacks["compiler"] += 1
                return False
            # Without the direct load a column-major RHS needs an extra byte copy.
            # Keep the ordinary BF16 backward when memory is prioritized.
            if layer.low_vram and layer.weight.dtype not in self.direct:
                self.fallbacks["budget"] += 1
                return False
        return True

    def linear(self, x, layer):
        if self.accepts(x, layer, backward=False):
            return _Product.apply(x, layer, self)
        return None

    def _input(self, x, flat):
        group = cuda_ops.input_group(x)
        if group is None:
            return fp8_ops.encode(self.input, flat)
        key = (x._version, "fp8", id(self))
        if group.key != key:
            group.pair = fp8_ops.encode(self.input, flat)
            group.key = key
        else:
            self.shared += 1
        return group.pair

    def _stream_gradient(self, flat, weight, scale, scaled):
        """Each row has its own E4M3 step. Keep the full K reduction for every row."""
        out = flat.new_empty((flat.size(0), weight.size(1)))
        kernel = self.direct[weight.dtype]
        for start in range(0, flat.size(0), self.gradient_rows):
            sl = slice(start, start + self.gradient_rows)
            codes, steps = (fp8_ops.encode(self.gradient, flat[sl], scale) if scaled
                            else fp8_ops.encode(self.input, flat[sl]))
            byte_gemm.launch(kernel, codes, weight, steps, scale, out[sl], scaled,
                             group=byte_gemm.direct_group(codes.size(0)))
            del codes, steps
        self.backward += 1
        self.transposed += 1
        self.streamed += 1
        return out

    def compute(self, x, layer, backward):
        flat = x.view(-1, x.size(-1))
        weight = layer.stored_weight(x.device)
        scale = layer.scale.to(x.device).contiguous()
        # dX = (dY * scale_w) @ W. Fold a scalar into the epilogue instead.
        scaled = backward and scale.numel() > 1
        if (backward and self.gradient_rows and weight.dtype in self.direct
                and weight.shape == (16384, 3072) and flat.size(0) >= 3072):
            out = self._stream_gradient(flat, weight, scale, scaled)
            return out.view(*x.shape[:-1], out.size(1))
        if backward:
            codes, steps = (fp8_ops.encode(self.gradient, flat, scale) if scaled
                            else fp8_ops.encode(self.input, flat))
        else:
            codes, steps = self._input(x, flat)
        kernel = self.products[weight.dtype]
        group = 0
        if not backward:
            rhs = weight.T
            self.forward += 1
        elif weight.dtype in self.direct:
            rhs = weight
            kernel = self.direct[weight.dtype]
            group = byte_gemm.direct_group(flat.size(0))
            self.backward += 1
            self.transposed += 1
        else:
            rhs = weight.T.contiguous().T
            self.backward += 1
        out = flat.new_empty((flat.size(0), rhs.size(1)))
        byte_gemm.launch(kernel, codes, rhs, steps, scale, out, scaled, group=group)
        return out.view(*x.shape[:-1], rhs.size(1))

    def summary(self):
        used = self.forward + self.backward
        result = dict(used=used, calls=used + sum(self.fallbacks.values()), forward=self.forward,
                      backward=self.backward, shared=self.shared, direct=self.transposed, fallbacks=dict(self.fallbacks))
        if self.streamed:
            result.update(streamed=self.streamed, tile_rows=self.gradient_rows)
        return result


def _checked(emit, title, build, fallback):
    try:
        return build()
    except torch.cuda.OutOfMemoryError:
        raise
    except _ERRORS as exc:
        emit("warning", message=f"FP8 {title}不可用（{type(exc).__name__}），{fallback}")
        return None


def enable(model, device, mode, emit):
    if mode not in ("forward", "full") or device.type != "cuda" or torch.version.hip:
        return None
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    layers = [m for m in model.modules() if _eligible(m)]
    if not layers or not hardware.fp8_gemm(capability):
        emit("warning", message="FP8 矩阵加速没有可用的投影或设备，沿用 BF16 计算")
        return None
    plan = Plan(device, mode)
    if plan.full and hardware.tuned_moss(capability):
        plan.gradient_rows = gemm_order.gradient_rows(gemm_order.hardware(device))
    plan.input = _checked(emit, "激活编码", lambda: fp8_ops.encoder(device), "沿用 BF16 计算")
    if not plan.input:
        return None
    for dtype in dict.fromkeys(m.weight.dtype for m in layers):
        compiled = _checked(emit, "矩阵乘法", lambda: _product(device, dtype), "该格式沿用 BF16 计算")
        if not compiled:
            continue
        plan.products[dtype] = compiled
        if plan.full:
            direct = _checked(emit, "分块转置", lambda: _product(device, dtype, True), "按需转置当前权重")
            if direct:
                plan.direct[dtype] = direct
    layers = [m for m in layers if m.weight.dtype in plan.products]
    if not layers:
        return None
    if plan.full and any(m.scale.numel() > 1 for m in layers):
        plan.gradient = _checked(emit, "梯度编码", lambda: fp8_ops.encoder(device, True), "逐行缩放的权重仍用 BF16 反向")
    for layer in layers:
        layer.fp8_plan = plan
    emit("fp8_gemm", mode=mode, projections=len(layers))
    return plan
