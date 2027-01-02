"""Checked MOSS projection epilogues. No reusable buffers or graph-global state."""
from functools import lru_cache
from weakref import ref

import torch
from torch.autograd.function import once_differentiable

from ..models import cuda_ops
from ..models.nvrtc import compile_kernel
from ..models.residual import has_hooks
from .hardware import indexed_device, native_bf16
from .int8_gemm import _valid
from .validation import Dispatch


@lru_cache(maxsize=16)
def _compile(device, pair, backward):
    from .moss_fused_source import GRADIENT, projection_source

    with torch.cuda.device(device):
        if backward:
            return compile_kernel(f"#define LP_SITU {int(pair)}\n" + GRADIENT, "lp_moss_gradient")
        return compile_kernel(projection_source(pair), "lp_int8_gemm")


def _project(kernel, parts, residual=None, gain=None):
    codes, rhs, steps, scale = parts
    rows = len(codes)
    pair = residual is None
    width = 8192 if pair else 3072
    y = codes.new_empty((rows, width), dtype=torch.bfloat16)
    args = [codes, rhs, steps, scale, y, rows, width, codes.size(1) // 16, scale.numel()]
    if not pair:
        args.extend((residual, gain, residual.size(1), gain.stride(0) // 2))
    kernel(grid=(width // (64 if pair else 128), (rows + 127) // 128, 1), block=(128, 1, 1), args=args)
    return y


def _gradient(kernel, pair, x, dy, scale):
    rows = dy.numel() // dy.size(-1)
    cols = 16384 if pair else 3072
    result = dy.new_empty((*dy.shape[:-1], cols))
    codes = dy.new_empty((rows, cols), dtype=torch.int8)
    steps = dy.new_empty((rows, 1), dtype=torch.float32)
    kernel(grid=(rows, 1, 1), block=(256, 1, 1),
           args=[x, dy, scale, result, codes, steps, dy.size(1), int(scale.numel() > 1)])
    return result, codes, steps


@torch.no_grad()
def _matches(kernel, device, native, pair, backward, inner, per_channel):
    # Synthetic, private generator. Include a non-contiguous modulation, two
    # batches, a zero row and a token tail. Never hold a streamed model weight.
    generator = torch.Generator(device=device).manual_seed(3159)
    kw = dict(device=device, generator=generator)
    width = 16384 if pair else 3072
    scale = torch.rand((width if per_channel else 1, 1), **kw)
    gain = torch.randn(2, 6, 3072, dtype=torch.bfloat16, **kw)[:, 5:6]
    rows = 134
    if backward:
        x = torch.randn(2, 67, width, dtype=torch.bfloat16, **kw) if pair else gain.contiguous()
        dy = torch.randn(2, 67, 8192 if pair else width, dtype=torch.bfloat16, **kw)
        dy[0, 0].zero_()
        ref = cuda_ops.gate_gradient(x, dy, native["gate_grad"]) if pair else dy * x
        q, steps = cuda_ops._encode(ref, scale, True, native)
        actual, aq, asteps = _gradient(kernel, pair, x, dy, scale)
        return torch.equal(ref, actual) and torch.equal(q, aq) and torch.equal(steps, asteps)
    # The addressing of the paired halves is width-specific. Only two K
    # tiles are needed for the epilogue probe, except a third for wraparound.
    k = min(inner, 192)
    a = torch.randint(-127, 128, (rows, k), dtype=torch.int8, **kw)
    b = torch.randint(-127, 128, (width, k), dtype=torch.int8, **kw).T
    steps = torch.rand((rows, 1), **kw) * .0001
    args = (a, b, steps, scale)
    out = (cuda_ops.int8_mm(a, b).float() * steps * scale.T).bfloat16()
    if pair:
        return torch.equal(_project(kernel, args), cuda_ops.PackedGate.apply(out, native))
    residual = torch.randn(2, 67, width, dtype=torch.bfloat16, **kw)
    expected = torch.addcmul(residual, out.view_as(residual), gain)
    return torch.equal(expected, _project(kernel, args, residual, gain).view_as(expected))


class Boundary:
    def __init__(self, device, emit):
        self.device, self.emit = indexed_device(device), emit
        self.dispatch = Dispatch()
        self.kernels = {}
        self.encoded = self.projected = 0

    def summary(self):
        return dict(**self.dispatch.summary(), encoded=self.encoded, projected=self.projected)

    def kernel(self, base, pair, backward):
        key = pair, backward, base.in_features, base.scale.numel() > 1
        if key not in self.kernels:
            try:
                kernel = _compile(self.device, pair, backward)
                ok = _matches(kernel, self.device, base.kernels, *key)
                self.kernels[key] = kernel if ok else "mismatch"
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError, NotImplementedError):
                self.kernels[key] = "compiler"
            if isinstance(self.kernels[key], str):
                self.emit("warning", message="MOSS 投影融合不可用，沿用原运算", reason=self.kernels[key])
        kernel = self.kernels[key]
        if isinstance(kernel, str):
            return self.dispatch.skip(kernel)
        return kernel

    def frozen(self, layer, x, residual=None, gain=None, seed=None):
        from ..models.quant import FrozenProjection

        pair = residual is None
        if (type(layer) is not FrozenProjection or not layer.training or not torch.is_grad_enabled()
                or x.requires_grad or has_hooks(layer) or not _eligible(layer, x)
                or layer.in_features != x.size(-1) or x.size(-1) not in (3072, 8192)
                or layer.out_features != (16384 if pair else 3072)
                or (pair and x.size(-1) != 3072) or layer.low_vram):
            return self.dispatch.skip("layout")
        if not pair and (not _residual_layout(residual, gain, x)
                         or residual.requires_grad or gain.requires_grad):
            return self.dispatch.skip("layout")
        kernel = self.kernel(layer, pair, False)
        if kernel is None:
            return None
        with cuda_ops.share_input(x, seed, grouped=False):
            parts = cuda_ops.int8_operands(x, layer, False)
        if not _valid(*parts, False, 0):
            # The weight has already been requested. Finish the same read
            # instead of advancing a streamed window a second time.
            self.dispatch.skip("layout")
            raw = cuda_ops.int8_product(x, layer, False, parts=parts)
            return (cuda_ops.PackedGate.apply(raw, layer.kernels) if pair
                    else torch.addcmul(residual, raw, gain))
        y = _project(kernel, parts, residual, gain)
        self.dispatch.counts["used"] += 1
        self.projected += 1
        return y.view(*x.shape[:-1], -1)

    def gradient(self, base, pair, x, dy):
        if not (_eligible(base, dy) and dy.size(-1) == (8192 if pair else 3072)
                and x.device == dy.device and x.dtype == dy.dtype
                and (x.shape == (*dy.shape[:-1], 16384) if pair else x.shape == (len(dy), 1, 3072))
                and base.out_features == (16384 if pair else 3072)
                and base.scale.is_cuda and base.scale.is_contiguous() and base.scale.device == dy.device
                and base.scale.dtype == torch.float32 and base.scale.numel() in (1, base.out_features)
                and not x.data_ptr() % 4 and not dy.data_ptr() % 4
                and getattr(base, "nvfp4_plan", None) is None and not has_hooks(base)):
            return self.dispatch.skip("layout")
        kernel = self.kernel(base, pair, True)
        if kernel is None:
            return None
        scale = base.scale
        grad, q, s = _gradient(kernel, pair, x.contiguous(), dy.contiguous(), scale)
        # The auxiliary value follows *only* this autograd edge. A hook that
        # replaces, mutates or accumulates dY must force ordinary re-encoding.
        # No map indexed by data pointers, no graph or batch lifetime cache.
        grad._lp_row_codes = (ref(grad), base, scale, scale._version, grad._version, q, s, self,
                              torch.cuda.current_stream(grad.device))
        self.encoded += 1
        return grad


def take_gradient(grad, base):
    data = getattr(grad, "_lp_row_codes", None)
    if data is None:
        return None
    original, owner, scale, version, stamp, codes, steps, plan, stream = data
    del grad._lp_row_codes
    if (original() is not grad or base is not owner or scale is not base.scale or scale._version != version
            or grad._version != stamp or not grad.is_contiguous() or grad.shape[-1] != codes.size(1)
            or grad.numel() != codes.numel() or stream != torch.cuda.current_stream(grad.device)):
        plan.dispatch.skip("gradient_changed")
        return None
    plan.dispatch.counts["used"] += 1
    return codes, steps


def _eligible(base, x):
    return (x.ndim == 3 and x.size(1) > 0 and cuda_ops._bf16_cuda(x)
            and x.size(0) * x.size(1) <= 32768 and base.kernels and base.weight.dtype == torch.int8
            and getattr(base, "gemm_plan", None) is not None and base.relative is None
            and base.scale is not None and base.bias is None and not base.embedding
            and getattr(base, "channel_split", None) is None
            and not torch.are_deterministic_algorithms_enabled())


def _residual_layout(x, gain, ref):
    return (x.shape == (*ref.shape[:-1], 3072) and gain.shape == (len(x), 1, 3072)
            and x.dtype == gain.dtype == torch.bfloat16 and x.device == gain.device == ref.device
            and x.is_contiguous() and gain.stride(-1) == 1 and gain.stride(0) % 2 == 0
            and gain.stride(0) * (len(x)-1) < 2**31 and not (x.data_ptr() % 4 or gain.data_ptr() % 4))


class _Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, delta, gain, plan, base):
        ctx.plan, ctx.base = plan, base
        ctx.save_for_backward(gain)
        return torch.addcmul(x, delta, gain)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gain, = ctx.saved_tensors
        branch = ctx.plan.gradient(ctx.base, False, gain, grad) if ctx.needs_input_grad[1] else None
        if branch is None and ctx.needs_input_grad[1]:
            branch = grad * gain
        return grad, branch, None, None, None


def residual_add(block, layer, x, delta, gain):
    plan = block.residual_plan
    base = getattr(layer, "base", None)
    if (plan and base is not None and getattr(base, "gemm_plan", None) is not None
            and delta.requires_grad and not gain.requires_grad and _residual_layout(x, gain, delta)
            and delta.shape == x.shape and delta.dtype == x.dtype and not has_hooks(layer)):
        return _Add.apply(x, delta, gain, plan, base)
    return torch.addcmul(x, delta, gain)


def attach(model, device, emit, options):
    if not options or torch.version.hip or not native_bf16(torch.cuda.get_device_capability(device)):
        return {}
    from ..models.quant import FrozenProjection

    plans = {key: Boundary(device, emit) for key in options}
    for block in model.layers:
        if not block.kernels or block.residual_path is not None:
            continue
        block.frozen_ffn = plans.get("moss_frozen_ffn")
        block.residual_plan = plans.get("moss_residual_fusion")
        layer = block.proj["ffn_up_gate"]
        base = getattr(layer, "base", None)
        if ("moss_gate_gradient" in plans and type(base) is FrozenProjection
                and getattr(base, "gemm_plan", None) and not has_hooks(layer)
                and (getattr(layer, "int8_up", None) or getattr(layer, "mix_plan", None))):
            block.gate_gradient = (plans["moss_gate_gradient"], base)
    return plans
