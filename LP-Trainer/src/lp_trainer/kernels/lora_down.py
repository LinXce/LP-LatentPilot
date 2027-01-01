"""MOSS training-only LoRA reductions. Masters, gradients and exports stay in the original basis."""
from collections import Counter
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ..models import cuda_ops
from ..models.cuda_sources import _CONVERT
from ..models.nvrtc import compile_kernel

# Emit contiguous [projection, token, rank] in the same pass as dequantization.
# This avoids three strided copies before the existing fused up projection.
_DECODE = _CONVERT + r"""
extern "C" __global__ void lp_lora_split(
        const int *acc, const float *xs, const float *ws, unsigned short *out,
        int rows, int rank, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * groups * rank) return;
    int col = i % (groups * rank), row = i / (groups * rank);
    int dst = ((col / rank) * rows + row) * rank + col % rank;
    out[dst] = write_bf((float)acc[i] * xs[row] * ws[col]);
}
"""


@lru_cache(maxsize=8)
def _decoder(device):
    with torch.cuda.device(device):
        return compile_kernel(_DECODE, "lp_lora_split")


def _split(values, groups):
    rows, cols = values.shape
    return values.view(rows, groups, cols // groups).transpose(0, 1).contiguous()


class _Down(torch.autograd.Function):
    """Use a BF16 linear surrogate for the quantized branch's two derivatives.

    The original tensors participate in checkpoint recomputation. Never put
    INT8 codes, transformed weights or optimizer-step caches in this context.
    """

    @staticmethod
    def forward(ctx, x, weight, values):
        ctx.save_for_backward(x, weight if x.requires_grad else None)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        g = dy.transpose(0, 1).reshape(x.numel() // x.size(-1), -1)
        dx = (g @ weight).view_as(x) if ctx.needs_input_grad[0] else None
        dw = g.T @ x.flatten(0, -2) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def _ready(layer):
    # A forward hook can substitute another input. It must see the ordinary
    # ungrouped evaluation, including a fresh activation for that input.
    return (layer.training and layer.base.training and not layer._forward_pre_hooks
            and not layer._forward_hooks and not layer._backward_hooks and not layer._backward_pre_hooks
            and not layer.base._forward_pre_hooks and not layer.base._forward_hooks
            and not layer.base._backward_hooks and not layer.base._backward_pre_hooks)


def compatible_input(x, layers):
    """Check the current tensor and hooks without recording a dispatch."""
    return (x.dtype == torch.bfloat16 and x.is_cuda and x.ndim >= 2 and 0 < x.numel() < 2**31
            and x.numel() // x.size(-1) <= 65535
            and all(_ready(layer) and layer.down.device == x.device and layer.down.size(1) == x.size(-1)
                    for layer in layers))


class Plan:
    def __init__(self, mode, decoder=None):
        self.mode = mode
        self.decoder = decoder
        self.packed = self.shared = self.rotated = self.used = 0
        self.fallbacks = Counter()

    def summary(self):
        return dict(mode=self.mode, calls=self.used + sum(self.fallbacks.values()), used=self.used,
                    packed=self.packed, shared=self.shared, rotated=self.rotated, fallbacks=dict(self.fallbacks))

    def _can_run(self, x, layers):
        if not torch.is_grad_enabled() or x.is_inference():
            return False
        if not compatible_input(x, layers):
            self.fallbacks["layout"] += len(layers)
            return False
        return True

    def _shared(self, x, weight, base, groups, *, detached=False):
        # Quantize the current A every time. A fused optimizer may write the
        # parameter without bumping its PyTorch version counter.
        with torch.no_grad():
            pair = cuda_ops._activation(x, base, base.scale)
            codes, steps = pair
            a, scales = cuda_ops._encode(weight, base.scale, False, base.kernels, base.rotation)
            product = cuda_ops.int8_mm(codes, a.T)
            rows, width = product.shape
            rank = width // groups
            if self.decoder:
                values = weight.new_empty((groups, rows, rank))
                self.decoder(grid=((product.numel() + 255) // 256, 1, 1), block=(256, 1, 1),
                             args=[product, steps, scales, values, rows, rank, groups])
            else:
                values = _split(cuda_ops._decode(product, steps, scales, False, base.kernels), groups)
        # A non-reentrant checkpoint may stop at _Down.apply once its saved
        # tensors are rebuilt. The matrix operation above has already run.
        self.used += groups
        self.shared += groups
        self.packed += int(groups == 3)
        if base.rotation:
            self.rotated += groups
        return _Down.apply(x.detach() if detached else x, weight, values), pair

    def single(self, layer, x, down):
        if not self._can_run(x, (layer,)):
            return None
        values, pair = self._shared(x, layer.down.bfloat16(), layer.base, 1, detached=down is not None)
        return values.view(*x.shape[:-1], -1), down, pair

    def qkv(self, x, layers):
        if not self._can_run(x, layers):
            return None
        weight = torch.cat([layer.down for layer in layers]).bfloat16()
        if layers[0].down_plan:
            values, _ = self._shared(x, weight, layers[0].base, 3)
        else:
            values = _split(F.linear(x.flatten(0, -2), weight), 3)
            self.packed += 1
            self.used += 3
        return tuple(low.view(*x.shape[:-1], -1) for low in values.unbind(0))


def enable(model, device, runtime, emit):
    from ..methods.lora import LoRALinear

    mode = runtime["lora_down"]
    selected = set(runtime.get("lora_int8_projections", ()))
    decoder = None
    if mode == "shared_int8":
        try:
            decoder = _decoder(device)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            emit("warning", message=f"LoRA 下投影拆分算子不可用（{type(exc).__name__}），沿用分步反量化")
    plan = Plan(mode, decoder)
    active = 0
    for block in model.layers:
        eligible = {}
        for name, layer in block.proj.items():
            if (type(layer) is not LoRALinear or not layer.int8_up or not layer.fused_add
                    or layer.compute_dtype == torch.float32 or layer.dropout or layer.rank_dropout
                    or layer.module_dropout or layer.base.rotation not in (0, 256)):
                continue
            eligible[name] = layer
            if mode == "shared_int8" and (not selected or name in selected):
                layer.down_plan = plan
                active += 1
        qkv = [eligible[k] for k in "qkv" if k in eligible]
        if len(qkv) == 3 and len({(p.down.size(0), p.base.rotation, id(p.base.kernels),
                                   p.down_plan is not None) for p in qkv}) == 1:
            block.qkv_plan = plan
            if mode == "packed_qkv":
                active += 3
    if not active:
        emit("kernel_fallback", operator="lora_down", reason="layout")
    return plan
