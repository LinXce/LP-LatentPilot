"""Frozen, optionally paged or packed projections. No custom CUDA extension required."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from ..files import UserError


@lru_cache(maxsize=32)
def _rotation(size, device, dtype):
    # ConvRot uses a normalized, symmetric base-four Hadamard transform.
    # The matrix is its own inverse. Build it only once for each compute type.
    with torch.inference_mode(False):
        h4 = torch.full((4, 4), 0.5)
        h4[torch.arange(4), torch.arange(3, -1, -1)] = -0.5
        result = h4
        while result.shape[0] < size:
            result = torch.kron(result, h4)
        return result.to(device=device, dtype=dtype)


def rotate_groups(x, size):
    if not size:
        return x
    return (x.reshape(-1, size) @ _rotation(size, x.device, x.dtype)).reshape_as(x)


def compress(weight, precision):
    """Row-wise storage quantization. Limit scratch memory to one projection."""
    if precision not in ("int8", "fp8"):
        raise UserError(f"未知底模存储精度 {precision}")
    dtype = torch.int8 if precision == "int8" else torch.float8_e4m3fn
    bound = 127 if precision == "int8" else 448
    data = weight.float()
    scale = data.abs().amax(1, keepdim=True).clamp_min_(1e-12) / bound
    values = (data / scale).clamp_(-bound, bound)
    if precision == "int8":
        values.round_()
    return values.to(dtype), scale


def unpack_w4(packed, relative, levels):
    """Comfy W4A8 puts the even column in the low half-byte."""
    raw = packed.view(torch.uint8)
    indices = torch.stack((raw & 15, raw >> 4), dim=-1).int()
    codes = levels.float()[indices].view(*relative.shape, -1)
    return codes.mul_(relative.float().unsqueeze(-1)).round_().clamp_(-127, 127).flatten(1)


class _Matmul(torch.autograd.Function):
    """Re-materialize one frozen matrix for dX, never retain its expanded copy."""

    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        return F.linear(x, module.matrix(x.device, x.dtype))

    @staticmethod
    def backward(ctx, grad):
        return grad @ ctx.module.matrix(grad.device, grad.dtype), None


class FrozenProjection(nn.Module):
    bias = None

    def __init__(self, weight, *, scale=None, rotation=0, relative=None, levels=None,
                 embedding=False, dtype=torch.bfloat16):
        super().__init__()
        self.embedding = embedding
        self.kernels = None
        self.page = None
        self.compute_dtype = dtype
        self.rotation = rotation
        self.out_features, self.in_features = weight.shape
        if relative is not None:
            self.in_features *= 2
        self.register_buffer("weight", weight)
        self.register_buffer("scale", None if scale is None else scale.float().reshape(-1, 1))
        self.register_buffer("relative", relative)
        self.register_buffer("levels", levels)

    def stored_weight(self, device):
        if self.page is None:
            return self.weight.to(device)
        window, layer, offset = self.page
        return window.resolve(layer, offset, self.weight, device)

    def matrix(self, device, dtype):
        weight = self.stored_weight(device)
        if self.scale is None:
            return weight.to(dtype)
        if self.relative is not None:
            # Bound working memory even on very wide Qwen MLPs.
            scale = self.scale.to(device)
            result = torch.empty(self.out_features, self.in_features, device=device, dtype=dtype)
            rows = max(1, 2**23 // self.in_features)
            for start in range(0, self.out_features, rows):
                r = slice(start, start + rows)
                codes = unpack_w4(weight[r], self.relative[r].to(device), self.levels.to(device))
                result[r].copy_(codes.mul_(scale[r]))
            return result
        if weight.dtype == torch.int8:
            # The FP32 scale promotes INT8 multiplication to FP32. Cast once on
            # store, without allocating an entire FP32 projection on every call.
            return torch.mul(weight, self.scale.to(device), out=torch.empty_like(weight, dtype=dtype))
        # FP8 cannot use mixed-dtype multiplication. Keep the FP32 scratch private.
        expanded = weight.to(dtype=torch.float32, copy=True)
        return expanded.mul_(self.scale.to(device)).to(dtype)

    def forward(self, x):
        if self.embedding:
            # Gather only the requested vocabulary rows before dequantization.
            rows = F.embedding(x, self.weight).float()
            scale = self.scale if self.scale.numel() == 1 else F.embedding(x, self.scale)
            return rotate_groups(rows * scale, self.rotation).to(self.compute_dtype)
        rotated = rotate_groups(x, self.rotation)
        if self.kernels is not None and self.training and torch.is_grad_enabled():
            from .cuda_ops import Int8Product

            return Int8Product.apply(rotated, self)
        return _Matmul.apply(rotated, self)
