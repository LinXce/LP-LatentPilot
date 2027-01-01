"""LoHa linear residuals. Bound the work space independently of transformer width."""

import torch
from torch import nn
from torch.nn import functional as F

from ..components.adapters.structured import LOHA_TILE_ELEMENTS as _TILE_ELEMENTS
from ..components.adapters.structured import expand_pairs, loha_shapes
from .branch import compute_dtype, mask_residual


def _pairs(u, v):
    return (u.unsqueeze(-1) * v.unsqueeze(-2)).flatten(-2)


class _TiledHadamard(torch.autograd.Function):
    """Rebuild only a stripe of the two products, including during backward."""

    @staticmethod
    def forward(ctx, x, a, b, c, d):
        ctx.save_for_backward(x, a, b, c, d)
        ctx.rows = max(1, _TILE_ELEMENTS // x.size(-1))
        output = x.new_empty((*x.shape[:-1], a.size(0)))
        for start in range(0, a.size(0), ctx.rows):
            s = slice(start, start + ctx.rows)
            output[..., s] = F.linear(x, (a[s] @ b).mul_(c[s] @ d))
        return output

    @staticmethod
    def backward(ctx, dy):
        x, a, b, c, d = ctx.saved_tensors
        inputs = x.reshape(-1, b.size(1))
        grad = dy.reshape(-1, a.size(0))
        # Accumulate contributions across tiles before rounding to the branch dtype.
        dtype = torch.float32 if x.element_size() < 4 else x.dtype
        dx = torch.zeros_like(inputs, dtype=dtype) if ctx.needs_input_grad[0] else None
        da, dc = torch.empty_like(a), torch.empty_like(c)
        db, dd = torch.zeros_like(b, dtype=dtype), torch.zeros_like(d, dtype=dtype)
        for start in range(0, a.size(0), ctx.rows):
            s = slice(start, start + ctx.rows)
            u, v = a[s] @ b, c[s] @ d
            if dx is not None:
                dx.add_(grad[:, s] @ (u * v))
            dw = grad[:, s].T @ inputs
            du, dv = v.mul_(dw), u.mul_(dw)
            da[s], dc[s] = du @ b.T, dv @ d.T
            db.add_(a[s].T @ du)
            dd.add_(c[s].T @ dv)
        return (None if dx is None else dx.view_as(x).to(x.dtype), da, db.to(b.dtype), dc, dd.to(d.dtype))


def hadamard(x, a, b, c, d):
    # Distribute the Hadamard product over the two rank sums. This path never
    # constructs a full [out, in] matrix and is cheap for small ranks.
    if expand_pairs(b.size(1), a.size(0), a.size(1)):
        return F.linear(F.linear(x, _pairs(b.T, d.T).T), _pairs(a, c))
    return _TiledHadamard.apply(x, a, b, c, d)


class LoHaLinear(nn.Module):
    def __init__(self, base, options, device, *, precision="auto"):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.compute_dtype = compute_dtype(precision)
        self.alpha = options["alpha"]
        self.scale = self.alpha / options["rank"]
        self.dropout = options.get("dropout", 0.)
        self.module_dropout = options.get("module_dropout", 0.)
        shapes = loha_shapes(base.in_features, base.out_features, options)
        self.export_names = {k: k for k in shapes}
        for name, shape in shapes.items():
            value = torch.zeros(shape, device=device, dtype=torch.float32)
            # Zero exactly one factor: the initial residual is zero but its
            # gradient is live. Zeroing both products stalls all four factors.
            if name != "hada_w2_a":
                value.normal_(std=.1 if name.endswith("_a") else 1.)
            self.register_parameter(name, nn.Parameter(value))

    def forward(self, x):
        frozen = self.base(x)
        if self.scale == 0.:
            return frozen
        h = F.dropout(x.to(self.compute_dtype or x.dtype), self.dropout, self.training)
        residual = hadamard(h, *(getattr(self, k).to(h.dtype) for k in self.export_names))
        if self.module_dropout and self.training:
            residual = mask_residual(residual, 0., self.module_dropout)
        return frozen + (residual * self.scale).to(frozen.dtype)
