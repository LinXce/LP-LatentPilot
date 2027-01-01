"""Output-channel DoRA with a detached direction norm (Liu et al., ICML 2024, eq. 5).

Store one scalar per output, never a merged trainable projection. The base may
be quantized and paged. Orthogonal input rotations preserve its row norms.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..models.quant import FrozenProjection, unpack_w4
from .branch import mask_residual
from .lora import LoRALinear


@torch.no_grad()
def squared_rows(base, device):
    """Read frozen storage once at attachment, in bounded slices even on the host."""
    result = torch.empty((base.out_features, 1), dtype=torch.float32, device=device)
    rows = max(1, 2**20 // base.in_features)
    compact = isinstance(base, FrozenProjection)
    scale = base.scale.to(device) if compact and base.scale is not None else None
    levels = base.levels.to(device) if compact and base.relative is not None else None
    for start in range(0, base.out_features, rows):
        r = slice(start, start + rows)
        values = base.weight[r].to(device)
        if levels is not None:
            values = unpack_w4(values, base.relative[r].to(device), levels)
        values = values.float()
        if scale is not None:
            values = values * (scale if scale.numel() == 1 else scale[r])
        result[r] = values.square().sum(1, keepdim=True)
        del values
    return result


def safe_norm(squared):
    return squared.clamp_min(1e-24).sqrt()


def comfy_norm(squared):
    # The local ComfyUI output-axis loader divides by ||W|| + eps,
    # whereas standard DoRA divides by ||W+sBA||. Match its FP32 merge.
    return squared.sqrt() + torch.finfo(torch.float32).eps


@torch.no_grad()
def export_magnitudes(targets, ema=None):
    """Transform only the exported magnitude. Never modify a parameter or its EMA."""
    result = {}
    for key, layer in targets.items():
        if ema is None:
            norm = layer.direction()
            value = layer.magnitude
        else:
            device = layer.down.device
            norm = direction_norm(layer.base, layer.squared, ema[key+".down"].to(device),
                                  ema[key+".up"].to(device), layer.multiplier)
            value = ema[key+".magnitude"].to(device)
        result[key+".magnitude"] = (value * (comfy_norm(layer.squared) / norm)).cpu()
    return result


@torch.no_grad()
def import_magnitudes(targets, source):
    """Invert the base-normalized representation using the actual loaded matrices."""
    for key, layer in targets.items():
        device = layer.down.device
        norm = direction_norm(layer.base, layer.squared, source[key+".down"].to(device),
                              source[key+".up"].to(device), layer.multiplier)
        source[key+".magnitude"] = source[key+".magnitude"].to(device) * (norm / comfy_norm(layer.squared))


@torch.no_grad()
def direction_norm(base, squared, down, up, scale):
    # ||W+sBA||² per row = ||W||² + 2s <W Aᵀ,B> + s² <B (AAᵀ),B>.
    # Keep the small products in FP32 and let the frozen projection do its
    # usual rotation/decoding. A bias is never part of the learned direction.
    with torch.autocast(device_type=down.device.type, enabled=False):
        a, b = down.float(), up.float()
        if isinstance(base, FrozenProjection):
            projected = base(a.to(base.compute_dtype))
        else:
            projected = F.linear(a.to(base.weight.dtype), base.weight)
        cross = (projected.T.float() * b).sum(1, keepdim=True)
        delta = ((b @ (a @ a.T)) * b).sum(1, keepdim=True)
        return safe_norm(squared + cross.mul_(2 * scale) + delta.mul_(scale * scale))


def apply_direction(base, frozen, low_rank, gain, scale, strength, mask=None):
    # Express the update relative to the live base. This keeps small magnitude
    # changes when gain is close to one and the activation is BF16.
    signal = frozen if base.bias is None else frozen - base.bias.to(frozen.dtype)
    gain = gain.flatten()
    residual = torch.addcmul(signal * (gain - 1.).to(frozen.dtype),
                            low_rank.to(frozen.dtype), (gain * scale).to(frozen.dtype))
    if mask is not None:
        residual = residual * mask
    return torch.add(frozen, residual, alpha=strength)


class DoRALinear(LoRALinear):
    export_names = {**LoRALinear.export_names, "magnitude": "dora_scale"}

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.register_buffer("squared", squared_rows(self.base, self.down.device), persistent=False)
        self.magnitude = nn.Parameter(safe_norm(self.squared))
        self.multiplier = self.scale
        self.norm_key = self.norm = None

    def direction(self):
        # Non-reentrant checkpoint replay, accumulation, and both slider signs
        # see the same matrices. No saved autograd tensor crosses updates.
        if torch.is_inference(self.down) or torch.is_inference(self.up):
            return direction_norm(self.base, self.squared, self.down, self.up, self.multiplier)
        key = (self.down._version, self.up._version, torch.is_inference_mode_enabled())
        if key != self.norm_key:
            self.norm = direction_norm(self.base, self.squared, self.down, self.up, self.multiplier)
            self.norm_key = key
        return self.norm

    def forward(self, x, *, reduced=None):
        frozen = self.base(x)
        if self.scale == 0.:
            return frozen
        # Ordinary LoRA input-gradient and up-projection fusions do not
        # implement the separate magnitude gradient.
        dtype = self.compute_dtype or x.dtype
        low = F.linear(F.dropout(x.to(dtype), self.dropout, self.training), self.down.to(dtype))
        if self.training and self.rank_dropout:
            low = mask_residual(low, self.rank_dropout, 0.)
        mask = None
        if self.training and self.module_dropout:
            mask = frozen.new_empty(()).bernoulli_(1. - self.module_dropout)
        return apply_direction(self.base, frozen, F.linear(low, self.up.to(dtype)),
                               self.magnitude / self.direction(), self.multiplier,
                               self.scale / self.multiplier, mask)
