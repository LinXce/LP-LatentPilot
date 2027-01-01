"""CPU encoder for aligned, high-nibble-first NVFP4 frozen projections.

See https://github.com/Comfy-Org/comfy-quants/blob/main/docs/formats/nvfp4.md
for the interchange format. Only weight values enter this module.
"""
import math

import torch
from torch.nn import functional as F

from ..files import UserError
from .nvfp4_storage import _pairs, swizzle as swizzle


def global_scale(blocks, name):
    """Use one FP32 peak across all rows of a matrix, including fused QKV."""
    peak = 0.
    for values in blocks:
        # Avoid a second matrix-sized allocation for absolute values.
        lo, hi = torch.aminmax(values)
        lo, hi = lo.item(), hi.item()
        if not math.isfinite(lo) or not math.isfinite(hi):
            raise UserError(f"底模投影含非有限数值 {name}")
        peak = max(peak, abs(lo), abs(hi))
    factor = torch.tensor(peak, dtype=torch.float32).div_(448 * 6)
    if peak and not factor.item():
        raise UserError(f"NVFP4 全局比例太小，超出 FP32 表示范围 {name}")
    # The accelerated and portable BF16 readers both dequantize in BF16.
    # Guard exponent overflow before the first output byte of this projection.
    if not torch.isfinite(factor.bfloat16() * 448 * 6):
        raise UserError(f"NVFP4 底模投影超出 BF16 表示范围 {name}")
    return factor


def nibbles(normalized):
    """Signed E2M1 indices, nearest even, for finite FP32 values clipped to [-6, 6]."""
    x = normalized.abs()
    # The grid spacing doubles at 2 and 4. The minimum of the three
    # monotonically rounded ramps selects the proper segment. Add offsets
    # *after* rounding so numbers immediately adjacent to ties stay distinct.
    code = (x * 2).round_()
    torch.minimum(code, x.round().add_(2), out=code)
    torch.minimum(code, x.mul_(.5).round_().add_(4), out=code)
    return code.byte().bitwise_or_(normalized.signbit().byte().bitwise_left_shift_(3))


def encode(values, factor):
    """Return packed weight bytes and logical (unblocked) FP8 group scales."""
    rows, cols = values.shape
    groups = values.float().view(rows, cols // 16, 16)
    if not factor.item():
        return (torch.zeros((rows, cols // 2), dtype=torch.uint8),
                torch.zeros((rows, cols // 16), dtype=torch.float8_e4m3fn))
    scales = groups.abs().amax(-1).div_(6).div_(factor).clamp_max_(448).to(torch.float8_e4m3fn)
    # Use the actual rounded scales for the codes. A zero or underflowed
    # group represents zero even when there is a much larger outlier elsewhere.
    total = scales.float().mul_(factor)
    total.masked_fill_(total == 0, math.inf)
    normalized = (groups / total.unsqueeze(-1)).clamp_(-6, 6)
    code = nibbles(normalized).view(rows, cols)
    return (code[:, 0::2] << 4).bitwise_or_(code[:, 1::2]), scales


def diagnostic(codes, scales, factor):
    rows = codes.size(0)
    pairs = _pairs(codes.device, torch.float32)
    values = F.embedding(codes.int(), pairs).view(rows, -1, 16)
    return values.mul_((scales.float() * factor).unsqueeze(-1)).flatten(1)
