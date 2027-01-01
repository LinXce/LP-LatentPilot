"""CPU W6A8 writer. Minimize error on the actual, rounded integer grid."""

from functools import lru_cache

import torch

from ..files import UserError
from .grouped import COPY_GROUP as GROUP, COPY_ROTATION as ROTATION
from .quant import rotate_groups


@lru_cache(maxsize=1)
def _nearest():
    # Every decoded level is an integer. Its nearest-neighbor regions can
    # only change at half integers. One representative per half-unit cell
    # therefore suffices, including at ties where either answer is optimal.
    steps = torch.arange(127, dtype=torch.uint8, device="cpu").view(torch.float8_e4m3fn)
    levels = torch.arange(-32, 32, dtype=torch.float32, device="cpu")
    table = (steps.float()[:, None] * levels).round_().clamp_(-127, 127)
    centers = (torch.arange(512, dtype=torch.float32, device="cpu") - 255.5) * .5
    ix = (table[:, None, :] - centers[None, :, None]).abs_().argmin(-1)
    return ix.byte().flatten(), table.gather(1, ix).flatten()


def _group_codes(values):
    """Try the rounded step, its neighbors and one more step to avoid clipping."""
    groups = values.reshape(values.size(0), -1, GROUP)
    approx = groups.abs().amax(-1, keepdim=True).div_(31.).clamp_min_(1/512)
    # Positive E4M3 encodings are ordered. A peak of 127 gives 4.097 at
    # most, so the two larger candidate bytes always represent finite steps.
    start = approx.to(torch.float8_e4m3fn).view(torch.uint8)
    codes, restored = _nearest()
    cell = groups.mul(2).floor_().int().add_(256)
    best = start
    error = None
    for delta in (0, -1, 1, 2):
        candidate = (start + delta).clamp_min_(1)
        trial = restored[cell + candidate.int()*512].sub_(groups).square_().sum(-1, keepdim=True)
        if error is None:
            error = trial
        else:
            best = torch.where(trial < error, candidate, best)
            error = torch.minimum(error, trial)
    selected = codes[cell + best.int()*512].flatten(1)
    return selected, best.squeeze(-1).view(torch.float8_e4m3fn)


def _pack(codes):
    # The two bit planes are adjacent within each row, not interleaved.
    a, b, c, d = codes.view(codes.size(0), -1, 4).unbind(-1)
    high = (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6)
    low = (codes[:, ::2] & 15) | (codes[:, 1::2] << 4)
    return torch.cat((low, high), 1).view(torch.int8)


def encode(values, name):
    if values.ndim != 2 or not values.size(1) or values.size(1) % ROTATION or values.device.type != "cpu":
        raise UserError(f"W6A8 需要在 CPU 按 256 列分组量化 {name}")
    rotated = rotate_groups(values.float(), ROTATION)
    scale = rotated.abs().amax(1, keepdim=True).clamp_min_(1.e-30).div_(127.)
    if not torch.isfinite(scale).all():
        raise UserError(f"底模投影含非有限数值或旋转溢出 {name}")
    codes, groups = _group_codes(rotated.div_(scale).clamp_(-127, 127))
    return _pack(codes), groups, scale
