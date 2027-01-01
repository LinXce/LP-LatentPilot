"""Butterfly OFT on linear output channels, with a frozen, potentially packed base."""

import torch
from torch import nn

from ..components.adapters.structured import OFT, butterfly_shape, matrix_shape
from .branch import compute_dtype


def rotation_delta(blocks, constraint):
    # R - I = (I - Q)^-1 (2 Q). Keep the solve in at least FP32, especially
    # near identity. I - Q is nonsingular for every real skew-symmetric Q.
    work = blocks if blocks.dtype == torch.float64 else blocks.float()
    skew = work - work.transpose(-2, -1)
    if constraint:
        norm = torch.linalg.vector_norm(skew) + 1e-8
        skew = skew * (constraint / norm).clamp_max(1.)
    identity = torch.eye(work.size(-1), device=work.device, dtype=work.dtype)
    return torch.linalg.solve_ex(identity - skew, skew * 2., check_errors=False).result


def _stage(x, matrix, stride):
    # Scatter channels into pairs separated by this stage's butterfly stride.
    # Apply small blocks in parallel, then undo the channel permutation.
    count, width, _ = matrix.shape
    channels = x.size(-1)
    regroup = x.reshape(-1, channels // (2 * stride), 2, stride).transpose(2, 3)
    vectors = regroup.reshape(-1, count, width)
    moved = torch.bmm(vectors.transpose(0, 1), matrix.transpose(1, 2)).transpose(0, 1)
    return moved.reshape(regroup.shape).transpose(2, 3).reshape_as(x)


def rotate_output(base, frozen, matrices, strength, dtype):
    if strength == 0.:
        return frozen
    # A bias belongs to the base projection, outside R @ W. Match the local
    # Comfy weight merger's per-stage interpolation and final delta strength.
    signal = frozen if base.bias is None else frozen - base.bias.to(frozen)
    source = signal.to(dtype)
    out = source
    for i, matrix in enumerate(matrices.to(dtype).unbind()):
        delta = _stage(out, matrix, (matrix.size(-1) // 2) << i)
        out = torch.add(out, delta, alpha=strength)
    # Training uses strength 1. With no bias or cast, the stage output already
    # equals the requested projection, including its input gradient.
    if strength == 1. and base.bias is None and dtype == frozen.dtype:
        return out
    delta = out - source
    return frozen + (delta if strength == 1. else delta * strength).to(frozen.dtype)


class BOFTLinear(nn.Module):
    export_names = {OFT: OFT}

    def __init__(self, base, options, device, *, precision="auto"):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.compute_dtype = compute_dtype(precision)
        self.alpha = options["constraint"]
        self.scale = 1.
        shape = butterfly_shape(base.out_features, options["block_size"], options["stages"])
        self.export_shapes = {OFT: shape}
        self.oft_blocks = nn.Parameter(torch.zeros(matrix_shape(shape), dtype=torch.float32, device=device))

    def forward(self, x):
        frozen = self.base(x)
        if self.scale == 0.:
            return frozen
        blocks = self.oft_blocks.view(self.export_shapes[OFT])
        matrices = rotation_delta(blocks, self.alpha)
        return rotate_output(self.base, frozen, matrices, self.scale, self.compute_dtype or frozen.dtype)
