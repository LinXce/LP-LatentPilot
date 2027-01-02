"""Alternative MOSS residual arithmetic. Projections stay in the original model basis."""
from dataclasses import dataclass

import torch

from .int8_ops import rotate_groups


@dataclass(frozen=True)
class ResidualPath:
    fp32: bool
    group: int

    def enter(self, x):
        return rotate_groups(x.float() if self.fp32 else x, self.group)

    def leave(self, x):
        # The normalized base-four Hadamard matrix is symmetric and involutory.
        return rotate_groups(x, self.group)

    def add(self, residual, delta, gain):
        if self.fp32:
            delta, gain = delta.float(), gain.float()
        # Per-channel modulation is diagonal only in the original basis.
        return residual + rotate_groups(delta * gain, self.group)

    def normalized(self, norm, x):
        plain = self.leave(x)
        if self.fp32:
            inv = torch.rsqrt(plain.square().mean(dim=-1, keepdim=True) + 1e-6)
            return ((plain * inv) * norm.weight).to(norm.weight.dtype)
        return norm(plain)


def configure(model, runtime):
    fp32 = runtime.get("moss_fp32_residual", False)
    rotated = runtime.get("moss_residual_rotation", False)
    if not (fp32 or rotated):
        return
    width = model.video_embedder.out_features
    group = next(size for size in (256, 64, 16, 4) if width % size == 0) if rotated else 0
    path = model.residual_path = ResidualPath(fp32, group)
    for block in model.layers:
        block.residual_path = path
