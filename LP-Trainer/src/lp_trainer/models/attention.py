"""Shared split-half rotary positions and selective attention checkpointing."""

import torch
from torch.utils.checkpoint import create_selective_checkpoint_contexts


def rotate(x, angles):
    cos, sin = angles
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def retain_attention():
    # Save only SDPA outputs and their normalizers. All other intermediates
    # are rematerialized by non-reentrant checkpointing as usual.
    return create_selective_checkpoint_contexts([
        torch.ops.aten._scaled_dot_product_cudnn_attention.default,
        torch.ops.aten._scaled_dot_product_flash_attention.default,
    ])
