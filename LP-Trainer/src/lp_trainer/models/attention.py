"""Shared split-half rotary positions and selective attention checkpointing."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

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


# One attention call per MOSS residual. Install the selective dispatch mode
# only around SDPA. Otherwise it visits every LoRA, transfer and pointwise op
# in both passes and records thousands of unused entries per update.
_joint = ContextVar("lp_joint_attention", default=None)


@contextmanager
def _bind(mode):
    token = _joint.set(mode)
    try:
        yield
    finally:
        _joint.reset(token)


def retain_joint_attention():
    record, replay = retain_attention()
    return _bind(record), _bind(replay)


def joint_scope():
    return _joint.get() or nullcontext()
