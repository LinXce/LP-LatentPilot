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


# Only dispatch inside attention. Avoid traversing every transfer, projection
# and pointwise operation in the surrounding checkpoint.
_joint = ContextVar("lp_joint_attention", default=None)
_extension = ContextVar("lp_extension_attention", default=None)


def extension_cache():
    """One slot per checkpointed call for kernels invisible to ATen dispatch."""
    return _extension.get()


@contextmanager
def _scope(mode, slot, reading):
    token = _extension.set((slot, reading))
    try:
        with mode:
            yield
    finally:
        _extension.reset(token)


@contextmanager
def _bind(modes):
    token = _joint.set(iter(modes))
    try:
        yield
    finally:
        _joint.reset(token)


def retain_joint_attention(calls=1):
    # A replay mode may reset its operation counters on __enter__. Give each
    # call its own pair, including Anima's distinct self and cross attention.
    record, replay = zip(*(retain_attention() for _ in range(calls)), strict=True)
    slots = [{} for _ in range(calls)]
    return (_bind([_scope(mode, slot, False) for mode, slot in zip(record, slots, strict=True)]),
            _bind([_scope(mode, slot, True) for mode, slot in zip(replay, slots, strict=True)]))


def joint_scope():
    modes = _joint.get()
    if modes is None:
        return nullcontext()
    mode = next(modes, None)
    if mode is None:
        raise RuntimeError("Too many attention calls in a checkpoint")
    return mode
