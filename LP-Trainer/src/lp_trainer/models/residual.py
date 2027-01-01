"""Checkpoint only up to a frozen FFN output, keeping the original residual math."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .quant import FrozenProjection


def has_hooks(module):
    return bool(module._forward_hooks or module._forward_pre_hooks or
                module._backward_hooks or module._backward_pre_hooks)


def _can_defer(layer, x):
    # An adapter would save its full-width input for the parameter gradient.
    # A resident frozen Linear only needs a reference to an existing weight.
    # FrozenProjection reloads its weight on demand when computing dX.
    if type(layer) is nn.Linear:
        if (layer.bias is not None or layer.weight.requires_grad or layer.weight.device != x.device
                or layer.weight.dtype != x.dtype):
            return False
    elif type(layer) is not FrozenProjection or layer.embedding or layer.low_vram:
        return False
    return not has_hooks(layer)


def checkpoint_residual(block, x, *args, down, addcmul, **options):
    """Keep the FFN projection and residual outside replay when no dW is needed.

    The wide temporary dies as soon as the forward projection consumes it.
    Keeping the finish in a helper also prevents a loop variable from extending
    its lifetime into the next block. Use the usual path when offloading inputs.
    """
    if not _can_defer(down, x) or (isinstance(block, nn.Module) and has_hooks(block)):
        return checkpoint(block, x, *args, use_reentrant=False, **options)
    residual, gain, hidden = checkpoint(block, x, *args, defer_down=True, use_reentrant=False, **options)
    projected = down(hidden)
    return torch.addcmul(residual, projected, gain) if addcmul else residual + gain * projected
