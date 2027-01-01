"""Checkpoint the inputs needed by LoRA and LoKr without replaying large frozen GEMMs."""

import torch
from torch.utils.checkpoint import checkpoint

from .attention import retain_joint_attention
from .cuda_ops import PackedGate


def eligible(block):
    from ..methods.lora import LoRALinear
    from ..methods.lokr import LoKrLinear

    if not block.kernels or "gate" not in block.kernels or "gate_grad" not in block.kernels:
        return False
    for key in ("ffn_up_gate", "ffn_down"):
        layer = block.proj[key]
        if type(layer) is LoKrLinear:
            if (layer.mix_plan is None or layer.factor != 8 or layer.rank not in (16, 32, 64)
                    or getattr(layer.base, "gemm_plan", None) is None):
                return False
        elif type(layer) is not LoRALinear or not layer.fused_add or layer.int8_up is None:
            return False
        if layer.dropout or not layer.base.kernels:
            return False
    return True


def _tail(block, packed):
    activated = PackedGate.apply(packed, block.kernels)
    return activated, block.proj["ffn_down"].prepare_input(activated)


def _head(block, x, angles, mod, mask, cache_gate):
    x, y, gain = block.feed_input(x, angles, mod, mask, True)
    up = block.proj["ffn_up_gate"]
    if cache_gate:
        return x, gain, y, up.prepare_input(y)
    return x, gain, *_tail(block, up(y))


def checkpoint_ffn(block, x, angles, mod, mask, cache_gate):
    """The outgoing INT8 op needs the input only during forward, not for its dX.

    The adapter input projection that does need it stays inside the checkpoint.
    Return its low-rank result alongside the temporary full input. The latter
    is consumed immediately and is not retained by the fused up projection.
    Both paths reuse SDPA. No dropout or trainable modulation is allowed here.
    """
    x, gain, y, low = checkpoint(
        _head, block, x, angles, mod, mask, cache_gate, use_reentrant=False,
        preserve_rng_state=False, context_fn=retain_joint_attention,
    )
    if cache_gate:
        packed = block.proj["ffn_up_gate"](y, reduced=low)
        y, low = checkpoint(_tail, block, packed, use_reentrant=False, preserve_rng_state=False)
    return torch.addcmul(x, block.proj["ffn_down"](y, reduced=low), gain)
