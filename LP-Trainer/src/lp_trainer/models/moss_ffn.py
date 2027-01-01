"""Checkpoint the inputs needed by LoRA and LoKr without replaying large frozen GEMMs."""

import torch
from torch.utils.checkpoint import checkpoint

from .attention import retain_joint_attention
from .cuda_ops import PackedGate, share_input


def eligible(block):
    from ..methods.lokr import LoKrLinear
    from ..methods.lora import LoRALinear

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


def can_retain_projections(block):
    from ..methods.lora import LoRALinear

    for key in "qkvo":
        layer = block.proj[key]
        if (type(layer) is not LoRALinear or not layer.fused_add or not layer.int8_up
                or layer.dropout or layer.rank_dropout or layer.module_dropout
                or not layer.base.kernels or layer.compute_dtype == torch.float32):
            return False
    return True


def _attention(block, x, angles, mod, mask):
    # Keep the LoRA and frozen edges interleaved in Q/K/V order. Precomputing
    # all three low-rank branches first changes the BF16 gradient sum for y.
    y = checkpoint(block.attention_input, x, mod, True, use_reentrant=False, preserve_rng_state=False)
    with share_input(y):
        qkv = tuple(block.proj[key](y) for key in "qkv")
    out = checkpoint(block.attend, *qkv, angles, mask, use_reentrant=False, preserve_rng_state=False,
                     context_fn=retain_joint_attention)
    return torch.addcmul(x, block.proj["o"](out), mod.chunk(6, dim=1)[2])


def _tail(block, packed):
    activated = PackedGate.apply(packed, block.kernels)
    return activated, block.proj["ffn_down"].prepare_input(activated)


def _head(block, x, angles, mod, mask, cache_gate):
    if not block.retain_projections:
        x = block.attention_residual(x, angles, mod, mask, True)
    y, gain = block._feed_input(x, mod, True)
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
    if block.retain_projections:
        x = _attention(block, x, angles, mod, mask)
    contexts = {} if block.retain_projections else {"context_fn": retain_joint_attention}
    x, gain, y, low = checkpoint(
        _head, block, x, angles, mod, mask, cache_gate, use_reentrant=False,
        preserve_rng_state=False, **contexts,
    )
    if cache_gate:
        packed = block.proj["ffn_up_gate"](y, reduced=low)
        y, low = checkpoint(_tail, block, packed, use_reentrant=False, preserve_rng_state=False)
    return torch.addcmul(x, block.proj["ffn_down"](y, reduced=low), gain)
