"""Checkpoint the inputs needed by LoRA and LoKr without replaying large frozen GEMMs."""

from contextlib import nullcontext

import torch
from torch.utils.checkpoint import checkpoint

from .attention import retain_joint_attention
from .cuda_ops import PackedGate, _activation, share_input


def _cacheable(layer):
    from ..components.moss_image.lokr_cache import cache_factor
    from ..methods.lokr import LoKrLinear
    from ..methods.lora import LoRALinear

    if type(layer) is LoKrLinear:
        if (layer.mix_plan is None or layer.mix_plan.projection is None or not cache_factor(layer.factor, layer.rank)
                or getattr(layer.base, "gemm_plan", None) is None):
            return False
    elif type(layer) is not LoRALinear or not layer.fused_add or layer.int8_up is None:
        return False
    return (not layer.dropout and not layer.rank_dropout and not layer.module_dropout
            and bool(layer.base.kernels) and layer.compute_dtype != torch.float32)


def eligible(block):
    if not block.kernels or "gate" not in block.kernels or "gate_grad" not in block.kernels:
        return False
    return all(_cacheable(block.proj[key]) for key in ("ffn_up_gate", "ffn_down"))


def can_retain_projections(block):
    return all(_cacheable(block.proj[key]) for key in "qkvo")


def compact_qkv(block, sequence=None):
    """Only an already combined LoRA reduction preserves the accumulation order."""
    from ..kernels.lora_down import _ready, compatible_input
    from .residual import has_hooks

    if block.qkv_plan is None or has_hooks(block) or has_hooks(block.norm1):
        return False
    layers = tuple(block.proj[k] for k in "qkv")
    if sequence is None:
        return all(map(_ready, layers))
    return not sequence.is_inference() and compatible_input(sequence, layers)


def _reduce(block, x, mod, layers):
    # Put the shared LoRA reduction on the norm checkpoint. It needs the
    # normalized input for dW, unlike the three large frozen projections.
    y, seed = block.attention_input(x, mod, True)
    with share_input(y, seed):
        low = block.qkv_plan.qkv(y, layers)
        if low is not None and seed is None and layers[0].down_plan:
            base = layers[0].base
            seed = base.rotation, id(base.kernels), _activation(y, base, base.scale)
    return y, seed, low


def _cached_qkv(block, x, mod, compact):
    # Only explicit QKV packing may change the order of BF16 gradient accumulation.
    if compact:
        layers = tuple(block.proj[k] for k in "qkv")
        y, seed, low = checkpoint(_reduce, block, x, mod, layers, use_reentrant=False, preserve_rng_state=False)
        with share_input(y, seed):
            qkv = (tuple(layer(y, reduced=value) for layer, value in zip(layers, low, strict=True))
                   if low is not None else tuple(layer(y) for layer in layers))
        del low
    else:
        y, seed = checkpoint(block.attention_input, x, mod, True, use_reentrant=False, preserve_rng_state=False)
        qkv = block.project_qkv(y, True, seed)
    return qkv


def _through_attention(block, x, mod, angles, mask):
    y, seed = block.attention_input(x, mod, True)
    qkv = block.project_qkv(y, True, seed)
    return block.attend(*qkv, angles, mask)


def _write_attention(block, x, gain, angles, mask, q, k, v):
    y = block.attend(q, k, v, angles, mask)
    return block.write_projection(block.proj["o"], y, x, gain)


def _attention(block, x, angles, mod, mask, compact=False, keep=(True, True)):
    # Independent boundaries. O alone checkpoints through QKV, QKV alone
    # includes O in the attention checkpoint. Both retain the SDPA output.
    gain = mod.chunk(6, dim=1)[2]
    options = dict(use_reentrant=False, preserve_rng_state=False, context_fn=retain_joint_attention)
    if not keep[0]:
        out = checkpoint(_through_attention, block, x, mod, angles, mask, **options)
    else:
        qkv = _cached_qkv(block, x, mod, compact)
        if not keep[1]:
            return checkpoint(_write_attention, block, x, gain, angles, mask, *qkv, **options)
        out = checkpoint(block.attend, *qkv, angles, mask, **options)
    return block.write_projection(block.proj["o"], out, x, gain)


def _make_tail(block):
    """Keep replay state local to this checkpoint, never on a shared layer."""
    down = block.proj["ffn_down"]
    plan = block.gate_plan
    encoding = getattr(block, "gate_gradient", None)

    def tail(packed):
        nonlocal plan
        fused = plan.apply(packed, block.kernels, down, encoding) if plan else None
        if fused is None:
            y = (PackedGate.apply(packed, block.kernels, encoding) if encoding is not None
                 else PackedGate.apply(packed, block.kernels))
            return y, down.prepare_input(y), None
        y, seed = fused
        if getattr(down, "down_plan", None):
            # The low-rank branch also consumes the codes during recomputation.
            with share_input(y, seed, grouped=False):
                return y, down.prepare_input(y), seed
        # Rebuilding the BF16 adapter inputs does not replay the frozen GEMM.
        # PackedGate saves the same single operand as the fused forward.
        plan = None
        return y, down.prepare_input(y), seed

    return tail


def _head(block, x, angles, mod, mask, cache_gate, retain, tail):
    if not retain:
        x = block.attention_residual(x, angles, mod, mask, True)
    y, gain, seed = block._feed_input(x, mod, True)
    up = block.proj["ffn_up_gate"]
    with share_input(y, seed, grouped=False) if seed else nullcontext():
        if cache_gate:
            return x, gain, y, up.prepare_input(y), seed
        packed = up(y)
    del y, seed
    return x, gain, *tail(packed)


def checkpoint_ffn(block, x, angles, mod, mask, cache_gate, cache_projection=None, compact=False):
    """The outgoing INT8 op needs the input only during forward, not for its dX.

    The adapter input projection that does need it stays inside the checkpoint.
    Return its low-rank result alongside the temporary full input. The latter
    is consumed immediately and is not retained by the fused up projection.
    Both paths reuse SDPA. No dropout or trainable modulation is allowed here.
    """
    # Capture the decision on this graph. A second microbatch may have a
    # different token count and must not affect a pending backward replay.
    retain = block.retain_projections if cache_projection is None else cache_projection
    keep = retain if isinstance(retain, tuple) else (retain, retain)
    retain = any(keep)
    if retain:
        x = _attention(block, x, angles, mod, mask, compact, keep)
    contexts = {} if retain else {"context_fn": retain_joint_attention}
    tail = _make_tail(block)
    x, gain, y, low, seed = checkpoint(
        _head, block, x, angles, mod, mask, cache_gate, retain, tail, use_reentrant=False,
        preserve_rng_state=False, **contexts,
    )
    if cache_gate:
        with share_input(y, seed, grouped=False) if seed else nullcontext():
            packed = block.proj["ffn_up_gate"](y, reduced=low)
        # low may also own the activation codes used by the frozen projection.
        del y, low, seed
        y, low, seed = checkpoint(tail, packed, use_reentrant=False, preserve_rng_state=False)
        del packed
    with share_input(y, seed, grouped=False) if seed else nullcontext():
        return block.write_projection(block.proj["ffn_down"], y, x, gain, reduced=low)
