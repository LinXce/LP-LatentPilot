"""Anima activation costs shared by preflight and the CUDA worker."""

from .. import checkpointing
from ..adapters.base import uses_dropout
from ..memory import activation_budget
from ..scheduling import MIB as _MIB
from ..scheduling import partial_attention
from .spec import BASE


def _block_bytes(plan):
    # BF16 workspace for three sublayers, MLP, norm, attention, trainable
    # projections and materialized rotated heads, excluding retained SDPA.
    return 32 * plan["microbatch_token_rows"] * 2 * BASE.width


def _attention_bytes(plan):
    # Two attention operations plus their FP32 log normalizers.
    return 2 * plan["microbatch_token_rows"] * (2 * BASE.width + 4 * BASE.heads)


def _retain(plan, cfg, depth, spare):
    """Keep SDPA outputs first, followed by as many whole blocks as affordable."""
    if not cfg["training"]["gradient_checkpointing"] or cfg["runtime"]["activation_offload"]:
        return False, 0, 0
    attention = _attention_bytes(plan)
    budget = activation_budget(cfg["runtime"], spare)
    if budget < attention * depth:
        return False, 0, 0
    reserve = attention * depth
    keep = 0
    if (cfg["components"]["adapter"] == "lora" and not uses_dropout(cfg["lora"])
            and cfg["training"].get("adapter_precision") != "fp32"):
        additional = _block_bytes(plan)
        keep = min(checkpointing.prefix_limit(cfg, depth), (budget - reserve) // additional)
        reserve += additional * keep
    return True, keep, reserve


def _modulation_bytes(cfg, depth, spare):
    if (depth < 1 or not cfg["training"]["gradient_checkpointing"]
            or cfg["runtime"]["activation_offload"]):
        return 0
    # Three branches, each with shift, scale and residual gate, all BF16.
    cost = depth * cfg["training"]["batch_size"] * 3 * 3 * BASE.width * 2
    return cost if cost <= activation_budget(cfg["runtime"], spare) else 0


def _cache_plan(plan, cfg, depth, spare):
    retain, keep, extra = _retain(plan, cfg, depth, spare)
    budget = activation_budget(cfg["runtime"], spare)
    partial = 0
    if not retain:
        unit = _attention_bytes(plan)
        partial = partial_attention(cfg, depth, unit, budget)
        extra = partial * unit
    modulation = _modulation_bytes(cfg, depth - keep, budget - extra + 256 * _MIB)
    return retain, keep, partial, modulation, extra + modulation
