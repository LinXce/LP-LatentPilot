"""Select a reversible streaming prefix without loading a model or starting CUDA."""

from typing import NamedTuple

from ..models import grouped
from ..models.projection_storage import after_loading
from . import checkpointing
from .cache_speed import DEFAULT_POLICY
from .memory import prefetch_enabled, prefetch_window
from .scheduling import checkpoint_mode, dynamic_offload


class Placement(NamedTuple):
    count: int
    need: int
    window: int
    pinned: int
    staging: bool


def eligible(cfg, plan):
    """Leave fixed placement, manual checkpointing and legacy kernels untouched."""
    runtime = cfg["runtime"]
    return bool(runtime.get("auto_checkpoint") and dynamic_offload(cfg)
                and checkpoint_mode(cfg) == "adaptive" and prefetch_enabled(runtime)
                and runtime.get("adaptive_cache_policy") != "memory"
                and not (plan.get("nvfp4_projections") and not plan.get("nvfp4_window"))
                and runtime.get("ffn_chunk_rows", -1) <= 0)


def uniform(part, runtime):
    """The copy window accepts exactly one weight dtype and no nested scales."""
    if source := part.get("projection_formats"):
        loaded, _, _ = after_loading(source, runtime.get("base_storage", "native"))
        # ConvRot acts on activations. Its packed INT8 storage is identical.
        formats = {label.removesuffix(" ConvRot") for label, count in loaded.items() if count}
        return len(formats) == 1 and not formats.intersection({"W4A8", "W6A8"})
    formats = {item.get("format") for item in part.get("quantization", {}).values()}
    return len(formats) <= 1 and not formats.intersection(grouped.BITS)


def select(cfg, plan, free, host, initial, scale_bytes, cache_bytes, *, fused=False, part=None, cache_value=None):
    """Price resident weights, both copy slots and the largest microbatch together.

    Start with the fewest host blocks that can buy the best activation plan.
    A candidate must improve the actual model's usable cache, not just free bytes.
    The CPU copy remains immutable. The worker may retain a measured hot suffix
    of that prefix without changing the original placement or the checkpoint.
    """
    spec = plan.get("schedule", {})
    for key in tuple(spec):
        if key.startswith("pipeline_"):
            del spec[key]
    runtime = cfg["runtime"]
    if free is None or not host or not eligible(cfg, plan) or not uniform(part or {}, runtime):
        return None
    from ..models.frozen_reuse import staging_preferred

    layers = plan["layer_bytes"]
    floor, required = initial
    if len(layers) < 2 or len(set(layers)) != 1 or staging_preferred():
        return None

    def price(need, window):
        if (not spec.get("eager_requires_fusion") or fused) and checkpointing.decision(
                plan, runtime, free, need, window).get("checkpoint_eager"):
            return True, spec["eager_bytes"]
        return False, cache_bytes(need + window)

    best = None
    score = order = None
    for count in range(floor, len(layers) + 1):
        if count > floor:
            required -= layers[count - 1]
        window, pinned, staging = prefetch_window(plan, count, free, required, host, scale_bytes)
        if count > floor and (not window or staging):
            continue
        candidate = price(required, window)
        value = candidate if not cache_value else (
            candidate[0], cache_value(candidate[1], count) if not candidate[0] else (2,))
        # If the mandatory prefix cannot overlap, allow the first equally
        # useful plan that actually fits both device slots and pinned RAM.
        if (order is None or value > order
                or (floor and value == order and not best.window and window)):
            best = Placement(count, required, window, pinned, staging)
            score, order = candidate, value
        if candidate[0] and (window or not floor):
            break
    if not best or not best.window or best.staging:
        return None
    reference = best.count
    # On balanced automatic placement, try eliminating the resident tail if
    # that will at most double the host working set. Never evict an all-device
    # model for this or charge a second full copy to a staging-only host.
    if (not cache_value and runtime.get("adaptive_cache_policy", DEFAULT_POLICY) == "balanced"
            and not runtime.get("offload_blocks") and reference < len(layers) <= 2 * reference):
        need = best.need - sum(layers[reference:])
        window, pinned, staging = prefetch_window(plan, len(layers), free, need, host, scale_bytes)
        if window and not staging and price(need, window) == score:
            best = Placement(len(layers), need, window, pinned, False)
    estimated = best.need + best.window + score[1]
    spec.update(pipeline_floor=floor, pipeline_reference=reference, pipeline_planned_bytes=estimated,
                pipeline_blocks=best.count, pipeline_window_bytes=best.window,
                pipeline_slack_bytes=max(0, free - estimated))
    return best
