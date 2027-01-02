"""Byte estimates for the train-time partition, excluding cached text projection weights."""

import math

from ...models import grouped
from ...models.nvfp4_headers import note_layout, packed_bytes, table_bytes
from ...models.projection_storage import COMPRESSED_STORAGE, DENSE_STORAGE, nf4_bytes
from ..memory import activation_budget, estimate_flow, place, prefetch_enabled, prefetch_window
from . import POLICY
from .spec import DEPTH, FFN, WIDTH, dimensions, dit_key, dit_shapes, projection, stage_conditioning


def estimate(cfg, part, samples, trainable, tokens, stride, *, optimizer_bytes=None):
    element = 2 if cfg["training"]["precision"] == "bf16" else 4
    storage = cfg["runtime"]["base_storage"]
    quantized = {dit_key(name): item for name, item in part.get("quantization", {}).items()}
    packed = 0
    shapes = dit_shapes()
    layers = []
    for layer in range(DEPTH):
        total = 0
        for name, (cols, rows) in dimensions().items():
            key = projection(layer, name) + ".weight"
            del shapes[key]
            # Count one FP32 scale per channel, conservative for per-tensor FP8.
            entry = quantized.get(key, {})
            if entry.get("format") in grouped.BITS:
                total += grouped.weight_bytes(entry)
            elif entry.get("format", storage) == "nf4":
                total += nf4_bytes(rows, cols)
            elif entry.get("format", storage) == "nvfp4":
                total += packed_bytes(rows, cols)
                packed += 1
            elif key in quantized or storage in COMPRESSED_STORAGE:
                total += cols * rows + 4 * rows
            else:
                total += cols * rows * (2 if storage in DENSE_STORAGE else element)
        layers.append(total)
    fixed = sum(math.prod(size) * (4 if ".norm" in name else element)
                for name, size in shapes.items() if not name.startswith(("text_fusion.", "txt_in.")))
    fixed += table_bytes(packed, cfg["runtime"])
    scratch = WIDTH * FFN * (4 + element)
    parked = 0
    if cfg["runtime"].get("low_vram"):
        parked = sum(math.prod(s) for key, s in shapes.items() if stage_conditioning(key)) * element
        scratch = max(scratch, 6 * WIDTH * WIDTH * element)
    # Leave room for a non-fused joint attention block even when fast blocks are eligible.
    plan = estimate_flow(cfg, samples, trainable, tokens, stride, WIDTH, DEPTH, layers, fixed - parked, scratch,
                         optimizer_bytes=optimizer_bytes, eager_per_row=40 * WIDTH * element, policy=POLICY)
    if parked:
        plan["conditioning_host_bytes"] = parked
        if cfg["runtime"]["compute_mode"] != "deterministic" and cfg["runtime"].get("kernel_mode") != "legacy":
            plan["checkpoint_host_bytes"] *= 2
    note_layout(plan, packed, DEPTH * len(dimensions()), cfg["runtime"])
    return plan


def retention(plan, cfg, first, spare):
    """Retain SDPA outputs for a prefix, never unfreeze or page extra weights."""
    runtime = cfg["runtime"]
    if (runtime["compute_mode"] == "deterministic" or runtime["activation_offload"]
            or not cfg["training"]["gradient_checkpointing"]):
        return 0, 0
    # BF16 output plus one FP32 log-normalizer for each 128-channel head.
    per_block = plan["microbatch_token_rows"] * (2 * WIDTH + 4 * (WIDTH // 128))
    blocks = min(DEPTH - first, activation_budget(runtime, spare) // per_block)
    return blocks, per_block * blocks


def prefetch_scales():
    return 4 * sum(rows for _, rows in dimensions().values())


def placement(plan, runtime, free, host, *, initial=None):
    """Honor explicit offload. Optional double buffering must fit on both sides of PCIe."""
    base, need = initial if initial is not None else place(plan, runtime, free)
    fallback = base, need, 0, 0, False
    if base < 2 or free is None or not prefetch_enabled(runtime):
        return fallback
    layers = plan["layer_bytes"]
    scale_bytes = prefetch_scales()
    # Preserve the initial offload decision for packed weights. Don't evict
    # another layer just to make room for a speculative copy.
    maximum = len(layers) if runtime["auto_offload"] and not plan.get("nvfp4_projections") else base
    for count in range(base, maximum + 1):
        required = need - sum(layers[base:count])
        budget, pinned, staging = prefetch_window(plan, count, free, required, host, scale_bytes)
        if budget:
            return count, required, budget, pinned, staging
    return fallback
