"""Common per-bucket memory estimates and single-device placement, without importing torch."""


def estimate_flow(cfg, samples, trainable, tokens, stride, dim, depth, layer_bytes, fixed, scratch):
    """Budget per-bucket activations, caches, trainable tensors, gradients and optimizer."""
    from collections import Counter

    args, runtime = cfg["training"], cfg["runtime"]
    element = 2 if args["precision"] == "bf16" else 4
    from ..plan import buckets, uses_tokens
    if uses_tokens(args):
        groups = buckets(args, samples)
        rows = max(g.longest * min(g.kept, g.size) for g in groups)
        rows = max(rows, max((s["image_tokens"] + s["budget_text"] for s in samples
                              if s.get("validation")), default=0))
        tokens = max(s["budget_text"] for s in samples)
    else:
        counts = Counter()
        for sample in samples:
            if not sample.get("validation"):
                counts[tuple(sample["bucket"])] += sample["repeats"]
        for sample in samples:
            if sample.get("validation"):
                bucket = tuple(sample["bucket"])
                counts[bucket] = max(1, counts[bucket])
        rows = max((w // stride * (h // stride) + (tokens or 0)) * min(n, args["batch_size"])
                   for (w, h), n in counts.items())
    sequence = rows * dim * element
    saved = sequence * depth if args["gradient_checkpointing"] else 0
    paged = runtime["activation_offload"] and runtime["device"] == "cuda"
    host_activations = saved if paged else 0
    # Non-checkpointed blocks retain multiple activations for backward. Attention
    # backends and temporary allocator workspaces can change the true peak.
    activations = saved - host_activations if args["gradient_checkpointing"] else 12 * sequence * depth
    weight = 4 * (trainable or 0)
    optimizer = weight * (2 if args["optimizer"] == "adamw" else 1)
    ema = weight if args["ema_window"] else 0
    train = 2 * weight + optimizer + (ema if args["ema_device"] == "device" else 0)
    scratch = max(512 * 2**20, 16 * sequence, scratch)
    reserve = max(int(runtime["train_reserve_gib"] * 2**30), train + activations + scratch)
    minimum = runtime["offload_blocks"]
    resident = fixed + sum(layer_bytes[minimum:])
    return {
        "trainable": trainable, "max_text_tokens": tokens,
        "microbatch_token_rows": rows, "trainable_bytes": weight, "optimizer_bytes": optimizer,
        "ema_bytes": ema, "checkpoint_host_bytes": host_activations,
        "activation_device_bytes": activations, "training_device_bytes": train,
        "fixed_bytes": fixed, "layer_bytes": layer_bytes,
        "resident_model_bytes": resident, "reserve_bytes": reserve,
        "estimated_device_bytes": resident + reserve,
    }


def activation_budget(runtime, spare):
    """Budget optional recomputation caches after placement and its safety margin."""
    limit = runtime.get("activation_cache_mib", -1)
    available = max(0, spare - 256 * 2**20)
    return available if limit < 0 else min(available, limit * 2**20)


def place(plan, runtime, free):
    """Choose only additional leading blocks, never reduce a user's explicit offload."""
    count = runtime["offload_blocks"]
    layers = plan["layer_bytes"]
    need = plan["estimated_device_bytes"]
    if runtime["auto_offload"] and free is not None:
        while need > free and count < len(layers):
            need -= layers[count]
            count += 1
    return count, need


def prefetch_window(plan, count, free, need, host, scale_bytes):
    """Keep at most two GPU layers ready. Prefer a bounded host staging pair over no overlap."""
    if count < 2 or free is None:
        return 0, 0, False
    layers = plan["layer_bytes"][:count]
    window = 2 * max(layers)
    device = window + count * scale_bytes
    available = host - plan["checkpoint_host_bytes"] - 2 * 2**30
    if available < window or free - need < device + 256 * 2**20:
        return 0, 0, False
    pinned = sum(layers)
    staging = available < 2 * pinned
    return device, window if staging else pinned, staging
