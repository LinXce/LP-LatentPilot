"""Common per-bucket memory estimates and single-device placement, without importing torch."""

from collections import Counter
from math import prod

from ..optimizer_spec import buffer_bytes, muon_blocks
from . import checkpointing
from .adapters.structured import working_set
from .projection_policy import first_adapted
from .scheduling import checkpoint_mode, schedule

UPDATE_BATCH_BYTES = 8 * 2**20


def device_budget(runtime):
    """A planning hint only. Never modify the CUDA allocator or reserve a device."""
    if runtime.get("device") == "cpu" or runtime.get("low_vram"):
        return 0
    return int(runtime.get("vram_budget_gib", 0) * 2**30)


def device_space(device, runtime):
    """Return physical free bytes and the amount still available to this stage."""
    if device.type != "cuda":
        return None, None
    import torch

    free = torch.cuda.mem_get_info(device)[0]
    reserved = torch.cuda.memory_reserved(device) if device_budget(runtime) else 0
    return free, planning_space(runtime, free, reserved)


def planning_space(runtime, free, reserved=0):
    """Use the same physical limit for a driver-only preview and a live worker."""
    budget = device_budget(runtime)
    if not budget:
        return free
    # A larger preset may be opened on a smaller or busy GPU. Leave the
    # desktop some headroom even if the driver reports more than it can keep
    # resident. Existing allocations (e.g. text fusion) also count once.
    headroom = min(free // 10, 1536 * 2**20)
    return min(free - headroom, max(0, budget - reserved))


def prefetch_enabled(runtime):
    """The preflight and the three workers must honor the same operator policy."""
    from ..kernels.registry import allows

    return not runtime.get("low_vram") and allows({"runtime": runtime}, "weight_prefetch")


def preview_schedule(cfg, plan, card, *, host=None, model=None, part=None):
    """Use a detached schedule. Never bind volatile free memory into run identity."""
    from .pipeline_plan import eligible

    runtime = cfg["runtime"]
    result = dict(plan["schedule"], checkpoint=checkpoint_mode(cfg))
    available = device_budget(runtime) or None
    if card and runtime.get("device") == "cuda":
        available = planning_space(runtime, card["free_mib"] * 2**20)
        result.update(device=card["name"], available_bytes=available)
    need = ring = 0
    if available is not None or not result["automatic"]:
        count, need = place(plan, runtime, available)
        choice = None
        if model and part and available and host and eligible(cfg, plan):
            choice = model.pipeline_placement(cfg, part, dict(plan, schedule=result),
                                              available, host, (count, need), card=card)
        if choice:
            count, need, ring, pinned, staging = choice
            result.update(prefetch_host_bytes=pinned, prefetch_staging=staging)
        result.update(planned_blocks=count, planned_bytes=need)
        if not choice and prefetch_enabled(runtime):
            ring, pinned, staging = prefetch_window(plan, count, available, need, host, 0)
            if host is not None and count >= 2:
                if ring:
                    result.update(prefetch_host_bytes=pinned, prefetch_staging=staging)
                elif prefetch_window(plan, count, available, need, None, 0)[0]:
                    result.update(prefetch_host_limited=True)
        if available is not None:
            result["shortfall_bytes"] = max(0, need - available)
    result.update(checkpointing.decision(plan, runtime, available, need, ring))
    return result


def muon_batch_limit(elements):
    """MatrixMuon pages and stacks only equal shapes, never splitting a matrix."""
    return max(1, UPDATE_BATCH_BYTES // (4 * elements))


def budget_updates(plan, largest, kind, *, shapes=(), options=None):
    """Limit gradient and optimizer staging to one update batch.

    A single large tensor cannot be split across two optimizer calls. Include
    it in full, even if it is larger than the ordinary batch (e.g. full LoKr).
    Backward and optimizer workspaces are used at different times.
    """
    weight = plan["trainable_bytes"]
    group = min(weight, max(UPDATE_BATCH_BYTES, largest))
    # A mixture of small FP32 and large U8 matrices cannot be budgeted by
    # rounding an average number of FP32 buffers down to an integer.
    staged = min(plan["optimizer_bytes"], buffer_bytes(kind, group // 4, options=options))
    if kind == "muon" and shapes and (options or {}).get("muon_momentum_precision") == "int8":
        # Different LR groups can only reduce these upper bounds. Each
        # matrix needs its own tail scale, including in a batched update.
        group = staged = 0
        for shape, count in Counter(shapes).items():
            n = prod(shape)
            batch = min(count, muon_batch_limit(n)) if options.get("muon_batch", True) else 1
            group = max(group, batch * 4 * n)
            staged = max(staged, batch * (n + 4 * muon_blocks(n)))
    live = plan["persistent_training_bytes"] + group + staged
    # Allow for stacked matrices and intermediate orthogonalization in Muon.
    backward = plan["persistent_training_bytes"] + plan["backward_workspace_bytes"]
    reserve = max(backward, live + 10 * group) + 256 * 2**20
    plan.update(update_batch_bytes=group, training_device_bytes=live, reserve_bytes=reserve,
                estimated_device_bytes=plan["resident_model_bytes"] + reserve)


def estimate_flow(cfg, samples, trainable, tokens, stride, dim, depth, layer_bytes, fixed, scratch,
                  *, extra_checkpoint_after=None, optimizer_bytes=None, eager_per_row=0, policy=None,
                  residual_bytes=None, workspace_per_row=0):
    """Budget per-bucket activations, caches, trainable tensors, gradients and optimizer."""

    args, runtime = cfg["training"], cfg["runtime"]
    element = 2 if args["precision"] == "bf16" else 4
    from ..plan import buckets, uses_tokens
    if uses_tokens(args):
        groups = buckets(args, samples)
        shapes = [(g.longest, min(g.kept, g.size)) for g in groups]
        rows = max(length * size for length, size in shapes)
        rows = max(rows, max((s["image_tokens"] + s["budget_text"] for s in samples
                              if s.get("validation")), default=0))
        tokens = max(s["budget_text"] for s in samples)
    else:
        counts = Counter()
        for sample in samples:
            if not sample.get("validation"):
                counts[tuple(sample["bucket"])] += sample["repeats"]
        if args.get("drop_last"):
            # A discarded tail cannot contribute a peak. Validation still
            # consumes one image even when its training bucket was dropped.
            for bucket, count in counts.items():
                counts[bucket] = count - count % args["batch_size"]
        for sample in samples:
            if sample.get("validation"):
                bucket = tuple(sample["bucket"])
                counts[bucket] = max(1, counts[bucket])
        shapes = [(w // stride * (h // stride) + (tokens or 0), min(n, args["batch_size"]))
                  for (w, h), n in counts.items()]
        rows = max(length * size for length, size in shapes)
    sequence = rows * dim * element
    residual = rows * dim * (residual_bytes or element)
    saved = residual * depth if args["gradient_checkpointing"] else 0
    # Splitting attention from the feed-forward block also saves its residual.
    if extra_checkpoint_after is not None and rows > extra_checkpoint_after:
        saved *= 2
    compact = runtime.get("low_vram", False)
    paged = (compact or runtime["activation_offload"]) and runtime["device"] == "cuda"
    host_activations = saved if paged else 0
    # Non-checkpointed blocks retain multiple activations for backward. Attention
    # backends and temporary allocator workspaces can change the true peak.
    activations = saved - host_activations
    if not args["gradient_checkpointing"]:
        activations = (11 * sequence + residual) * depth
        if (eager_per_row and runtime.get("compute_mode") in ("fast_bf16", "fast_int8")
                and cfg.get("components", {}).get("adapter") == "lora"):
            # Forced off pays for every live block. The old 12x whole-model
            # heuristic missed large dense suffixes and overcharged short ones.
            span = depth - first_adapted(cfg.get("lora", {}))
            activations = span * (residual + rows * eager_per_row)
    weight = 4 * (trainable or 0)
    optimizer = (buffer_bytes(args["optimizer"], trainable or 0, options=args)
                 if optimizer_bytes is None else optimizer_bytes)
    ema = weight if args["ema_window"] else 0
    train = 2 * weight + optimizer + (ema if args["ema_device"] == "device" else 0)
    adapter_saved, adapter_peak = working_set(cfg, policy, rows, element)
    activations += adapter_saved
    scratch = max(512 * 2**20, 16 * sequence, scratch) + adapter_peak + rows * workspace_per_row
    # Explicit low-VRAM placement has no layers left to evict. Estimate its
    # actual working set instead of reserving space for a speed-oriented plan.
    reserve = max(int(runtime["train_reserve_gib"] * 2**30), train + activations + scratch)
    minimum = depth if compact else runtime["offload_blocks"]
    resident = fixed + sum(layer_bytes[minimum:])
    plan = {
        "trainable": trainable, "max_text_tokens": tokens,
        "microbatch_token_rows": rows, "trainable_bytes": weight, "optimizer_bytes": optimizer,
        "ema_bytes": ema, "checkpoint_host_bytes": host_activations,
        "activation_device_bytes": activations, "training_device_bytes": train,
        "fixed_bytes": fixed, "layer_bytes": layer_bytes,
        "resident_model_bytes": resident, "reserve_bytes": reserve,
        "estimated_device_bytes": resident + reserve,
    }
    if adapter_saved or adapter_peak:
        plan.update(adapter_activation_bytes=adapter_saved, adapter_workspace_bytes=adapter_peak)
    if args["batch_size"] > 1:
        # The first full bucket may arrive well after an incomplete first batch.
        # Gradient accumulation never multiplies these simultaneous allocations.
        plan["microbatch_items"] = max(size for _, size in shapes)
        plan["additional_batch_rows"] = max(length * max(0, size - 1) for length, size in shapes)
    plan["schedule"] = schedule(cfg, plan, scratch)
    checkpointing.estimate(cfg, plan, rows * eager_per_row, max(0, reserve - train - activations - scratch))
    if margin := plan["schedule"]["margin_bytes"]:
        reserve += margin
        plan.update(reserve_bytes=reserve, estimated_device_bytes=resident + reserve)
    if compact:
        plan.update(low_vram=True, offloaded_blocks=depth, projection_host_bytes=sum(layer_bytes),
                    gradient_host_bytes=weight, optimizer_host_bytes=optimizer,
                    persistent_training_bytes=train - weight - optimizer,
                    backward_workspace_bytes=activations + max(scratch, 32 * sequence, 2 * max(layer_bytes, default=0)))
        # The model alone does not know adapter shapes. Selection refines the
        # upper bound with the actual layout before preflight or training.
        budget_updates(plan, weight, args["optimizer"], options=args)
    if limit := device_budget(runtime):
        # Preflight is CUDA-free. The live session can evict more if the actual
        # free memory is smaller, starting at the first still-resident layer.
        count, need = place(plan, runtime, limit)
        plan.update(budget_device_bytes=limit, offloaded_blocks=count,
                    estimated_device_bytes=need, resident_model_bytes=need - reserve)
    return plan


def activation_budget(runtime, spare):
    """Budget optional recomputation caches after placement and its safety margin."""
    if runtime.get("low_vram"):
        return 0
    limit = runtime.get("activation_cache_mib", -1)
    available = max(0, spare - 256 * 2**20)
    return available if limit < 0 else min(available, limit * 2**20)


def place(plan, runtime, free):
    """Choose only additional leading blocks, never reduce a user's explicit offload."""
    count = plan.get("offloaded_blocks", runtime["offload_blocks"])
    layers = plan["layer_bytes"]
    need = plan["estimated_device_bytes"]
    if runtime.get("low_vram"):
        return len(layers), plan["fixed_bytes"] + plan["reserve_bytes"]
    if runtime["auto_offload"] and free is not None:
        free = min(free, device_budget(runtime) or free)
        while need > free and count < len(layers):
            need -= layers[count]
            count += 1
    return count, need


def locked_capacity(size):
    """Allow for pinned allocation rounding, separate from transferred bytes."""
    return 1 << (max(1, size) - 1).bit_length()


def prefetch_window(plan, count, free, need, host, scale_bytes):
    """Keep at most two GPU layers ready. Prefer a bounded host staging pair over no overlap."""
    if plan.get("low_vram") or count < 2 or free is None:
        return 0, 0, False
    if plan.get("nvfp4_projections"):
        if not plan.get("nvfp4_window"):
            return 0, 0, False
        # Both slots already include the FP8 group bytes. The small BF16
        # multiplier tables are included in the fixed allocation.
        scale_bytes = 0
    layers = plan["layer_bytes"][:count]
    window = 2 * max(layers)
    device = window + count * scale_bytes
    if free - need < device + 256 * 2**20:
        return 0, 0, False
    if host is None:  # Preview only. Live callers pass 0 on an unknown host.
        return device, 0, False
    # All three backbones sample host headroom *before* loading the CPU
    # projections. Charge the source and the rounded pinned allocation together.
    pinned = sum(layers)
    available = host - pinned - plan["checkpoint_host_bytes"] - 2 * 2**30
    slot = locked_capacity(max(layers))
    if available < 2 * slot:
        return 0, 0, False
    staging = available < count * slot
    return device, window if staging else pinned, staging
