"""Read-only MOSS training budget. All byte estimates exclude CUDA context and I/O."""

import math
from bisect import bisect_right
from itertools import accumulate

from ...files import UserError
from ...kernels.registry import allows
from ...models import grouped
from ...models.inputs import canonical_key
from ...models.moss_layout import PROJECTIONS, SPLIT_CHANNELS, SPLIT_LAYERS, moss_policy, selected_projections
from ...models.nvfp4_headers import note_layout, packed_bytes, table_bytes
from ...models.projection_storage import DENSE_STORAGE, nf4_bytes
from .. import checkpointing
from ..adapters.base import uses_dropout
from ..memory import activation_budget, estimate_flow, prefetch_window
from ..memory import place as place
from ..scheduling import partial_attention
from .lokr_cache import cache_factor
from .policy import active_ranks, first_adapted, max_rank
from .replay import fixed_bytes, projection_bytes

MIB = 2**20


def _layers(part, element_bytes, storage):
    """Count projection storage per layer, allowing mixed floating/INT8 and fused QKV."""
    dit = part["config"]
    dim, hidden, depth = dit["dim"], dit["ffn_dim"], dit["num_layers"]
    elements = 4 * dim * dim + 3 * dim * hidden
    def size(count, rows, projections, fmt):
        if fmt in DENSE_STORAGE:
            return count * 2
        if fmt == "nf4":
            return nf4_bytes(rows, count // rows)
        if fmt == "nvfp4":
            return packed_bytes(1, count, projections)
        return count * element_bytes if fmt == "native" else count + rows * 4

    # The FFN down projection has a different input width from the other five.
    base = (nf4_bytes(4 * dim + 2 * hidden, dim) + nf4_bytes(dim, hidden)
            if storage == "nf4" else size(elements, 5 * dim + 2 * hidden, len(PROJECTIONS), storage))
    layers = [base] * depth
    for name, entry in part.get("quantization", {}).items():
        key = canonical_key("transformer", name)
        if key.startswith("layers.") and ".proj." in key:
            layer = int(key.split(".")[1])
            rows, cols = entry["shape"]
            dims = rows * cols, rows, 3 if key.endswith(".proj.qkv.weight") else 1
            encoded = size(*dims, entry.get("format"))
            if entry.get("format") in grouped.BITS and "relative_bytes" in entry:
                encoded = grouped.weight_bytes(entry, copies=dims[2])
            layers[layer] += encoded - size(*dims, storage)
    return layers


def estimate(cfg, part, samples, trainable, tokens, stride, *, optimizer_bytes=None):
    """Estimate resident tensors and checkpoint inputs separately from temporary storage."""
    dit = part["config"]
    dim, hidden, depth = dit["dim"], dit["ffn_dim"], dit["num_layers"]
    args, runtime = cfg["training"], cfg["runtime"]
    element = 2 if args["precision"] == "bf16" else 4
    layer_bytes = _layers(part, element, runtime["base_storage"])
    # Two text refiner blocks, stem and head weights, time and modulation projections.
    projections = 4 * dim * dim + 3 * dim * hidden
    fixed = (2 * projections + 9 * dim * dim + dim * dit["text_dim"] +
             2 * dim * dit["latent_channels"] + dim * dit["freq_dim"] +
             (depth + 2) * (2 * dim + 2 * (dim // dit["num_heads"])) +
             2 * (5 * dim + 2 * hidden) + 13 * dim) * element
    scratch = 2 * dim * hidden * (4 + element)
    loading_fp4 = runtime["base_storage"] == "nvfp4"
    fp4 = len(PROJECTIONS) * depth if loading_fp4 else 0
    for name, info in part.get("quantization", {}).items():
        if ".proj." in name and canonical_key("transformer", name).startswith("layers."):
            count = 3 if name.endswith(".proj.qkv.weight") else 1
            fp4 += count * ((info.get("format") == "nvfp4") - loading_fp4)
    fixed += table_bytes(fp4, runtime)
    if runtime.get("moss_int8_split"):
        # Two frozen INT8 columns stay on the GPU even for host-paged layers.
        fixed += len(SPLIT_LAYERS) * len(SPLIT_CHANNELS) * 2 * hidden
    parked = 0
    if runtime.get("low_vram"):
        # Keep norms, biases, latent input/output and rotary buffers in the
        # conservative estimate. At most one conditioning matrix is live.
        parked = (2 * projections + 9 * dim * dim + dim * dit["text_dim"] + dim * dit["freq_dim"]) * element
        scratch = max(scratch, 6 * dim * dim * element)
    from ...kernels.ffn import chunk_limit
    threshold = 0 if parked else (chunk_limit(cfg) or None)
    # Fused INT8 on the standard MOSS shape measured 16.69 and 16.70 extra
    # BF16 hidden states per active block at one and two images. Charge 17
    # plus adapter outputs and attention normalizers. Other paths keep slack.
    calibrated = (runtime.get("compute_mode") == "fast_int8" and runtime["base_storage"] == "int8"
                  and runtime.get("kernel_mode") != "legacy" and (dim, hidden, dit["num_heads"]) == (3072, 8192, 24)
                  and cfg.get("components", {}).get("adapter") == "lora" and cfg.get("lora", {}).get("rank")
                  and not cfg["lora"].get("dora") and not uses_dropout(cfg["lora"])
                  and args.get("adapter_precision") != "fp32")
    per_row = (element * (17 * dim + 6 * max_rank(cfg["lora"], depth)) + 4 * dit["num_heads"]
               if calibrated else 20 * dim * element)
    residual = 4 if runtime.get("moss_fp32_residual") else element
    workspace = (residual - element) * dim * 4  # live partial sums and modulation
    if runtime.get("moss_residual_rotation"):
        workspace += dim * residual * 2
    if runtime.get("async_activation_offload"):
        workspace += dim * residual  # one prefetched checkpoint input
    if runtime.get("moss_flash_varlen") and args.get("batch_size", 1) > 1:
        workspace += dim * element * 4  # gather Q/K/V and scatter unpadded output
    if runtime.get("moss_fp32_residual") or runtime.get("moss_residual_rotation"):
        per_row += dim * residual * 4
    plan = estimate_flow(cfg, samples, trainable, tokens, stride, dim, depth, layer_bytes, fixed - parked, scratch,
                         extra_checkpoint_after=threshold, optimizer_bytes=optimizer_bytes, eager_per_row=per_row,
                         policy=moss_policy(dit), residual_bytes=residual, workspace_per_row=workspace)
    if "eager_headroom_bytes" in plan["schedule"]:
        headroom = batch_headroom(plan, cfg, dit)
        if calibrated:
            checkpointing.fused_margin(plan, headroom)
        else:
            plan["schedule"]["eager_headroom_bytes"] += headroom
    note_layout(plan, fp4, depth * len(PROJECTIONS), runtime)
    if parked:
        plan["conditioning_host_bytes"] = parked
    return plan


def validate_int8(part, storage):
    """Check every joint projection, including fused QKV, before allocating a run."""
    config = part["config"]
    widths = config["dim"], config["ffn_dim"], config["ffn_dim"] * 2
    if any(width % 8 or not 0 < width <= 65536 for width in widths):
        raise UserError("INT8 加速不支持当前投影维度，请改用 BF16 加速")
    packed = set()
    for key, spec in part.get("quantization", {}).items():
        name = canonical_key("transformer", key)
        if not name.startswith("layers.") or ".proj." not in name:
            continue
        if spec["format"] != "int8_tensorwise":
            raise UserError("INT8 加速不能用于 FP8、W4A8、W6A8 或 NVFP4 投影，请改用 BF16 加速")
        if name.endswith(".proj.qkv.weight"):
            packed.update(name.replace(".qkv.", f".{q}.") for q in "qkv")
        else:
            packed.add(name)
    if storage != "int8" and any(
        f"layers.{i}.proj.{key}.weight" not in packed
        for i in range(config["num_layers"]) for key in PROJECTIONS
    ):
        raise UserError("INT8 加速需要所有联合块使用 INT8 权重。浮点底模请设置 runtime.base_storage = "
                        "'int8'，或切换到 BF16 加速")


def batch_headroom(plan, cfg, dit):
    """Keep large-batch replay and allocator slack out of the optional cache.

    The shared reserve floors scratch and checkpoint storage at train_reserve_gib.
    Extra rows can leave that floor unchanged. Allow a residual per block for
    two neighboring allocator size classes, plus attention and FFN tiles. This
    guard limits optional caching only, never a user's batch size or placement.
    """
    rows = plan.get("additional_batch_rows", 0)
    if cfg["runtime"].get("compute_mode") != "fast_int8":
        return 0
    # Reserve only the largest attached gradient encoding (one edge at a time).
    rt = cfg["runtime"]
    extra = (2 * dit["ffn_dim"] if rt.get("moss_gate_gradient") else
             dit["dim"] if rt.get("moss_residual_fusion") else 0)
    scratch = plan.get("microbatch_token_rows", 0) * (extra + 4 if extra else 0)
    if not rows:
        return scratch
    residual = 2 * dit["dim"] * (2 * dit["num_layers"] + 16)
    # Two adjacent bucket shapes can leave separate allocations for a wide
    # projection (BF16 output, FP32 accumulator) and its BF16 gated output.
    workspace = 2 * (2 * (2 + 4) + 2) * dit["ffn_dim"]
    return scratch + rows * (residual + workspace)


def attention_bytes(plan, dit):
    rows = plan.get("attention_rows", plan["microbatch_token_rows"])
    return rows * (2 * dit["dim"] + 4 * dit["num_heads"])


def eager_prefix_bytes(plan, opts, dit):
    """Extra saved tensors for each prefix length, after the attention allowance."""
    rows = plan["microbatch_token_rows"]
    first = first_adapted(opts)
    depth = dit["num_layers"]
    # Nine hidden states, packed gate and output, and six low-rank activations.
    extra = rows * 2 * (9 * dit["dim"] + 3 * dit["ffn_dim"] + 6 * max_rank(opts, depth))
    costs = [extra] * depth
    if opts.get("dora"):
        # apply_direction needs both the frozen signal and the low-rank output
        # for the magnitude gradient. Both are BF16, including the wide FFN gate.
        # Frozen gaps still have normal activations, but no magnitude gradient.
        sizes = moss_policy(dit).sizes
        for group in opts.get("groups") or [opts]:
            names = selected_projections(group.get("targets", "all"), group.get("projections", ()))
            saved = 2 * 2 * rows * sum(sizes[name][1] for name in names)
            for i in group.get("blocks") or range(depth):
                costs[i] += saved
    return list(accumulate(costs[first:], initial=0))


def split_plan(plan, cfg, dit, budget, *, compact=False):
    """Return the exact same split used by preflight, placement and training."""
    policy = cfg["runtime"].get("moss_cache_policy", "legacy")
    if policy == "legacy" or not allows(cfg, "moss_cache_policy"):
        return None
    opts = cfg[cfg["components"]["adapter"]]
    if ((dit["dim"], dit["ffn_dim"], dit["num_heads"]) != (3072, 8192, 24)
            or opts.get("mod_rank") or uses_dropout(opts) or not (factor := projection_factor(cfg, dit))):
        return None
    from .projection_budget import ProjectionBudget

    depth = dit["num_layers"] - first_adapted(opts)
    return ProjectionBudget(plan, dit, depth, max_rank(opts, dit["num_layers"]), factor, budget,
                            policy=policy, compact=compact)


def retention(plan, cfg, dit, free, need, *, fused):
    """Spend only memory left after the normal placement and training reserve.

    Keep attention outputs first. An eager block retains RMS inputs, QKV, gates
    and adapter activations. Use a conservative per-layer allowance for LoRA and
    avoid eager LoKr blocks. LoKr can retain gates, then Q/K/V/O in the remainder.
    """
    runtime = cfg["runtime"]
    if (runtime.get("compute_mode", "deterministic") == "deterministic" or free is None
            or runtime["activation_offload"] or not cfg["training"]["gradient_checkpointing"]):
        return False, 0, 0
    method = cfg["components"]["adapter"]
    opts = cfg[method]
    depth = dit["num_layers"] - first_adapted(opts)
    width = dit["dim"]
    # BF16 output and FP32 log-sum-exp. Account for the maximum training bucket.
    # A cropped SDPA view still owns the storage of the aligned query rows.
    attention = attention_bytes(plan, dit)
    # The placement estimate already includes the user's full training reserve
    # and both staging buffers. The caller compares eligible placements.
    spare = activation_budget(runtime, free - need - batch_headroom(plan, cfg, dit))
    if spare < attention * depth:
        return False, 0, 0
    keep = 0
    reserved = attention * depth
    if fused and (split := split_plan(plan, cfg, dit, spare)) and split.full.size:
        return True, 0, split.full.size
    if (fused and method == "lora" and max_rank(opts, dit["num_layers"]) <= 64 and not uses_dropout(opts)
            and cfg["training"].get("adapter_precision") != "fp32"
            and width == 3072 and dit["ffn_dim"] == 8192 and dit["num_heads"] == 24):
        costs = eager_prefix_bytes(plan, opts, dit)
        keep = min(checkpointing.prefix_limit(cfg, depth), bisect_right(costs, spare - reserved) - 1)
        reserved += costs[keep]
    # A saved gate or Q/K/V/O group costs much less than an eager block.
    # Budget against the actual remainder instead of rounding the allowance
    # down to whole eager blocks first. Preserve the eager fallback estimate.
    if fused and (method == "lokr" or (keep and opts.get("targets", "all") in ("all", "ffn")
                                       and not opts.get("groups") and not opts.get("projections"))):
        gates, cost = gate_retention(plan, cfg, dit, keep, spare)
        if gates:
            _, cached = projection_retention(plan, cfg, dit, gates, cost, spare)
            reserved = max(reserved, cached)
    return True, keep, reserved


def gate_retention(plan, cfg, dit, keep, reserved):
    """Replace eager blocks only within their existing activation budget.

    A gate checkpoint saves BF16 [hidden, gate] in place of a full block. Both
    projections also keep the adapter result and cast output matrix.
    Count both even in blocks where only the down projection is split.
    """
    runtime = cfg["runtime"]
    method = cfg.get("components", {}).get("adapter", "lora")
    if ((not keep and method != "lokr") or not allows(cfg, "ffn_gate") or runtime["activation_offload"]
            or not cfg["training"]["gradient_checkpointing"]):
        return 0, reserved
    opts = cfg[method]
    depth = dit["num_layers"] - first_adapted(opts)
    width, channels = dit["dim"], 2 * dit["ffn_dim"]
    factor = 1
    if method == "lokr":
        blocks = opts.get("blocks") or range(dit["num_layers"])
        factor = cache_factor(opts.get("factor", 0), opts.get("rank"))
        if (not factor
                or opts.get("projections") or opts.get("targets", "all") not in ("all", "ffn")
                or set(blocks) != set(range(first_adapted(opts), dit["num_layers"]))):
            return 0, reserved
    # If most blocks already fit, recomputing Q/K/V can cost more than it saves.
    if (keep * 2 > depth or opts.get("mod_rank") or uses_dropout(opts)
            or (width, channels, dit["num_heads"]) != (3072, 16384, 24)):
        return 0, reserved
    rows = plan["microbatch_token_rows"]
    fixed = fixed_bytes(depth, rows, attention_bytes(plan, dit), width, channels,
                        max_rank(opts, dit["num_layers"]), factor)
    gate = 2 * rows * channels
    count = min(depth, (reserved - fixed) // gate) if gate else 0
    return (count, fixed + count * gate) if count > 0 else (0, reserved)


def _cache_ranks(opts, depth):
    return all(rank in (16, 32, 64) for rank in active_ranks(opts, depth))


def projection_factor(cfg, dit):
    """Return the row fanout of a dense, uniformly adapted suffix, or zero."""
    method = cfg["components"]["adapter"]
    opts = cfg.get(method, {})
    if method not in ("lora", "lokr"):
        return 0
    depth = dit["num_layers"]
    blocks = opts.get("blocks") or range(depth)
    if (opts.get("targets", "all") != "all" or opts.get("projections") or opts.get("groups")
            or (method == "lora" and not _cache_ranks(opts, depth))
            or set(blocks) != set(range(min(blocks), depth))):
        return 0
    return cache_factor(opts.get("factor", 0), opts.get("rank")) if method == "lokr" else 1


def projection_retention(plan, cfg, dit, gates, used, reserved):
    """The static policy uses the remaining budget after the full gate plan."""
    if not gates or used >= reserved or not (factor := projection_factor(cfg, dit)):
        return 0, used
    opts = cfg[cfg["components"]["adapter"]]
    if gates != len(opts.get("blocks") or range(dit["num_layers"])):
        return 0, used
    rows, width, rank = plan["microbatch_token_rows"], dit["dim"], max_rank(opts, dit["num_layers"])
    per_block = projection_bytes(rows, plan.get("attention_rows", rows), width, rank, factor,
                                 multiple=plan.get("microbatch_items", 1) > 1,
                                 segmented=plan.get("segmented_attention", False))
    count = min(gates, (reserved - used) // per_block)
    return count, used + count * per_block


def prefetch_scales(dit):
    return (5 * dit["dim"] + 2 * dit["ffn_dim"]) * 4


def prefetch_budget(plan, dit, free, need, offloaded, host):
    """Budget both slots and the per-row scale tables of the six joint projections."""
    return prefetch_window(plan, offloaded, free, need, host, prefetch_scales(dit))


def cache_plan(plan, cfg, dit, free, used, first):
    """Use the same activation footprint for each streaming candidate and its installation."""
    from ...kernels.ffn import chunk_limit

    if cfg["runtime"].get("moss_fp32_residual") or cfg["runtime"].get("moss_residual_rotation"):
        # Specialized gate and residual replay require the original BF16 coordinates.
        return False, 0, 0, 0
    limit = chunk_limit(cfg)
    retain, keep, extra = retention(plan, cfg, dit, free, used, fused=True)
    if keep and limit and plan["microbatch_token_rows"] > limit:
        retain, keep, extra = retention(plan, cfg, dit, free, used, fused=False)
    partial = 0
    if not retain and free is not None:
        unit = attention_bytes(plan, dit)
        spare = activation_budget(cfg["runtime"], free - used - batch_headroom(plan, cfg, dit))
        partial = partial_attention(cfg, dit["num_layers"] - first, unit, spare)
        extra = partial * unit
    return retain, keep, partial, extra


def balance(plan, cfg, dit, free, host, count, need):
    """Trade resident weights for FFN gates, then for whole attention projections.

    Only consider extra offload with a double-buffered, fully pinned source
    and a dense trainable suffix. Preserve both the user's offload floor and
    the full training reserve. The session checks actual kernel eligibility.
    """
    runtime = cfg["runtime"]
    method = cfg.get("components", {}).get("adapter", "lora")
    opts = cfg.get(method, {})
    if method not in ("lora", "lokr"):
        return count, need
    supported = (cache_factor(opts.get("factor", 0), opts.get("rank")) if method == "lokr"
                 else _cache_ranks(opts, dit["num_layers"]))
    rows = plan["microbatch_token_rows"]
    if (free is None or not runtime["auto_offload"] or runtime.get("weight_prefetch") == "off"
            or runtime["activation_offload"] or runtime.get("activation_cache_mib", -1) >= 0
            or not allows(cfg, "ffn_gate")
            or not cfg["training"]["gradient_checkpointing"] or rows < 2048
            or opts.get("mod_rank") or uses_dropout(opts) or opts.get("groups")
            or not supported or opts.get("targets", "all") not in ("all", "ffn")
            or opts.get("projections") or runtime.get("ffn_chunk_rows", -1) > 0):
        return count, need
    depth = dit["num_layers"]
    blocks = opts.get("blocks") or range(depth)
    if set(blocks) != set(range(min(blocks), depth)):
        return count, need
    best = initial = 0
    split_best = None
    result = count, need
    cost = need
    for candidate in range(count, depth + 1):
        if candidate != count:
            cost -= plan["layer_bytes"][candidate - 1]
        window, _, staging = prefetch_budget(plan, dit, free, cost, candidate, host)
        if candidate != count and (not window or staging):
            continue
        _, keep, extra = retention(plan, cfg, dit, free, cost + window, fused=True)
        if split := split_plan(plan, cfg, dit, extra):
            from .projection_budget import placement_value
            value = placement_value(split.full, extra, len(blocks), candidate, min(blocks), split.policy)
            if split_best is None or value > split_best:
                split_best, result = value, (candidate, cost)
            continue
        if candidate == count and keep * 2 > len(blocks):
            return result
        gates, used = gate_retention(plan, cfg, dit, keep, extra)
        projections, _ = projection_retention(plan, cfg, dit, gates, used, extra)
        # Cache projections only after all gates fit, so an extra offload
        # never trades away a gate. Keep the first placement at an equal score.
        score = gates + projections
        if candidate == count:
            initial = best = score
        elif score > best and score >= initial + 4:
            best = score
            result = candidate, cost
        if projections == len(blocks):
            break
    return result
