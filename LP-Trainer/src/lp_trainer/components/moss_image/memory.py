"""Read-only MOSS training budget. All byte estimates exclude CUDA context and I/O."""

import math
from collections import Counter

from ...files import UserError
from ...models.inputs import canonical_key
from ...models.moss_layout import PROJECTIONS

MIB = 2**20


def _layers(part, element_bytes, storage):
    """Count projection storage per layer, allowing mixed floating/INT8 and fused QKV."""
    dit = part["config"]
    dim, hidden, depth = dit["dim"], dit["ffn_dim"], dit["num_layers"]
    elements = 4 * dim * dim + 3 * dim * hidden
    compressed = [0] * depth
    scale_bytes = [0] * depth
    if storage == "native":
        for name, entry in part.get("quantization", {}).items():
            key = canonical_key("transformer", name)
            if key.startswith("layers.") and ".proj." in key:
                layer = int(key.split(".")[1])
                compressed[layer] += math.prod(entry["shape"])
                scale_bytes[layer] += entry["shape"][0] * 4
    else:
        compressed = [elements] * depth
        scale_bytes = [(5 * dim + 2 * hidden) * 4] * depth
    return [(elements - n) * element_bytes + n + scales
            for n, scales in zip(compressed, scale_bytes, strict=True)]


def estimate(cfg, part, samples, trainable, tokens, stride):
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
    from ...plan import buckets, uses_tokens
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
    scratch = max(512 * MIB, 16 * sequence, 2 * dim * hidden * (4 + element))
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
            raise UserError("INT8 加速不能用于已量化的 FP8 或 W4 投影，请改用 BF16 加速")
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


def retention(plan, cfg, dit, free, need, *, fused):
    """Spend only memory left after the normal placement and training reserve.

    Keep attention outputs first. An eager block retains RMS inputs, QKV, gates
    and adapter activations. Use a conservative per-layer allowance for LoRA and
    avoid this second tier with LoKr, dropout, or unusual projection shapes.
    """
    runtime = cfg["runtime"]
    if (runtime.get("compute_mode", "deterministic") == "deterministic" or free is None
            or runtime["activation_offload"] or not cfg["training"]["gradient_checkpointing"]):
        return False, 0, 0
    method = cfg["components"]["adapter"]
    opts = cfg[method]
    from .policy import first_adapted, max_rank
    depth = dit["num_layers"] - first_adapted(opts)
    rows = plan["microbatch_token_rows"]
    width = dit["dim"]
    # BF16 output and FP32 log-sum-exp. Account for the maximum training bucket.
    attention = rows * (2 * width + 4 * dit["num_heads"])
    # The placement estimate already includes the user's full training reserve
    # and both staging buffers. Never evict extra blocks to fund this cache.
    spare = free - need - 256 * MIB
    if spare < attention * depth:
        return False, 0, 0
    keep = 0
    reserved = attention * depth
    if (fused and method == "lora" and max_rank(opts) <= 64 and not opts["dropout"]
            and width == 3072 and dit["ffn_dim"] == 8192 and dit["num_heads"] == 24):
        # The saved block input and attention output are already budgeted.
        # Allow nine more hidden states, the packed gate plus its output and
        # six rank-sized adapter activations. Native gates save more tensors.
        extra = rows * 2 * (9 * width + 3 * dit["ffn_dim"] + 6 * max_rank(opts))
        keep = min(depth, (spare - reserved) // extra)
        reserved += keep * extra
    return True, keep, reserved


def prefetch_budget(plan, dit, free, need, offloaded, host):
    """Budget two sliding device slots and pinned CPU weights without reducing reserves."""
    if offloaded < 2 or free is None:
        return 0, 0
    layers = plan["layer_bytes"][:offloaded]
    pinned = sum(layers)
    # Scales stay on device, at most one FP32 scalar per output row.
    device = 2 * max(layers) + offloaded * (5 * dit["dim"] + 2 * dit["ffn_dim"]) * 4
    available = host - plan["checkpoint_host_bytes"]
    if available < 2 * pinned + 2048 * MIB or free - need < device + 256 * MIB:
        return 0, 0
    return device, pinned
