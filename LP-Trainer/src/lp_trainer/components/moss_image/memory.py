"""Read-only MOSS training budget. All byte estimates exclude CUDA context and I/O."""

import math
from collections import Counter

from ...models.inputs import canonical_key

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
    groups = Counter()
    for sample in samples:
        groups[tuple(sample["bucket"])] += sample["repeats"]
    rows = max((w // stride * (h // stride) + (tokens or 0)) * min(n, args["batch_size"])
               for (w, h), n in groups.items())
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
