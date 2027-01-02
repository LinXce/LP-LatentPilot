"""Stable encoder shapes and slots even when only part of a batch misses cache."""

from ..files import UserError, fingerprint
from .caption_variants import texts
from .sliders import images


def training_tensors(sample):
    """Exact cache entries used by a training row, including the other image in a pair."""
    for name in ("latents", "text", "mask"):
        if name in sample:
            yield sample, name
    for alternative in sample.get("caption_variants", ()):
        yield alternative, "text"
    if "negative" in sample:
        yield sample["negative"], "latents"


def vae_device(runtime):
    """One device decision for the image worker and its content-addressed cache."""
    return "cpu" if runtime.get("vae_encode_cpu") else runtime["device"]


def bind_batches(cfg, samples, conditions):
    runtime = cfg["runtime"]
    for kind, setting in (("latents", "vae_batch_size"), ("text", "text_encoder_batch_size")):
        size = runtime.get(setting, 1)
        if size < 2:
            continue
        # A validation file may precede its training counterpart, or use the same
        # caption. Never let its position change a training tensor's batch slot.
        unique, held = {}, {}
        inputs = images(samples) if kind == "latents" else list(texts(samples))
        for row in inputs:
            destination = held if row.get("validation") else unique
            destination.setdefault(row[kind], row)
        empty = conditions.get("empty", {}).get("text") if kind == "text" else None
        for key, row in held.items():
            if key != empty:
                unique.setdefault(key, row)
        shapes = {}
        for key, row in unique.items():
            shape = tuple(row["bucket"]) if kind == "latents" else row.get("text_tokens")
            if not shape:
                raise UserError("文本编码批次需要已核验的 Token 长度")
            if kind == "text" and "source_tokens" in row:
                shape = (shape, row["source_tokens"])
            shapes.setdefault((shape, row.get("validation", False)), []).append(key)

        layouts = {}
        ordinal = 0
        for keys in shapes.values():
            for start in range(0, len(keys), size):
                chunk = keys[start:start+size]
                for slot, key in enumerate(chunk):
                    width = len(chunk)
                    layouts[key] = (fingerprint([key, "slot-v1", width, slot]), [ordinal, slot, width])
                ordinal += 1
        # Preview-only and empty prompts never change the training batches.
        rows = [*inputs, *conditions.values()] if kind == "text" else inputs
        for row in rows:
            key = row[kind]
            if key not in layouts:
                layouts[key] = (fingerprint([key, "slot-v1", 1, 0]), [ordinal, 0, 1])
                ordinal += 1
            row[kind], row[kind + "_batch"] = layouts[key]


def chunks(pending, kind, encoder, size):
    groups = {}
    for sample in pending.values():
        ordinal, slot, width = sample[kind + "_batch"]
        if not 0 <= slot < width <= size:
            raise UserError("编码批次信息不完整")
        chunk = groups.setdefault(ordinal, {})
        if slot in chunk:
            raise UserError("编码批次位置重复")
        chunk[slot] = sample
    for group in groups.values():
        first = next(iter(group.values()))
        width = first[kind + "_batch"][2]
        if (max(group) >= width or any(s[kind + "_batch"][2] != width for s in group.values())
                or len({encoder.batch_key(s) for s in group.values()}) != 1):
            raise UserError("同一编码批次的尺寸或文本长度不匹配")
        # Reuse one live input for vacant slots. Never read or rewrite cache hits.
        yield [group.get(i, first) for i in range(width)], group
