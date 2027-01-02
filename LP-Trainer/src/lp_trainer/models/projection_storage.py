"""Storage facts from already verified headers. Does not import torch or read tensors."""

from collections import Counter

DENSE_LABELS = {"F32": "FP32", "F16": "FP16", "BF16": "BF16"}
PACKED_LABELS = {
    "int8_tensorwise": "INT8", "float8_e4m3fn": "FP8 E4M3", "float8_e5m2": "FP8 E5M2",
    "asym_w4a8_int8": "W4A8", "w6a8_int8": "W6A8", "nvfp4": "NVFP4",
}
DENSE_STORAGE = ("fp16", "bf16")
COMPRESSED_STORAGE = ("int8", "fp8", "nvfp4", "nf4")
STORAGE_LABELS = {"fp16": "FP16", "bf16": "BF16", "fp8": "FP8 E4M3", "int8": "INT8", "nvfp4": "NVFP4", "nf4": "NF4"}
STORAGE_MODES = ("native", *DENSE_STORAGE, *COMPRESSED_STORAGE)


def nf4_bytes(rows, columns):
    return rows * ((columns + 63) // 64) * 36


def encoded_name(layout):
    fmt = layout["format"]
    name = PACKED_LABELS.get(fmt, fmt)
    return name + (" ConvRot" if layout.get("rotation") else "")


def source_counts(headers, layouts, eligible, *, split_qkv=False):
    """Count logical projections selected by the component-specific predicate."""
    counts = Counter()
    for raw, (_, dtype) in headers.items():
        if not raw.endswith(".weight") or not eligible(raw):
            continue
        label = encoded_name(layouts[raw]) if raw in layouts else DENSE_LABELS.get(dtype)
        if label:
            counts[label] += 3 if split_qkv and raw.endswith(".proj.qkv.weight") else 1
    return dict(sorted(counts.items()))


def after_loading(source, storage, compute="float"):
    """Preserve encoded tensors. Only dense floating matrices are eligible."""
    loaded = Counter()
    converted = preserved = 0
    for label, count in source.items():
        if label in DENSE_LABELS.values():
            loaded[STORAGE_LABELS.get(storage, compute)] += count
            if storage in COMPRESSED_STORAGE:
                converted += count
        else:
            loaded[label] += count
            preserved += count
    return dict(sorted(loaded.items())), converted, preserved


def report(part, cfg=None, *, text=None):
    source = part.get("projection_formats", {})
    if not source:
        return None
    details = dict(source=source, count=sum(source.values()))
    if text and text.get("text_projection_formats"):
        details["text_source"] = text["text_projection_formats"]
    if cfg is None:
        return details
    loaded, converted, preserved = after_loading(
        source, cfg["runtime"]["base_storage"], cfg["training"]["precision"].upper())
    return dict(**details, loaded=loaded, quantized=converted, preserved=preserved)
