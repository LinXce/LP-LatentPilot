"""Read the two supported Comfy NVFP4 metadata layouts without allocating weights."""

import json
import math

from ..files import UserError
from .formats import open_header


def packed_bytes(rows, cols, projections=1):
    """Two E2M1 values per byte, one FP8 scale per 16 columns, one FP32 factor per projection."""
    return rows * cols // 2 + rows * cols // 16 + 4 * projections


def table_bytes(count, runtime):
    """One shared allocation with 128 BF16 scale values per projection."""
    return count * 128 * 2 if runtime.get("compute_mode") == "fast_bf16" else 0


def note_layout(plan, count, total, runtime):
    """Enable scale-aware windows only for homogeneous accelerated backbones."""
    if not count:
        return
    plan["nvfp4_projections"] = count
    if (count == total and runtime.get("compute_mode") == "fast_bf16"
            and runtime.get("kernel_mode") != "legacy" and not runtime.get("low_vram")):
        plan["nvfp4_window"] = True


def _json(data, name):
    try:
        value = json.loads(data)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise UserError(f"无法读取 NVFP4 描述 {name}") from exc
    if not isinstance(value, dict):
        raise UserError(f"NVFP4 描述必须为对象 {name}")
    return value


def aligned(raw, rows, cols):
    """Validate logical projection dimensions for both writer and reader."""
    if min(rows, cols) < 1 or rows % 128 or cols % 64:
        raise UserError(f"NVFP4 需要行数对齐 128、列数对齐 64，{raw} 的形状为 {rows} × {cols}")
    if raw.endswith(".proj.qkv.weight") and rows % (128 * 3):
        raise UserError(f"NVFP4 的 QKV 切分需要每组 128 行对齐 {raw}")


def _layout(raw, shape, info, headers):
    if len(shape) != 2:
        raise UserError(f"NVFP4 投影尺寸不合法 {raw}")
    rows, packed = shape
    expected = [rows, 2 * packed]
    aligned(raw, *expected)
    if (not isinstance(info, dict) or info.get("format") != "nvfp4"
            or info.get("group_size", 16) != 16 or info.get("hi_first", True) is not True
            or info.get("orig_shape", expected) != expected or info.get("convrot")):
        raise UserError(f"缺少或不支持 NVFP4 格式标记 {raw}")
    # These loaders only accept aligned, unpadded projection dimensions.
    block, tensor = raw + "_scale", raw + "_scale_2"
    if (headers.get(block) not in (([rows, packed // 8], "F8_E4M3"), ([rows, packed // 8], "F8_E4M3FN"))
            or headers.get(tensor) not in (([], "F32"), ([1], "F32"))):
        raise UserError(f"NVFP4 的分组或全局比例不匹配 {raw}")
    return {"format": "nvfp4", "shape": expected, "rotation": 0,
            "tensors": {"block_scale": block, "tensor_scale": tensor}}


def normalize(paths, headers, quant, auxiliary):
    packed = {k for k, (_, dtype) in headers.items() if dtype == "U8" and k.endswith(".weight")}
    if not packed:
        return
    for path in paths:
        with open_header(path) as source:
            keys = set(source.keys())
            metadata = (source.metadata() or {}).get("_quantization_metadata")
            layers = _json(metadata, path.name).get("layers", {}) if metadata else {}
            if not isinstance(layers, dict):
                raise UserError(f"NVFP4 层清单无效 {path.name}")
            for raw in sorted(packed & keys):
                prefix = raw.removesuffix(".weight")
                meta = prefix + ".comfy_quant"
                info = layers.get(prefix)
                if meta in keys:
                    view = source.get_slice(meta)
                    if view.get_dtype() != "U8" or not 0 < math.prod(view.get_shape()) <= 8192:
                        raise UserError(f"NVFP4 投影描述长度或类型异常 {meta}")
                    record = _json(source.get_tensor(meta).tobytes(), meta)
                    if info is not None:
                        if not isinstance(info, dict) or any(info[k] != record[k] for k in info.keys() & record.keys()):
                            raise UserError(f"NVFP4 分片和投影量化描述冲突 {raw}")
                        record = info | record
                    info = record
                    auxiliary.append(meta)
                layout = _layout(raw, headers[raw][0], info, headers)
                names = layout["tensors"].values()
                if not keys.issuperset(names):
                    raise UserError(f"NVFP4 权重和比例需要位于同一分片 {raw}")
                auxiliary.extend(names)
                quant[raw] = layout
                headers[raw] = layout["shape"], "QUANT"
    for key in auxiliary:
        headers.pop(key, None)
    auxiliary.sort()
