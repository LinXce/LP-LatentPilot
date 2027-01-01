"""Read the two supported Comfy NVFP4 metadata layouts without allocating weights."""

import json
import math

from ...files import UserError
from ...models.formats import open_header


def _json(data, name):
    try:
        value = json.loads(data)
    except (ValueError, UnicodeError) as exc:
        raise UserError(f"无法读取 Krea 2 的 NVFP4 描述 {name}") from exc
    if not isinstance(value, dict):
        raise UserError(f"NVFP4 描述必须为对象 {name}")
    return value


def _layout(raw, shape, info, headers):
    if len(shape) != 2 or shape[0] % 128 or shape[1] % 32 or min(shape) == 0:
        raise UserError(f"Krea 2 的 NVFP4 投影尺寸不合法 {raw}")
    rows, packed = shape
    expected = [rows, 2 * packed]
    if (not isinstance(info, dict) or info.get("format") != "nvfp4"
            or info.get("group_size", 16) != 16 or info.get("hi_first", True) is not True
            or info.get("orig_shape", expected) != expected or info.get("convrot")):
        raise UserError(f"缺少或不支持 NVFP4 格式标记 {raw}")
    # All K2 projection dimensions are aligned, so no padded tails are accepted.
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
                        _layout(raw, headers[raw][0], info, headers)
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
