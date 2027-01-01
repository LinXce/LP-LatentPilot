"""Read the logical matrix sizes and quantization records without allocating weights."""

import json
import math
import re
import sys

from ..files import UserError
from ..tensor_index import open_index, windowed
from . import grouped

# Whole half-warps (butterfly) and at least eight groups per final MMA tile.
# The service and the training worker must agree without importing torch here.
CONVROT_WIDTHS = (3072, 6144, 8192, 16384)
FP8_DTYPES = {"F8_E4M3": "float8_e4m3fn", "F8_E4M3FN": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}
FP8_FORMATS = frozenset(FP8_DTYPES.values())
PRECISION_AUX = ("comfy_quant", "scale_weight", "weight_scale", "input_scale", "scale_input")


def mark_plain_fp8(headers, layouts, projection):
    """Unscaled FP8 is a floating source, not a missing scale on a declared quantizer.

    Preserve compact matrices for eligible frozen projections. Norms, time
    embeddings and other non-target layers use the regular compute dtype.
    """
    for raw, (shape, dtype) in headers.items():
        if dtype not in FP8_DTYPES or not raw.endswith(".weight") or not projection(raw):
            continue
        if len(shape) != 2 or min(shape) < 1:
            raise UserError(f"FP8 投影形状无效 {raw}")
        if any(raw.removesuffix("weight") + suffix in headers for suffix in PRECISION_AUX):
            raise UserError(f"FP8 投影与缩放信息必须在同一个分片 {raw}")
        layouts[raw] = {"format": FP8_DTYPES[dtype], "shape": list(shape), "rotation": 0,
                        "tensors": {}, "unit_scale": True}
        headers[raw] = (shape, "QUANT")


def _json_record(data, key):
    try:
        record = json.loads(data)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise UserError(f"量化描述无法读取 {key}") from exc
    if not isinstance(record, dict):
        raise UserError(f"无效的量化描述 {key}")
    return record


def open_header(path):
    from safetensors import SafetensorError, safe_open

    if windowed(path):
        return open_index(path)
    try:
        # Mapped private views of a 24 GiB file can reserve 24 GiB of
        # Windows commit even for keys() alone. Read only the header and
        # explicitly requested metadata bytes on supporting builds.
        if sys.platform == "win32":
            try:
                return safe_open(path, framework="numpy", backend="pread")
            except TypeError as exc:
                if "backend" not in str(exc):
                    raise
        return safe_open(path, framework="numpy")
    except SafetensorError as exc:
        raise UserError(f"无法读取模型权重头，请检查文件是否完整 {path}。{exc}") from exc


def vae_key(name):
    """Map the original four-stage Flux2 autoencoder into Diffusers module names."""
    name = name.removeprefix("first_stage_model.")
    name = name.replace("encoder.quant_conv.", "quant_conv.")
    name = name.replace("decoder.post_quant_conv.", "post_quant_conv.")
    name = name.replace(".norm_out.", ".conv_norm_out.")
    name = name.replace(".nin_shortcut.", ".conv_shortcut.")
    name = name.replace(".downsample.", ".downsamplers.0.")
    name = name.replace(".upsample.", ".upsamplers.0.")
    name = name.replace(".block.", ".resnets.")
    name = name.replace("encoder.down.", "encoder.down_blocks.")
    name = re.sub(r"^decoder\.up\.([0-3])\.", lambda m: f"decoder.up_blocks.{3-int(m[1])}.", name)
    for i in (1, 2):
        name = name.replace(f".mid.block_{i}.", f".mid_block.resnets.{i-1}.")
    for src, dst in (("q", "to_q"), ("k", "to_k"), ("v", "to_v"),
                     ("norm", "group_norm"), ("proj_out", "to_out.0")):
        name = name.replace(f".mid.attn_1.{src}.", f".mid_block.attentions.0.{dst}.")
    return name


def _layer_options(record, module):
    """Comfy linear parameters may be nested. Explicit module keys take precedence."""
    if not isinstance(record, dict) or not isinstance(record.get("params", {}), dict):
        raise UserError(f"量化投影描述无效 {module}")
    config = dict(record)
    nested = config.pop("params", {})
    for key in ("convrot", "convrot_groupsize", "group_size"):
        if key in nested and key not in config:
            if module.rsplit(".", 1)[-1] == "embed_tokens":
                raise UserError(f"嵌入层的旋转参数须写在顶层 {module}.{key}")
            config[key] = nested[key]
    return config


def quantized_headers(file):
    """Return {raw weight name: layout} and auxiliary keys consumed by the layout."""
    keys = set(file.keys())
    layouts, auxiliary = {}, set()
    global_meta = (file.metadata() or {}).get("_quantization_metadata")
    layers = _json_record(global_meta, "_quantization_metadata").get("layers", {}) if global_meta else {}
    if not isinstance(layers, dict):
        raise UserError("量化描述的 layers 应为对象")

    def record(key):
        view = file.get_slice(key)
        if view.get_dtype() != "U8" or not 0 < math.prod(view.get_shape()) <= 8192:
            raise UserError(f"无效的量化描述 {key}")
        return _json_record(file.get_tensor(key).tobytes(), key)

    for key in sorted(keys):
        if re.search(r"(?:^|\.)layers\.\d+\.comfy_attention\.config$", key):
            # ComfyUI's preferred kernel is only an inference hint. Use SDPA here.
            record(key)
            auxiliary.add(key)
            continue
        if not key.endswith(".weight"):
            continue
        base = key.removesuffix("weight")
        view = file.get_slice(key)
        dtype = view.get_dtype()
        if dtype != "I8" and dtype not in FP8_DTYPES:
            continue
        module = key.removesuffix(".weight")
        if (dtype in FP8_DTYPES and module not in layers
                and not any(base + suffix in keys for suffix in PRECISION_AUX)):
            # Only model-specific readers may decide which plain FP8 matrices
            # can remain packed. Declared formats still require real scales.
            continue
        shape = view.get_shape()
        if len(shape) != 2 or min(shape) <= 0:
            raise UserError(f"量化投影形状无效 {key}")
        rows, cols = shape
        code = "int8_tensorwise" if dtype == "I8" else FP8_DTYPES[dtype]
        original = layers.get(module, {})
        meta = _layer_options(original, module)
        if base + "comfy_quant" in keys:
            auxiliary.add(base + "comfy_quant")
            inner = record(base + "comfy_quant")
            local = _layer_options(inner, module)
            if any(type(meta[k]) is not type(local[k]) or meta[k] != local[k] for k in meta.keys() & local.keys()):
                raise UserError(f"分片和投影量化描述冲突 {key}")
            meta = meta | local
            original = original | inner
        fmt = meta.get("format", code)
        if not isinstance(fmt, str) or (fmt != code and not (fmt in grouped.BITS and dtype == "I8")):
            raise UserError(f"不支持的量化格式 {key} {fmt}")
        tensors = {}

        def attach(role, name, shapes, base=base, tensors=tensors):
            path = base + name
            if path not in keys or file.get_slice(path).get_shape() not in shapes:
                raise UserError(f"量化辅助张量缺失或形状错误 {path}")
            dtype = file.get_slice(path).get_dtype()
            if (dtype not in ("F32", "F16", "BF16", "F8_E4M3", "F8_E4M3FN")
                    and not (role == "relative" and dtype == "U8")):
                raise UserError(f"量化辅助张量精度错误 {path}")
            auxiliary.add(path)
            tensors[role] = path

        if fmt in grouped.BITS:
            group = meta.get("group_size", 16)
            cols = grouped.logical_width(fmt, cols, group, key)
            if base + "weight_correction" in keys:
                raise UserError(f"不支持带额外校正的分组权重 {key}")
            attach("relative", "weight_s_rel", [[rows, cols // group]])
            attach("scale", "weight_s_channel", [[rows], [rows, 1]])
            if base + "weight_codebook" in keys:
                if fmt == grouped.W6:
                    raise UserError(f"W6A8 必须使用均匀编码，不能带码表 {key}")
                attach("levels", "weight_codebook", [[16]])
        else:
            if base + "scale_weight" in keys and base + "weight_scale" in keys:
                raise UserError(f"量化辅助张量重复 {base}weight_scale")
            scale = "scale_weight" if base + "scale_weight" in keys else "weight_scale"
            attach("scale", scale, [[], [1], [1, 1], [rows], [rows, 1]])
        for suffix in ("input_scale", "scale_input"):
            if base + suffix in keys:
                auxiliary.add(base + suffix)
        if type(meta.get("convrot", False)) is not bool:
            raise UserError(f"ConvRot 标记无效 {key}")
        rotated = fmt in grouped.BITS or meta.get("convrot")
        rotate = meta.get("convrot_groupsize", 256) if rotated else 0
        if type(rotate) is not int or (rotated and (rotate not in (4, 16, 64, 256, 1024) or cols % rotate)):
            raise UserError(f"ConvRot 分组无效 {key}")
        layouts[key] = {"format": fmt, "rotation": rotate, "shape": [rows, cols], "tensors": tensors}
        legacy = original.get("convrot_groupsize", 256) if original.get("convrot") else 0
        if legacy != rotate and fmt != grouped.W6:
            layouts[key]["corrected_rotation"] = True
        if fmt in grouped.BITS:
            # The loader promotes channel scales to FP32, but keeps the
            # relative scales and codebook in their respective file dtypes.
            def width(role):
                return {"F32": 4, "F16": 2, "BF16": 2}.get(file.get_slice(tensors[role]).get_dtype(), 1)
            table = 16 * width("levels") if "levels" in tensors else (64 if fmt == grouped.W4 else 0)
            layouts[key].update(relative_bytes=rows * (cols // group) * width("relative"),
                                codebook_bytes=table)
    return layouts, auxiliary
