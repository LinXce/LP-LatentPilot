"""Read the logical matrix sizes and quantization records without allocating weights."""

import json
import math
import re

from ..files import UserError

# Whole half-warps (butterfly) and at least eight groups per final MMA tile.
# The service and the training worker must agree without importing torch here.
CONVROT_WIDTHS = (3072, 6144, 8192, 16384)


def open_header(path):
    from safetensors import SafetensorError, safe_open

    try:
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


def quantized_headers(file):
    """Return {raw weight name: layout} and auxiliary keys consumed by the layout."""
    keys = set(file.keys())
    layouts, auxiliary = {}, set()

    def record(key):
        view = file.get_slice(key)
        if view.get_dtype() != "U8" or not 0 < math.prod(view.get_shape()) <= 8192:
            raise UserError(f"无效的量化描述 {key}")
        data = json.loads(file.get_tensor(key).tobytes())
        if not isinstance(data, dict):
            raise UserError(f"无效的量化描述 {key}")
        return data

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
        if dtype not in ("I8", "F8_E4M3", "F8_E4M3FN"):
            continue
        shape = view.get_shape()
        if len(shape) != 2 or min(shape) <= 0:
            raise UserError(f"量化投影形状无效 {key}")
        rows, cols = shape
        code = "int8_tensorwise" if dtype == "I8" else "float8_e4m3fn"
        meta = {}
        if base + "comfy_quant" in keys:
            auxiliary.add(base + "comfy_quant")
            meta = record(base + "comfy_quant")
        fmt = meta.get("format", code)
        if fmt != code and not (fmt == "asym_w4a8_int8" and dtype == "I8"):
            raise UserError(f"不支持的量化格式 {key} {fmt}")
        tensors = {}

        def attach(role, name, shapes, base=base, tensors=tensors):
            path = base + name
            if path not in keys or file.get_slice(path).get_shape() not in shapes:
                raise UserError(f"量化辅助张量缺失或形状错误 {path}")
            if file.get_slice(path).get_dtype() not in ("F32", "F16", "BF16", "F8_E4M3", "F8_E4M3FN"):
                raise UserError(f"量化辅助张量精度错误 {path}")
            auxiliary.add(path)
            tensors[role] = path

        if fmt == "asym_w4a8_int8":
            cols *= 2
            group = meta.get("group_size")
            if type(group) is not int or group <= 0 or cols % group:
                raise UserError(f"W4A8 分组无效 {key}")
            attach("relative", "weight_s_rel", [[rows, cols // group]])
            attach("scale", "weight_s_channel", [[rows], [rows, 1]])
            attach("levels", "weight_codebook", [[16]])
        else:
            scale = "scale_weight" if base + "scale_weight" in keys else "weight_scale"
            attach("scale", scale, [[], [1], [1, 1], [rows], [rows, 1]])
        for suffix in ("input_scale", "scale_input"):
            if base + suffix in keys:
                auxiliary.add(base + suffix)
        rotate = meta.get("convrot_groupsize", 256) if meta.get("convrot") else 0
        if (type(rotate) is not int or (rotate and
                (rotate not in (4, 16, 64, 256, 1024) or cols % rotate))):
            raise UserError(f"ConvRot 分组无效 {key}")
        layouts[key] = {"format": fmt, "rotation": rotate, "shape": [rows, cols], "tensors": tensors}
    return layouts, auxiliary
