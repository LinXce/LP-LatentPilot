"""Krea 2's published tensor contract. No model code or GPU needed to check a file."""

import re

from ...files import UserError

DEPTH = 28
WIDTH = 6144
FFN = 16384
KV = 1536
TEXT = 2560
PATCH_CHANNELS = 64
TAPS = tuple(range(2, 36, 3))
TEXT_CONFIG = {
    "model_type": "qwen3_vl_text", "vocab_size": 151936,
    "hidden_size": TEXT, "intermediate_size": 9728, "num_hidden_layers": 36,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "max_position_embeddings": 262144, "rope_theta": 5000000,
    "rope_scaling": {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [24, 20, 20]},
    "rms_norm_eps": 1e-6, "use_cache": False,
}

# Names in the canvas, then the native names of the training and exported modules.
PATHS = {
    "q": "attn.to_q", "k": "attn.to_k", "v": "attn.to_v", "o": "attn.to_out.0",
    "attn_gate": "attn.to_gate", "ffn_gate": "ff.gate", "ffn_up": "ff.up", "ffn_down": "ff.down",
}
TARGETS = {"all": tuple(PATHS), "attention": tuple(PATHS)[:5], "ffn": tuple(PATHS)[5:], "qv": ("q", "v")}


def dimensions(width=WIDTH, ff=FFN, kv=KV):
    """Input, output for each adapter projection. K/V use grouped-query widths."""
    return {
        "q": (width, width), "k": (width, kv), "v": (width, kv), "o": (width, width),
        "attn_gate": (width, width), "ffn_gate": (width, ff),
        "ffn_up": (width, ff), "ffn_down": (ff, width),
    }


def projection(layer, name):
    return f"transformer_blocks.{layer}.{PATHS[name]}"


_CORE = {
    "first": "img_in", "tmlp.0": "time_embed.linear_1", "tmlp.2": "time_embed.linear_2",
    "tproj.1": "time_mod_proj", "txtmlp.0": "txt_in.norm", "txtmlp.1": "txt_in.linear_1",
    "txtmlp.3": "txt_in.linear_2", "txtfusion.projector": "text_fusion.projector",
    "last.norm": "final_layer.norm", "last.linear": "final_layer.linear",
}
_BLOCK = {
    "prenorm": "norm1", "postnorm": "norm2", "attn.qknorm.qnorm": "attn.norm_q",
    "attn.qknorm.knorm": "attn.norm_k", "attn.gate": "attn.to_gate", "attn.wq": "attn.to_q",
    "attn.wk": "attn.to_k", "attn.wv": "attn.to_v", "attn.wo": "attn.to_out.0",
    "mlp.gate": "ff.gate", "mlp.up": "ff.up", "mlp.down": "ff.down",
}
_ORIGINAL = re.compile(r"^(blocks|txtfusion\.(?:layerwise|refiner)_blocks)\.(\d+)\.(.+)$")


def original_projection(name):
    """ComfyUI's Krea model uses the original module paths internally."""
    prefix, index, stem = name.split(".", 2)
    if prefix != "transformer_blocks":
        raise ValueError("不支持的 Krea 2 投影名")
    suffix = next(original for original, value in _BLOCK.items() if value == stem)
    return f"blocks.{index}.{suffix}"


def dit_key(key):
    """Accept original single-file or Diffusers naming. Leave unknown keys for strict validation."""
    key = key.removeprefix("model.diffusion_model.").removeprefix("diffusion_model.")
    if key == "last.modulation.lin":
        return "final_layer.scale_shift_table"
    if m := _ORIGINAL.fullmatch(key):
        section, number, item = m.groups()
        namespace = ("transformer_blocks" if section == "blocks"
                     else section.replace("txtfusion.", "text_fusion."))
        if item == "mod.lin":
            return f"{namespace}.{number}.scale_shift_table"
        stem, _, suffix = item.rpartition(".")
        target = _BLOCK.get(stem, stem)
        return f"{namespace}.{number}.{target}." + ("weight" if suffix == "scale" else suffix)
    stem, _, suffix = key.rpartition(".")
    if stem in _CORE:
        return _CORE[stem] + "." + ("weight" if suffix == "scale" else suffix)
    return key


def stage_conditioning(name):
    return name.startswith(("time_embed.", "time_mod_proj.")) or name == "time_mod_proj"


def dit_shapes():
    shapes = {
        "final_layer.scale_shift_table": (2, WIDTH), "final_layer.norm.weight": (WIDTH,),
        "txt_in.norm.weight": (TEXT,), "text_fusion.projector.weight": (1, len(TAPS)),
    }
    for layer, incoming, outgoing in (
        ("img_in", PATCH_CHANNELS, WIDTH), ("final_layer.linear", WIDTH, PATCH_CHANNELS),
        ("time_embed.linear_1", 256, WIDTH), ("time_embed.linear_2", WIDTH, WIDTH),
        ("time_mod_proj", WIDTH, 6 * WIDTH), ("txt_in.linear_1", TEXT, WIDTH),
        ("txt_in.linear_2", WIDTH, WIDTH),
    ):
        shapes[layer + ".weight"] = outgoing, incoming
        shapes[layer + ".bias"] = (outgoing,)

    for section, depth, width, ff, kv in (
        ("transformer_blocks", DEPTH, WIDTH, FFN, KV),
        ("text_fusion.layerwise_blocks", 2, TEXT, 6912, TEXT),
        ("text_fusion.refiner_blocks", 2, TEXT, 6912, TEXT),
    ):
        for index in range(depth):
            root = f"{section}.{index}."
            if section == "transformer_blocks":
                shapes[root + "scale_shift_table"] = 6, width
            for name, (cols, rows) in dimensions(width, ff, kv).items():
                shapes[root + PATHS[name] + ".weight"] = rows, cols
            for norm in ("norm1", "norm2", "attn.norm_q", "attn.norm_k"):
                shapes[root + norm + ".weight"] = (128 if norm.startswith("attn.") else width,)
    return shapes


def text_shapes():
    shapes = {"embed_tokens.weight": (151936, TEXT), "norm.weight": (TEXT,)}
    for layer in range(TEXT_CONFIG["num_hidden_layers"]):
        prefix = f"layers.{layer}."
        for name, shape in (
            ("input_layernorm", (TEXT,)), ("post_attention_layernorm", (TEXT,)),
            ("mlp.gate_proj", (9728, TEXT)), ("mlp.up_proj", (9728, TEXT)),
            ("mlp.down_proj", (TEXT, 9728)), ("self_attn.k_norm", (128,)), ("self_attn.q_norm", (128,)),
            ("self_attn.q_proj", (4096, TEXT)), ("self_attn.k_proj", (1024, TEXT)),
            ("self_attn.v_proj", (1024, TEXT)), ("self_attn.o_proj", (TEXT, 4096)),
        ):
            shapes[prefix + name + ".weight"] = shape
    return shapes


def validate_fast_int8(part, storage):
    packed = {}
    for source, layout in part.get("quantization", {}).items():
        key = dit_key(source)
        if key.startswith("transformer_blocks."):
            packed[key] = layout["format"]
    for block in range(DEPTH):
        for name in PATHS:
            key = projection(block, name) + ".weight"
            fmt = packed.get(key)
            if fmt == "int8_tensorwise" or (fmt is None and storage == "int8"):
                continue
            raise UserError("Krea 2 的 INT8 加速需要所有主块投影为 INT8。浮点底模可设 "
                            "runtime.base_storage = 'int8'，其他量化权重请使用 BF16 加速")
