"""Static Anima Base tensor contract. No model code or torch during a dry check."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Dimensions:
    depth: int = 28
    width: int = 2048
    heads: int = 16
    text: int = 1024
    modulation: int = 256
    channels: int = 64  # 2x2 groups of Wan's 16 latent channels


BASE = Dimensions()
QWEN_DEPTH = 28
SELF = ("q", "k", "v", "o")
CROSS = tuple(f"cross_{key}" for key in SELF)
FFN = ("ffn_up", "ffn_down")
TARGETS = {
    "all": SELF + CROSS + FFN,
    "attention": SELF + CROSS,
    "self_attention": SELF,
    "cross_attention": CROSS,
    "ffn": FFN,
}


def path(index, name):
    if name in FFN:
        suffix = "mlp.layer1" if name == "ffn_up" else "mlp.layer2"
    else:
        attention = "cross_attn" if name in CROSS else "self_attn"
        key = name.removeprefix("cross_")
        projection = "output" if key == "o" else key
        suffix = f"{attention}.{projection}_proj"
    return f"blocks.{index}.{suffix}"


def projections(spec=BASE):
    d = spec.width
    return {
        **dict.fromkeys(SELF + ("cross_q", "cross_o"), (d, d)),
        **dict.fromkeys(("cross_k", "cross_v"), (spec.text, d)),
        "ffn_up": (d, 4*d), "ffn_down": (4*d, d),
    }


def stage_conditioning(name):
    return ".adaln_modulation" in name or name.startswith("t_embedder.")


def dit_shapes(spec=BASE):
    d, r = spec.width, spec.modulation
    shapes = {
        "x_embedder.proj.1.weight": (d, spec.channels + 4),
        "t_embedder.1.linear_1.weight": (d, d),
        "t_embedder.1.linear_2.weight": (3*d, d),
        "t_embedding_norm.weight": (d,),
        "final_layer.adaln_modulation.1.weight": (r, d),
        "final_layer.adaln_modulation.2.weight": (2*d, r),
        "final_layer.linear.weight": (spec.channels, d),
    }
    for i in range(spec.depth):
        for name, (src, dst) in projections(spec).items():
            shapes[path(i, name) + ".weight"] = (dst, src)
        for branch in ("self_attn", "cross_attn", "mlp"):
            prefix = f"blocks.{i}."
            shapes[f"{prefix}adaln_modulation_{branch}.1.weight"] = (r, d)
            shapes[f"{prefix}adaln_modulation_{branch}.2.weight"] = (3*d, r)
            if branch != "mlp":
                for qk in ("q", "k"):
                    shapes[f"{prefix}{branch}.{qk}_norm.weight"] = (d // spec.heads,)
    return shapes


def adapter_shapes():
    """The six frozen text conditioning blocks reside in the DiT checkpoint."""
    d = BASE.text
    shapes = {
        "embed.weight": (32128, d), "norm.weight": (d,),
        "out_proj.weight": (d, d), "out_proj.bias": (d,),
    }
    for i in range(6):
        prefix = f"blocks.{i}."
        for branch in ("self_attn", "cross_attn", "mlp"):
            shapes[f"{prefix}norm_{branch}.weight"] = (d,)
            if branch != "mlp":
                for v in SELF:
                    shapes[f"{prefix}{branch}.{v}_proj.weight"] = (d, d)
                for v in ("q", "k"):
                    shapes[f"{prefix}{branch}.{v}_norm.weight"] = (64,)
        for layer, src, dst in ((0, d, d*4), (2, d*4, d)):
            shapes[f"{prefix}mlp.{layer}.weight"] = (dst, src)
            shapes[f"{prefix}mlp.{layer}.bias"] = (dst,)
    return {"llm_adapter." + key: size for key, size in shapes.items()}


def qwen_shapes():
    d = BASE.text
    shapes = {"embed_tokens.weight": (151936, d), "norm.weight": (d,)}
    for i in range(QWEN_DEPTH):
        prefix = f"layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            shapes[f"{prefix}{name}.weight"] = (d,)
        for name, rows in (("k", d), ("q", 2*d), ("v", d)):
            shapes[f"{prefix}self_attn.{name}_proj.weight"] = (rows, d)
        shapes[f"{prefix}self_attn.o_proj.weight"] = (d, 2*d)
        for name in ("q", "k"):
            shapes[f"{prefix}self_attn.{name}_norm.weight"] = (128,)
        for name in ("up", "gate"):
            shapes[f"{prefix}mlp.{name}_proj.weight"] = (3*d, d)
        shapes[f"{prefix}mlp.down_proj.weight"] = (d, 3*d)
    return shapes
