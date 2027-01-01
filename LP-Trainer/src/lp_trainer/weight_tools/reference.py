"""Resolve names against model components. No executable code is read from a weight file."""

from dataclasses import dataclass
from functools import lru_cache

from ..components.registry import REGISTRY
from ..files import UserError


@dataclass
class Reference:
    model: object
    shapes: dict
    aliases: dict
    comfy: set
    export: dict


def _build(model, config=None):
    aliases, comfy, export = {}, set(), {}
    shapes = model.reference_shapes(config)
    for key in shapes:
        original = model.comfy_projection(key)
        flat = key.replace(".", "_")
        unet = "lora_unet_" + original.replace(".", "_")
        direct = "diffusion_model." + key
        export[key] = {"engine": model.export_prefix(key), "comfy": direct, "unet": unet}
        # Diffusers, PEFT, LP and common Kohya variants. Resolve by a complete
        # reference name; underscores inside module names are not delimiters.
        forms = {key, original, unet, direct, "lora_unet_" + flat, "lycoris_" + flat,
                 "diffusion_model." + original, "transformer." + key,
                 "model.diffusion_model." + key, "base_model.model." + key,
                 "base_model.model.transformer." + key, "lora_transformer_" + flat}
        compatible = {unet, direct, "diffusion_model." + original}
        if model.architecture in ("moss_image", "krea2"):
            compatible.add(key)
        if model.architecture == "krea2":
            compatible.update(("transformer." + key, "lycoris_" + flat))
            if key.endswith(".to_out.0"):
                short = key[:-2]
                compatible.update((short, "diffusion_model." + short, "transformer." + short,
                                   "lycoris_" + short.replace(".", "_")))
        for alias in forms | compatible:
            if aliases.setdefault(alias, key) != key:
                raise UserError("投影名称存在歧义，无法核对权重")
        comfy.update(compatible)
    return Reference(model, shapes, aliases, comfy, export)


@lru_cache(maxsize=16)
def standard(model_id):
    return _build(REGISTRY.get(model_id))


def _declaration(meta):
    # Exact identifiers only. A user-provided title or path can contain
    # several family names and cannot distinguish two shared architectures.
    known = {name.casefold(): m.id for m in REGISTRY.models.values() for name in (m.id, m.label)}
    names = (meta.get("base_model", ""), meta.get("ss_base_model_version", ""))
    declarations = [known[name.strip().casefold()] for name in names if name.strip().casefold() in known]
    model = REGISTRY.pairs.get((meta.get("architecture"), meta.get("variant")))
    if model:
        declarations.append(model.id)
    return list(dict.fromkeys(declarations))


def identify(layers, metadata, target, config):
    refs = {k: standard(k) for k in REGISTRY.models}
    if target and target not in refs:
        raise UserError("未识别目标底模")
    if config is not None:
        if not target or refs[target].model.architecture != "moss_image":
            raise UserError("训练记录与模型规格不一致")
        # Recorded training profiles are small scalar descriptors. Never let
        # an edited resolved.json create an unbounded layout.
        for key in ("dim", "ffn_dim", "num_layers"):
            cap = 4096 if key == "num_layers" else 2**24
            if type(config.get(key)) is not int or not 0 < config[key] <= cap:
                raise UserError("记录的模型结构不完整，请改用标准结构核对")
        for key, ref in refs.items():
            if ref.model.architecture == "moss_image":
                refs[key] = _build(ref.model, config)

    declarations = _declaration(metadata)
    declared = declarations[0] if declarations else ""

    def counts(ref):
        names = [ref.aliases.get(layer.prefix) for layer in layers]
        matching = sum(key is not None and ref.shapes[key] == layer.shape for key, layer in zip(names, layers, strict=True))
        return sum(key is not None for key in names), matching

    scores = {key: counts(ref) for key, ref in refs.items()}
    top = max(scores.values(), default=(0, 0))
    candidates = [key for key, score in scores.items() if score == top and score[0]]
    family = {refs[k].model.architecture for k in candidates}
    if declared:
        inferred, basis = declared, "metadata"
    elif len(candidates) == 1 and top[0] == len(layers):
        inferred, basis = candidates[0], "layers"
    else:
        inferred, basis = "", "family" if len(family) == 1 and top[0] == len(layers) else "unknown"
    selected = target or inferred or (candidates[0] if basis == "family" else "")
    ref = refs.get(selected)
    return ref, {"declared": declared, "declarations": declarations,
                 "inferred": inferred, "basis": basis, "candidates": candidates,
                 "architecture": next(iter(family)) if len(family) == 1 else "",
                 "target": selected, "reference": "run" if config is not None else "standard",
                 "family_only": not target and basis == "family"}
