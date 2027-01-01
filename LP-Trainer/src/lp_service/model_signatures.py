"""Shortlist renamed standalone weights by header. The engine still validates the whole component."""

from collections import defaultdict

from lp_trainer.models.discovery import _variant
from lp_trainer.models.formats import open_header


def signature(header):
    keys = set(header.keys())

    def shape(key):
        for prefix in ("", "model.", "model.language_model.", "language_model.", "net.",
                       "model.diffusion_model.", "diffusion_model.", "first_stage_model."):
            if prefix + key in keys:
                return tuple(header.get_slice(prefix + key).get_shape())
        return ()

    if shape("video_embedder.weight") and shape("text_embedder.proj.weight"):
        return ("moss",), "transformer"
    if shape("llm_adapter.embed.weight") and shape("final_layer.linear.weight"):
        return ("anima",), "transformer"
    if (shape("first.weight") and shape("txtfusion.projector.weight")
            or shape("img_in.weight") and shape("text_fusion.projector.weight")):
        return ("krea2",), "transformer"
    encoder = {(248320, 4096): "moss", (151936, 1024): "anima", (151936, 2560): "krea2"}
    if family := encoder.get(shape("embed_tokens.weight")):
        return (family,), "text_encoder"
    if shape("bn.running_mean") == (128,) and shape("decoder.conv_in.weight"):
        return ("moss",), "vae"
    if (shape("conv1.weight") or shape("quant_conv.weight")) == (32, 32, 1, 1, 1):
        return ("anima", "krea2"), "vae"
    return (), ""


def identify(paths, warnings):
    candidates = defaultdict(lambda: defaultdict(list))
    for index, path in enumerate(paths):
        if index == 64:
            warnings.append("部分文件名不常见，仅检查了前 64 份未知权重头。可缩小扫描范围。")
            break
        try:
            with open_header(path) as header:
                families, part = signature(header)
        except (ValueError, OSError, KeyError, TypeError, OverflowError):
            continue
        for family in families:
            if family == "moss" and part == "transformer":
                family = _variant(str(path)) or "moss"
            candidates[family][part].append(path)
    return candidates
