"""Known ComfyUI split layouts and tiny, versioned OpenMOSS architecture profiles."""

from pathlib import Path

from ..files import read_json, sha256
from .formats import open_header

# Only auto-select a tokenizer whose vocabulary, merges and template we compared
# to the OpenMOSS chat format. No ComfyUI code is imported or executed.
COMFY_QWEN35 = {
    "merges.txt": "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd",
    "tokenizer_config.json": "ce3cbcd05aaa91d20c1605c5c46de4bacfe439c1c0efd8b27e6b5489de968f2c",
    "vocab.json": "af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42",
}


def split_tokenizer(roots, explicit):
    if explicit:
        if (explicit / "tokenizer.json").is_file():
            return None
        if all((explicit / name).is_file() for name in COMFY_QWEN35):
            files = [explicit / name for name in COMFY_QWEN35]
            template = explicit / "chat_template.jinja"
            if template.is_file():
                return [*files, template]
            if read_json(explicit / "tokenizer_config.json").get("chat_template"):
                return files
        return None
    from .scope import allowed

    siblings = {root.parent for root in roots if root.name.lower() == "models" and allowed(root.parent)}
    for folder in sorted(siblings):
        tok = folder / "comfy/text_encoders/qwen35_tokenizer"
        if not tok.is_dir():
            continue
        if all((tok / k).is_file() and sha256(tok / k) == v for k, v in COMFY_QWEN35.items()):
            return [tok / name for name in COMFY_QWEN35]
    return None


def profile(name, files, *, official_shards=False):
    """Use bundled metadata for official shards or a recognized standalone layout."""
    config = Path(__file__).with_name("profiles") / (name + ".json")
    if official_shards:
        return config
    if len(files) != 1 or not files[0].is_file() or files[0].suffix != ".safetensors":
        return None
    aliases, shape = {
        "transformer": (("video_embedder.weight", "diffusion_model.video_embedder.weight",
                         "model.diffusion_model.video_embedder.weight"), [3072, 128]),
        "text_encoder": (("embed_tokens.weight", "language_model.embed_tokens.weight",
                          "model.language_model.embed_tokens.weight", "model.embed_tokens.weight"),
                         [248320, 4096]),
        "vae": (("bn.running_mean", "first_stage_model.bn.running_mean"), [128]),
    }[name]
    with open_header(files[0]) as weights:
        keys = set(weights.keys())
        if any(key in keys and weights.get_slice(key).get_shape() == shape for key in aliases):
            return config
    return None
