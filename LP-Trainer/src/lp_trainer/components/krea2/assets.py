"""Local Krea 2 assets plus immutable fallback addresses for the official components."""

from ...files import UserError
from ...models import grouped
from ...models.formats import FP8_DTYPES, FP8_FORMATS, mark_plain_fp8
from ...models.inputs import _headers, canonical_key
from ...models.projection_storage import source_counts
from .spec import (
    DEPTH,
    FFN,
    PATCH_CHANNELS,
    TEXT_CONFIG,
    WIDTH,
    dit_key,
    dit_shapes,
    text_shapes,
)
from .tokens import tokenizer

# Official RAW has a separate community license. Its gated URL is never replaced
# with an unofficial mirror, nor is an unrelated diffusion weight auto-selected.
REPO = {
    "id": "krea/Krea-2-Raw",
    "revision": "6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603",
    "files": {
        "transformer/raw.safetensors": {
            "filename": "raw.safetensors", "size": 26283332608,
            "sha256": "f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7",
        },
        "text_encoder/qwen3vl_4b_bf16.safetensors": {
            "repo_id": "Comfy-Org/Qwen3-VL",
            "revision": "6676014092425d9eb192d4f2974b5f04d5d6ca02",
            "filename": "text_encoders/qwen3vl_4b_bf16.safetensors", "size": 8875719384,
            "sha256": "36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34",
        },
        "tokenizer/tokenizer.json": {
            "repo_id": "Qwen/Qwen3-VL-4B-Instruct",
            "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
            "filename": "tokenizer.json", "size": 7032403,
            "git": "c6cc1014128b19d1fc46b1d30a23e3b1d35db421",
        },
        "vae/qwen_image_vae.safetensors": {
            "repo_id": "Comfy-Org/Qwen-Image",
            "revision": "1f12b17be14c89b026c51a91d67c32f84bb047bc",
            "filename": "split_files/vae/qwen_image_vae.safetensors", "size": 253806246,
            "sha256": "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
        },
    },
}
WEIGHTS = {
    "transformer": ("krea2_raw.safetensors", "raw.safetensors", "Krea-2-Raw"),
    "text_encoder": ("qwen3vl_4b_bf16.safetensors", "Qwen3-VL-4B-Instruct",
                     "qwen3vl_4b.safetensors", "qwen3vl_4b_fp8_scaled.safetensors"),
    "vae": ("qwen_image_vae.safetensors",),
}
TOKENIZERS = {"tokenizer/tokenizer.json": ("Qwen3-VL-4B-Instruct/tokenizer.json", "tokenizer.json")}


def _canonical(name, key):
    return dit_key(key) if name == "transformer" else canonical_key("text_encoder", key)


def _packable(key):
    return key.startswith(("transformer_blocks.", "text_fusion.")) and (".attn.to_" in key or ".ff." in key)


def storage_projection(raw):
    key = dit_key(raw)
    return key.startswith("transformer_blocks.") and _packable(key) and key.endswith(".weight")


def check_headers(name, headers, quantization):
    if name == "vae":
        from ...models.qwen_vae_spec import check_headers as check_vae

        return check_vae(headers)
    dit = name == "transformer"
    expected = dit_shapes() if dit else text_shapes()
    seen = set()
    for raw, (shape, dtype) in headers.items():
        key = _canonical(name, raw)
        if key is None:  # Qwen vision tower / output head are not text inputs.
            continue
        if key in seen:
            raise UserError(f"Krea 2 的 {name} 存在重复映射 {key}")
        if dtype not in {"F32", "F16", "BF16", "QUANT"} and not (dit and dtype in FP8_DTYPES):
            raise UserError(f"Krea 2 暂不支持 {name} 的 {dtype} 存储格式，请使用浮点或带完整量化元数据的权重")
        if dtype == "QUANT" and dit and (
            not _packable(key) or quantization[raw]["format"] not in ("int8_tensorwise", *FP8_FORMATS, *grouped.BITS, "nvfp4")
        ):
            raise UserError(f"Krea 2 不支持量化该投影 {raw}")
        if dtype == "QUANT" and not dit and (
            len(shape) != 2 or (key == "embed_tokens.weight" and "relative" in quantization[raw]["tensors"])
        ):
            raise UserError(f"Qwen3-VL 不支持量化该参数 {raw}")
        dims = (6, WIDTH) if key.endswith(".scale_shift_table") and shape == [6 * WIDTH] else tuple(shape)
        if key not in expected or dims != expected[key]:
            raise UserError(f"Krea 2 的 {name} 权重 {raw} 维度 {shape} 不匹配，预期 {expected.get(key)}")
        seen.add(key)
    if missing := expected.keys() - seen:
        raise UserError(f"Krea 2 的 {name} 缺少权重 {', '.join(sorted(missing)[:3])}")
    if not dit:
        return TEXT_CONFIG.copy()
    return {"_class_name": "Krea2Transformer2DModel", "num_layers": DEPTH, "dim": WIDTH, "ffn_dim": FFN,
            "latent_channels": PATCH_CHANNELS, "text_dim": WIDTH, "num_heads": 48}


def inspect(name, paths):
    if name == "tokenizer":
        tokenizer(paths)
        return {}
    headers, quant, aux = _headers(paths, None)
    info = {}
    if name == "transformer":
        from ...models.nvfp4_headers import normalize

        normalize(paths, headers, quant, aux)
        mark_plain_fp8(headers, quant, lambda raw: _packable(dit_key(raw)))
        info["projection_formats"] = source_counts(headers, quant, storage_projection)
    elif name == "text_encoder":
        from ...models.text_storage import inspect_text

        info["text_projection_formats"] = inspect_text(headers, quant)
    config = check_headers(name, headers, quant)
    return {"config": config, "quantization": quant, "auxiliary": aux, **info}
