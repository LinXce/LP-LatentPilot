"""Anima official split files, plus the two independent tokenizer sources."""

from ...files import UserError
from ...models import grouped
from ...models.formats import FP8_DTYPES, FP8_FORMATS, mark_plain_fp8
from ...models.nvfp4_headers import normalize as normalize_nvfp4
from ...models.inputs import _headers
from ...models.projection_storage import source_counts
from ...models.qwen_vae_spec import check_headers
from .spec import BASE, QWEN_DEPTH, TARGETS, adapter_shapes, dit_shapes, path, qwen_shapes

# Names below the LP cache are independent of each upstream repository layout.
_QWEN = {"repo_id": "Qwen/Qwen3-0.6B-Base", "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"}
REPO = {
    "id": "circlestone-labs/Anima",
    "revision": "1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101",
    "files": {
        "transformer/anima-base-v1.0.safetensors": {
            "filename": "split_files/diffusion_models/anima-base-v1.0.safetensors",
            "size": 4182218328, "sha256": "bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",
        },
        "text_encoder/qwen_3_06b_base.safetensors": {
            "filename": "split_files/text_encoders/qwen_3_06b_base.safetensors",
            "size": 1192135096, "sha256": "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
        },
        "vae/qwen_image_vae.safetensors": {
            "filename": "split_files/vae/qwen_image_vae.safetensors",
            "size": 253806246, "sha256": "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
        },
        "tokenizer/qwen3/vocab.json": {
            **_QWEN, "filename": "vocab.json", "size": 2776833,
            "git": "4783fe10ac3adce15ac8f358ef5462739852c569",
        },
        "tokenizer/qwen3/merges.txt": {
            **_QWEN, "filename": "merges.txt", "size": 1671853,
            "git": "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
        },
        "tokenizer/qwen3/tokenizer_config.json": {
            **_QWEN, "filename": "tokenizer_config.json", "size": 9678,
            "git": "6a3829ee9491f36113e64df37573be81df0366f5",
        },
        "tokenizer/t5/tokenizer.json": {
            "repo_id": "google-t5/t5-small", "revision": "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
            "filename": "tokenizer.json", "size": 1389353,
            "git": "41911369be79611d82d152725113e66206bd7b79",
        },
    },
}
WEIGHTS = {
    "transformer": ("anima-base-v1.0.safetensors", "anima_baseV10.safetensors", "anima-base*.safetensors"),
    "text_encoder": ("qwen_3_06b_base.safetensors", "anima_baseV10_txt.safetensors", "qwen3_06b.safetensors"),
    "vae": ("qwen_image_vae.safetensors", "qwen_image_vae_bf16.safetensors"),
}
TOKENIZERS = {
    **{f"tokenizer/qwen3/{name}": tuple(f"{folder}/{name}" for folder in (
        "qwen3", "qwen3_06b", "qwen25_tokenizer", "qwen3_tokenizer"
    )) for name in ("vocab.json", "merges.txt", "tokenizer_config.json")},
    "tokenizer/t5/tokenizer.json": ("t5/tokenizer.json", "t5_old/tokenizer.json", "t5_tokenizer/tokenizer.json"),
}


def canonical(part, key):
    if part == "transformer":
        for prefix in ("model.diffusion_model.", "diffusion_model.", "net."):
            key = key.removeprefix(prefix)
    elif part == "text_encoder":
        key = key.removeprefix("model.")
    elif part == "vae":
        key = key.removeprefix("first_stage_model.")
    return key


PROJECTION_KEYS = frozenset(path(i, name) + ".weight" for i in range(BASE.depth) for name in TARGETS["all"])


def storage_projection(raw):
    return canonical("transformer", raw) in PROJECTION_KEYS


def inspect(part, paths):
    if part == "tokenizer":
        from .tokens import validate

        validate(paths)
        return {"config": {"type": "qwen3_t5"}}
    if part == "transformer":
        shapes = dit_shapes() | adapter_shapes()
        config = {
            "num_layers": BASE.depth, "num_heads": BASE.heads, "dim": BASE.width,
            "ffn_dim": 4*BASE.width, "text_dim": BASE.text, "latent_channels": BASE.channels,
        }
    elif part == "text_encoder":
        shapes = qwen_shapes()
        config = {"model_type": "qwen3", "hidden_size": BASE.text, "num_hidden_layers": QWEN_DEPTH}
    elif part == "vae":
        headers, _, _ = _headers(paths, None)
        return {"config": check_headers(headers), "quantization": {}, "auxiliary": []}
    else:
        raise UserError(f"Anima 未知模型组件 {part}")
    headers, quant, aux = _headers(paths, None)
    info = {}
    if part == "transformer":
        normalize_nvfp4(paths, headers, quant, aux)
        mark_plain_fp8(headers, quant, storage_projection)
        info["projection_formats"] = source_counts(headers, quant, storage_projection)
    elif part == "text_encoder":
        from ...models.text_storage import inspect_text

        info["text_projection_formats"] = inspect_text(headers, quant)
    seen = set()
    for raw, (shape, dtype) in headers.items():
        key = canonical(part, raw)
        if key in seen:
            raise UserError(f"Anima {part} 投影重复 {key}")
        if dtype == "QUANT":
            fmt = quant[raw]["format"]
            dit = (part == "transformer" and key in PROJECTION_KEYS
                   and fmt in ("int8_tensorwise", *FP8_FORMATS, *grouped.BITS, "nvfp4"))
            text = (part == "text_encoder" and key.startswith("layers.") and len(shape) == 2
                    and fmt in ("int8_tensorwise", *FP8_FORMATS, *grouped.BITS))
            if not (dit or text):
                raise UserError(f"Anima {part} 不支持量化此投影 {raw}")
        elif (dtype not in {"F32", "F16", "BF16"}
              and not (part == "transformer" and dtype in FP8_DTYPES and not key.startswith("llm_adapter."))):
            raise UserError(f"Anima {part} 不支持权重精度 {dtype}，请检查 {raw}")
        if key == "lm_head.weight" and part == "text_encoder":
            expected = shapes["embed_tokens.weight"]
        else:
            expected = shapes.get(key)
        if tuple(shape) != expected:
            raise UserError(f"Anima {part} 权重不匹配 {raw}，实际形状 {shape}")
        seen.add(key)
    if missing := shapes.keys() - seen:
        raise UserError(f"Anima {part} 缺少张量 {', '.join(sorted(missing)[:3])}")
    return {"config": config, "quantization": quant, "auxiliary": aux, **info}
