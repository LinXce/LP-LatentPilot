"""Validate resolved model files without loading PyTorch or user model code."""

from ..files import UserError, read_json
from .discovery import index_files, plan_models
from .formats import FP8_DTYPES, mark_plain_fp8, open_header, quantized_headers, vae_key
from .inventory import inventory
from .nvfp4_headers import normalize as normalize_nvfp4
from .projection_storage import source_counts
from .text_storage import canonical as text_key, inspect_text
from .tokenizer import validate as validate_tokenizer


def _local_preflight(plan):
    """Catch broken local weights before requesting any missing large files."""
    for name, paths in plan.sources.items():
        if name == "tokenizer":
            validate_tokenizer(paths, partial=True)
            continue
        config, *files = paths
        available = []
        for path in files:
            if not path.is_file():
                continue
            spec = plan.pinned.get(path)
            if spec and path.stat().st_size != spec["size"]:
                raise UserError(f"本地分片大小不符，取消自动下载 {path}")
            if path.suffix == ".safetensors":
                available.append(path)
        if not available:
            continue
        headers, quant, auxiliary = _headers(available, None)
        if name == "transformer":
            normalize_nvfp4(available, headers, quant, auxiliary)
        if config.is_file() and all(p.is_file() for p in files):
            _check_headers(name, read_json(config), headers)


def _headers(files, index):
    headers, actual, layouts, auxiliary = {}, {}, {}, set()
    for file in files:
        with open_header(file) as weights:
            quant, aux = quantized_headers(weights)
            layouts.update(quant)
            auxiliary.update(aux)
            for key in weights.keys():
                if key in actual:
                    raise UserError(f"重复张量 {key}，文件 {file}")
                actual[key] = file.name
                if key in aux:
                    continue
                view = weights.get_slice(key)
                headers[key] = ((quant[key]["shape"], "QUANT") if key in quant else
                                (view.get_shape(), view.get_dtype()))
    if index and actual != index[0]:
        raise UserError(f"分片键与索引不匹配 {index[1]}")
    return headers, layouts, sorted(auxiliary)


def canonical_key(component: str, name: str) -> str | None:
    if component == "transformer":
        return name.removeprefix("model.diffusion_model.").removeprefix("diffusion_model.")
    if component == "text_encoder":
        return text_key(name)
    return vae_key(name)


def _check_headers(name, conf, headers):
    table = {}
    for key, info in headers.items():
        mapped = canonical_key(name, key)
        if mapped is None:
            continue
        if mapped in table:
            raise UserError(f"{name} 重复映射 {mapped}")
        if info[1] == "QUANT":
            if (name == "vae" or (name == "transformer"
                    and not (mapped.startswith("layers.") and ".proj." in mapped))):
                raise UserError(f"{name} 不支持量化此投影 {mapped}")
        elif (info[1] not in ("BF16", "F32", "F16", "I64")
              and not (name == "transformer" and info[1] in FP8_DTYPES)):
            raise UserError(f"{name} 不支持的精度或量化格式 {info[1]} {mapped}")
        table[mapped] = info

    def shape(key, dims):
        if key not in table or table[key][0] != dims:
            raise UserError(f"{name} 的 {key} 缺失或形状不符，预期 {dims}")

    if name == "transformer":
        if conf.get("_class_name") != "MOSSImageTransformer":
            raise UserError("仅支持 MOSSImageTransformer 配置")
        d, n, f = conf["dim"], conf["num_layers"], conf["ffn_dim"]
        shape("video_embedder.weight", [d, conf["latent_channels"]])
        shape("text_embedder.proj.weight", [d, conf["text_dim"]])
        for layer in range(n):
            prefix = f"layers.{layer}.proj."
            if prefix + "qkv.weight" in table:
                shape(prefix + "qkv.weight", [3 * d, d])
                if any(prefix + k + ".weight" in table for k in "qkv"):
                    raise UserError(f"第 {layer} 层同时存在分开和融合的 QKV")
            else:
                for k in "qkv":
                    shape(prefix + k + ".weight", [d, d])
            shape(prefix + "o.weight", [d, d])
            shape(prefix + "ffn_down.weight", [d, f])
            shape(prefix + "ffn_up_gate.weight", [2 * f, d])
    elif name == "text_encoder":
        if conf.get("model_type") not in {"qwen3_5", "qwen3_5_text"}:
            raise UserError("需要 Qwen3.5 文本编码器配置")
        cfg = conf.get("text_config", conf)
        shape("embed_tokens.weight", [cfg["vocab_size"], cfg["hidden_size"]])
        shape("norm.weight", [cfg["hidden_size"]])
    else:
        if conf.get("_class_name") != "AutoencoderKLFlux2":
            raise UserError("需要 AutoencoderKLFlux2 的 VAE 配置")
        widths = [table[f"decoder.up_blocks.{i}.resnets.0.conv1.weight"][0][0]
                  for i in reversed(range(len(conf["block_out_channels"])))]
        if widths != conf.get("decoder_block_out_channels") and widths != conf["block_out_channels"]:
            raise UserError(f"不兼容的 Flux2 解码器通道 {widths}")
        # A standalone full Flux2 decoder has 512 channels. MOSS also ships
        # a compact 384-channel decoder with the same encoder interface.
        conf["decoder_block_out_channels"] = widths
        shape("decoder.conv_in.weight", [widths[-1], conf["latent_channels"], 3, 3])
        shape("bn.running_mean", [conf["latent_channels"] * 4])
        shape("bn.running_var", [conf["latent_channels"] * 4])


def storage_projection(raw):
    key = canonical_key("transformer", raw)
    return key.startswith("layers.") and ".proj." in key and key.endswith(".weight")


def inspect_part(name, paths):
    if name == "tokenizer":
        return {"directory": str(paths[0].parent) if len({p.parent for p in paths}) == 1 else ""}
    cfg = read_json(paths[0])
    shards = [p for p in paths if p.suffix == ".safetensors"]
    index = next(((index_files(p), p) for p in paths if p.name.endswith(".index.json")), None)
    headers, layouts, auxiliary = _headers(shards, index)
    projection_info = {}
    if name == "transformer":
        normalize_nvfp4(shards, headers, layouts, auxiliary)
        mark_plain_fp8(headers, layouts, storage_projection)
        projection_info["projection_formats"] = source_counts(headers, layouts, storage_projection, split_qkv=True)
    elif name == "text_encoder":
        projection_info["text_projection_formats"] = inspect_text(headers, layouts)
    _check_headers(name, cfg, headers)
    return {"config": cfg, "shards": [str(path) for path in shards],
            "quantization": layouts, "auxiliary": auxiliary, **projection_info}


def describe(model: dict, *, full: bool, variant="base", acquire=False, emit=None, plan=None) -> dict:
    """Resolve once. Stage workers use only the exact files recorded in resolved.json."""
    plan = plan or plan_models(model, variant)
    emit = emit or (lambda *args, **kwargs: None)
    if plan.missing:
        emit("model_plan", **plan.summary())
        if acquire and not plan.strict:
            _local_preflight(plan)
    plan.ensure(acquire, emit)

    parts = inventory(plan, full, emit, inspect_part)
    dit, enc = parts["transformer"]["config"], parts["text_encoder"]["config"]
    validate_tokenizer(plan.sources["tokenizer"], vocab_size=enc.get("text_config", enc)["vocab_size"])
    if (dit["text_dim"] != enc.get("text_config", enc)["hidden_size"]
            or dit["latent_channels"] != parts["vae"]["config"]["latent_channels"] * 4):
        raise UserError("DiT、VAE 与文本编码器的特征维度不一致")
    return parts
