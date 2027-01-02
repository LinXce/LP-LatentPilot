"""Versioned execution contracts for snapshots, full resumes and staged workers."""

import re
from copy import deepcopy
from importlib import metadata

from . import __version__
from .components import registry
from .config_fields import fields_for
from .data.size import normalize_size
from .data.slider_options import SLIDER_DEFAULTS
from .data.tokens import token_limit_key
from .files import UserError, fingerprint
from .optimizer_spec import MUON_DEFAULTS

# Revisions change only when the respective behavior or tensor layout changes.
# The package version records provenance and cannot establish compatibility alone.
EXECUTION = "deterministic-v2"
# Execution identifiers are persisted in checkpoints. Do not infer compatibility
# by prefix or treat the default execution as the only resumable one.
EXECUTIONS = {"deterministic": EXECUTION, "fast_bf16": "fast_bf16-v1", "fast_int8": "fast_int8-v1"}
IDENTITY_SCHEMA = 1
_LEGACY_FIELDS = {"version", "environment", "execution", "settings", "data", "components"}
_LEGACY = {
    "0.1.0.dev1": _LEGACY_FIELDS,
    "0.1.0.dev2": _LEGACY_FIELDS | {"base_model"},
}
_LEGACY_MODELS = ("moss_image_base", "moss_image_sft")


def input_identity(samples, tags):
    # Token lengths are derived from the separately pinned tokenizer after scanning.
    if samples and "text_tokens" in samples[0]:
        samples = [{k:v for k,v in row.items() if k not in ("text_tokens", "source_tokens", "budget_text", "image_tokens")}
                   for row in samples]
    return fingerprint([tags, samples])


def actual_hashes(parts):
    return {entry["path"]: entry["sha256"] for part in parts.values() for entry in part["files"]}


def measured_inputs(data, hashes, adapter_sources, resume):
    """A path is not a model or dataset identity. Reuse the digests from preflight."""
    return fingerprint([data, hashes, adapter_sources, resume])


def environment():
    return {k: metadata.version(k) for k in ("torch", "transformers", "diffusers",
                                             "pillow", "safetensors", "numpy")}


OPTIONAL_DEFAULTS = {
    "sample": {"enabled": True},
    "data": {**SLIDER_DEFAULTS, "bucket_step": 0, "validation_only": False, "validation_split": 0., "validation_seed": 42,
             "validation_every": 100, "validation_limit": 0, "sampling_share": 0, "edits": [],
             "mask_directory": "", "mask_invert": False, "mask_floor": 0., "regularization": "off"},
    "output": {"precision": "bf16", "export_ema": True, "dora_format": "comfy"},
    "lora": {"rank_dropout": 0., "module_dropout": 0., "groups": [], "up_lr_ratio": 1., "mod_rank": 0, "mod_alpha": 0.,
             "block_lr": [], "block_ranks": [], "dora": False, "dora_lr_ratio": 1.,
             "projections": [], "down_init": "kaiming", "svd_solver": "auto", "svd_slice": 0,
             "svd_slice_count": 0, "svd_drop_loud": 0, "channel_mean": "", "channel_stats": "",
             "calibration_samples": 8},
    "runtime": {"low_vram": False, "vram_budget_gib": 0.0, "vae_encode_cpu": False, "vae_batch_size": 1,
                "text_encoder_batch_size": 1, "prefetch_batches": 0,
                "activation_cache_mib": -1, "adaptive_cache": False, "adaptive_cache_policy": "balanced",
                "auto_checkpoint": False,
                "kernel_mode": "auto", "reuse_base": True,
                "kernel_profile": False, "nvfp4_backward": False, "int8_gemm": "auto", "lora_forward": "auto",
                "lora_backward": "auto", "lora_down": "legacy", "lora_int8_projections": [],
                "moss_flash_varlen": False, "async_activation_offload": False, "moss_fp32_residual": False,
                "moss_residual_rotation": False, "moss_frozen_ffn": False, "moss_gate_gradient": False,
                "moss_residual_fusion": False, "moss_cache_policy": "legacy", "moss_tile_order": False,
                "moss_single_attention": False, "moss_lokr_backward": False,
                "moss_input_fusion": False, "moss_int8_split": False, "ffn_chunk_rows": -1, "ffn_gate_cache": True,
                "weight_prefetch": "auto", "attention_backend": "auto", "norm_rope": "auto",
                "lokr_mix": "auto", "lokr_projection": "auto", "int8_decode": "auto",
                "convrot": "auto", "fp8_decode": "auto", "fp8_gemm": "off",
                "grouped_gemm": "off", "nvfp4_forward": False},
    "training": {"moss_clean_end": "off", "moss_clean_min": .12, "moss_clean_max": .38,
                 "moss_clean_window": 64, "moss_loss_by_noise": False, "moss_residual_interval": 0,
                 "stages": [], "stage_optimizer": "restart",
                 "extra_steps": 0, "checkpoint_every": -1, "checkpoint_every_epochs": -1, "checkpoint_at_end": True,
                 "checkpoint_minutes": 0, "checkpoint_keep": 0, "checkpoint_reserve_gib": 0.,
                 "adapter_precision": "auto", "warmup_start_ratio": 0., "hold_steps": 0,
                 "lr_cycles": 2, "lr_power": 1., "warmup_ratio": 0., "dynamic_batch_size": False, "max_batch_tokens": 0, "token_bucketing": False,
                 "drop_last": False, "gradient_every": 0, "gradient_top_k": 3,
                 "beta1": 0.9, "beta2": -1., "eps": 0., "momentum": 0.95, "nesterov": True,
                 "ns_steps": 5, "adjust_lr_fn": "match_rms_adamw", "muon_batch": True,
                 "muon_update": "auto", "adamw_update": "auto", **MUON_DEFAULTS,
                 "adafactor_clip_threshold": 1., "prodigy_d_coef": 1.,
                 "prodigy_bias_correction": True, "prodigy_safeguard_warmup": True},
    "lokr": {"projections": [], "rank_dropout": 0., "module_dropout": 0., "block_lr": []},
}


def snapshot_defaults(cfg):
    """Fill only the known additive fields in memory, preserving explicit old values."""
    fields = fields_for(registry.REGISTRY.resolve(cfg))
    result = dict(cfg)
    for name, defaults in OPTIONAL_DEFAULTS.items():
        if name in cfg:
            additions = {key: deepcopy(v) for key, v in defaults.items() if f"{name}.{key}" in fields}
            result[name] = {**additions, **cfg[name]}
    return result


def settings_digest(cfg):
    # Actual model contents are verified separately. Acquisition and reporting
    # preferences must not prevent an offline resume of an unchanged training run.
    settings = {k: v for k, v in cfg.items() if k not in ("output", "resume", "model", "sample")}
    # Both IDs and revisions live in the contract. Legacy hashes already contain
    # the architecture, variant and all LoRA fields. Preserve future selections.
    extra = {k: v for k, v in cfg.get("components", {}).items() if k not in ("base_model", "adapter")}
    if extra:
        settings["components"] = extra
    else:
        settings.pop("components", None)
    settings["data"] = {**cfg["data"], "max_tokens": token_limit_key(cfg["data"]["max_tokens"])}
    normalize_size(settings["data"])
    for key in ("validation_every", "validation_limit"):
        settings["data"].pop(key, None)
    settings["runtime"] = {k: v for k, v in cfg["runtime"].items() if k not in (
        "cache_dir", "ram_cache_mib", "prefetch_batches", "activation_cache_mib", "adaptive_cache", "kernel_profile",
        "reuse_base", "adaptive_cache_policy", "auto_checkpoint",
    )}
    if settings["runtime"].get("device") == "cpu":
        settings["runtime"].pop("vae_encode_cpu", None)
        settings["runtime"].pop("vram_budget_gib", None)
    # These manual placement hints stay in the user's draft, but are
    # ignored when the low-VRAM planner owns the whole device placement.
    if settings["runtime"].get("low_vram"):
        for key in ("offload_blocks", "train_reserve_gib", "text_reserve_gib", "vram_budget_gib"):
            settings["runtime"].pop(key, None)
    # v0.3.0 and earlier did not serialize the deterministic default.
    if settings["runtime"].get("compute_mode", "deterministic") == "deterministic":
        settings["runtime"].pop("compute_mode", None)
        settings["runtime"].pop("kernel_mode", None)
    settings["training"] = {k: v for k, v in cfg["training"].items()
                            if k not in ("save_every", "save_every_epochs", "gradient_every", "gradient_top_k",
                                         "checkpoint_every", "checkpoint_every_epochs", "checkpoint_at_end",
                                         "checkpoint_minutes", "checkpoint_keep", "checkpoint_reserve_gib")}
    for key in ("moss_loss_by_noise", "moss_residual_interval"):
        settings["training"].pop(key, None)
    # New opt-in fields do not invalidate checkpoints from older builds when at their defaults.
    for section, defaults in OPTIONAL_DEFAULTS.items():
        if section in settings:
            settings[section] = {k: v for k, v in settings[section].items()
                                 if k not in defaults or v != defaults[k]}
    return fingerprint(settings)


def execution_mode(cfg):
    mode = cfg["runtime"].get("compute_mode", "deterministic")
    if not isinstance(mode, str) or mode not in EXECUTIONS:
        raise UserError("保存点的训练计算模式不支持")
    return EXECUTIONS[mode]


def training_identity(cfg):
    selection = registry.REGISTRY.resolve(cfg)
    return {
        "version": __version__, "environment": environment(),
        "execution": execution_mode(cfg),
        **selection.ids,
        "contract": {"schema": IDENTITY_SCHEMA, "model": selection.model.revision,
                     "adapter": selection.adapter.revision},
        "settings": settings_digest(cfg),
    }


def execution_identity(cfg, parts, manifest):
    return {
        **training_identity(cfg),
        "data": fingerprint([manifest["samples"], manifest["conditions"].get("empty"),
                             manifest["tag_csv"]]),
        "components": {k: v["digest"] for k, v in parts.items()},
    }


def _legacy(identity):
    version = identity.get("version")
    return (isinstance(version, str) and version in _LEGACY
            and identity.keys() == _LEGACY[version]
            and identity.get("execution") == EXECUTION
            and ("base_model" not in identity or identity["base_model"] in _LEGACY_MODELS))


def _check_contract(identity):
    contract = identity.get("contract")
    if (not isinstance(contract, dict) or contract.keys() != {"schema", "model", "adapter"}
            or any(type(value) is not int or value < 1 for value in contract.values())
            or not all(isinstance(identity.get(k), str) and identity[k].strip()
                       for k in ("version", "base_model", "adapter", "execution"))
            or identity["version"] in _LEGACY):
        raise UserError("保存点的版本或组件兼容声明 contract 缺失或无效")


def historical_execution(identity):
    """Known experimental dev1 saves can be inspected but have a different step order."""
    return (isinstance(identity, dict) and identity.keys() == _LEGACY_FIELDS
            and identity.get("version") == "0.1.0.dev1"
            and identity.get("execution") == "deterministic-v1")


def _check_identity(identity, *, inspect_only=False):
    """Check a stored identity even if no target configuration is available yet."""
    if not isinstance(identity, dict):
        raise UserError("保存点身份无效")
    if not (_legacy(identity) or (inspect_only and historical_execution(identity))):
        _check_contract(identity)
    for key in ("settings", "data"):
        value = identity.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise UserError(f"保存点缺少有效的 {key} 摘要")
    # Models own their component identifiers. The core uses SHA-256 only for its
    # own settings and data fingerprints, not for model-specific identifiers.
    for key in ("environment", "components"):
        entries = identity.get(key)
        if (not isinstance(entries, dict) or not entries
                or not all(isinstance(s, str) and s.strip() for pair in entries.items() for s in pair)):
            raise UserError(f"保存点缺少有效的 {key} 身份")


def check_metadata(identity, metadata, *, inspect_only=False):
    """Validate duplicated selectors even during inspect without a runtime config."""
    _check_identity(identity, inspect_only=inspect_only)
    for key, label in (("base_model", "底模"), ("adapter", "微调算法"), ("contract", "兼容声明")):
        if ((key in metadata) != (key in identity)
                or fingerprint(metadata.get(key)) != fingerprint(identity.get(key))):
            raise UserError(f"保存点{label}身份不一致 {key}")


def inspect_components(identity):
    """Report the known historical algorithm. dev1 did not record the base model ID."""
    return {"base_model": identity.get("base_model"),
            "adapter": "lora" if _legacy(identity) or historical_execution(identity) else identity.get("adapter"),
            "contract": identity.get("contract"), "engine_version": identity.get("version")}


def verify_resume(state, expected, cfg, *, plan=None):
    """A deliberate extension changes only the tail length at a completed target.

    Verify the original settings digest with the previous cumulative extra steps.
    All other execution, data, component and adapter checks remain mandatory.
    """
    prior = state.get("extra_steps", 0)
    extra = cfg["training"].get("extra_steps", 0)
    if type(prior) is not int or not 0 <= prior <= extra:
        raise UserError("累计追加步数不能小于原检查点计划")
    if extra > prior:
        args = {**cfg["training"], "extra_steps": prior}
        expected = {**expected, "settings": settings_digest({**cfg, "training": args})}
        if plan and state["step"] != plan.total_steps - extra + prior:
            raise UserError("仅可从原计划终点的完整检查点追加训练，中途续训请保留原目标")
    verify_identity(state["identity"], expected, preflight=plan is None, cfg=cfg)
    if "moss_clean_end" in state or cfg["training"].get("moss_clean_end") == "adaptive":
        from .components.moss_image.clean_end import validate_state

        validate_state(state.get("moss_clean_end"), cfg["training"])
    return extra - prior


def verify_identity(stored, expected, *, preflight=False, cfg=None):
    """Compare all contract and input fields. The dry check lacks only asset and data digests."""
    _check_identity(stored)
    if _legacy(stored):
        # dev1 has no model ID. Its settings hash binds architecture and variant.
        if expected["base_model"] not in _LEGACY_MODELS:
            raise UserError("旧保存点底模不匹配 base_model")
        stored = {"base_model": expected["base_model"], **stored, "adapter": "lora",
                  "contract": {"schema": 1, "model": 1, "adapter": 1}}
    keys = stored.keys() | expected.keys()
    ignore = {"version"}
    if preflight:
        ignore.update(("data", "components"))
    diff = sorted(k for k in keys - ignore
                  if k not in stored or k not in expected or stored[k] != expected[k])
    if preflight and cfg and diff == ["settings"] and cfg["runtime"].get("compute_mode") in ("fast_int8", "fast_bf16"):
        # Older checkpoints bind the full configuration by digest without
        # storing the policy separately. Suggest a field only on an exact match.
        fields = fields_for(registry.REGISTRY.resolve(cfg))
        for key, title in (("moss_input_fusion", "MOSS 输入融合"), ("moss_int8_split", "MOSS 高值通道分离")):
            if f"runtime.{key}" not in fields:
                continue
            enabled = not cfg["runtime"].get(key, False)
            runtime = {**cfg["runtime"], key: enabled}
            if settings_digest({**cfg, "runtime": runtime}) == stored["settings"]:
                raise UserError("完整恢复请" + ("开启" if enabled else "关闭") + f" {title}（runtime.{key}）")
        if down := fields.get("runtime.lora_down"):
            for mode in down.choices:
                runtime = {**cfg["runtime"], "lora_down": mode, "lora_int8_projections": []}
                if settings_digest({**cfg, "runtime": runtime}) == stored["settings"]:
                    raise UserError(f"完整恢复请将 runtime.lora_down 设为 {mode}，并清空共享 INT8 的投影选择")
        for key, label in (("fp8_gemm", "FP8"), ("grouped_gemm", "分组 INT8")):
            if "runtime." + key not in fields:
                continue
            for mode in fields["runtime." + key].choices:
                runtime = {**cfg["runtime"], key: mode}
                if settings_digest({**cfg, "runtime": runtime}) == stored["settings"]:
                    raise UserError(f"完整恢复的 {label} 矩阵乘法设置不匹配，请将 runtime.{key} 设为 {mode}")
        for key, label in (("nvfp4_backward", "NVFP4 反向"), ("nvfp4_forward", "NVFP4 补偿前向")):
            if "runtime." + key not in fields:
                continue
            enabled = not cfg["runtime"].get(key, False)
            runtime = {**cfg["runtime"], key: enabled}
            if settings_digest({**cfg, "runtime": runtime}) == stored["settings"]:
                action = "开启" if enabled else "关闭"
                raise UserError(f"完整恢复的 {label}设置不匹配，请{action}「{label}」"
                                f"（runtime.{key} = {str(enabled).lower()}）")
        field = fields.get("runtime.kernel_mode")
        for policy in field.choices if field else ():
            runtime = {**cfg["runtime"], "kernel_mode": policy}
            if settings_digest({**cfg, "runtime": runtime}) == stored["settings"]:
                raise UserError(f"完整恢复的融合算子策略不匹配，请将 runtime.kernel_mode 设为 {policy}")
    if diff:
        raise UserError("完整恢复的组件、环境、设置或输入不匹配 " + ", ".join(diff))


def snapshot_config(snapshot):
    """Normalize only verified legacy shapes in memory, without rewriting the run."""
    original, identity = snapshot.get("config"), snapshot.get("identity")
    check_metadata(identity, snapshot)
    if not isinstance(original, dict) or snapshot.get("engine_version") != identity.get("version"):
        raise UserError("运行配置或引擎版本来源不一致")
    if _legacy(identity):
        expected = ({"base_model": identity["base_model"]} if "base_model" in identity else None)
        if original.get("components") != expected:
            raise UserError("旧任务的底模配置不一致")
        selected = registry.REGISTRY.resolve(original, adapter="lora")
        return {**original, "components": selected.ids}
    choices = original.get("components")
    if not isinstance(choices, dict) or any(choices.get(k) != identity[k] for k in ("base_model", "adapter")):
        raise UserError("运行记录与底模或微调算法配置不一致")
    return original
