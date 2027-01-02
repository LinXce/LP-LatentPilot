"""Resolve a native training document for full, model-only or data-only validation."""

import tomllib
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .components import registry
from .components.base import LR_SCHEDULES as LR_SCHEDULES
from .components.base import Field
from .components.base import optimizer_field as optimizer_field
from .components.selection import Selection
from .config_fields import COMMON_FIELDS, fields_for, parse_value, validate_prompt_rows
from .config_paths import resolve_path, search_dirs, validate_model_paths, validate_output
from .data import SubsetError, arrangement
from .data.size import SIZE_FIELDS, active_size, bucket_stride
from .data.size import mp_pixels as mp_pixels
from .data.slider_options import SLIDER_REQUIRED, validate_slider
from .files import UserError, validate_name
from .files import plain_path as plain_path
from .kernels.settings import MUON_UPDATE as MUON_UPDATE
from .kernels.settings import validate_requests
from .optimizer_spec import check_dependency, muon_precisions, unused_options

SUBSET_FIELDS = {"directory", "caption_format", "fixed_caption", "caption_extension",
                 "prefix", "suffix", "recursive", "repeats", "sampling_share", "edits", "weight", "flip",
                 "alpha_mask", "mask_directory", "mask_invert", "mask_floor", "regularization", "validation_only"}


def validate_caption(subset, index=0):
    from .data.adjustments import changes

    _, rules = changes(subset.get("edits", []))
    if rules and subset["caption_format"] == "layout_json":
        raise SubsetError(index, "edits", "布局 JSON 含空间信息，不能执行逗号标签替换")
    if any("\0" in subset[key] for key in ("fixed_caption", "prefix", "suffix")):
        raise UserError("文本标签含非法字符")
    if (subset["caption_format"] == "fixed") != bool(subset["fixed_caption"].strip()):
        message = ("固定提示词不能为空，请填写 fixed_caption" if subset["caption_format"] == "fixed"
                   else "当前文本标签格式不使用固定提示词，请移除 fixed_caption")
        raise SubsetError(index, "fixed_caption", message)
    if subset["caption_format"] == "layout_json":
        if subset["prefix"] or subset["suffix"] or subset["flip"]:
            field = next(k for k in ("prefix", "suffix", "flip") if subset[k])
            raise SubsetError(index, field, "布局 JSON 含空间信息，不支持文本标签前后缀和水平翻转")


def validate_regions(subset, index=0):
    folder = subset.get("mask_directory")
    if folder and subset.get("alpha_mask"):
        raise SubsetError(index, "mask_directory", "独立蒙版和透明蒙版只能选择一种")
    if folder and not Path(folder).is_dir():
        raise SubsetError(index, "mask_directory", f"独立蒙版目录不存在 {folder}")
    if not folder and subset.get("mask_invert"):
        raise SubsetError(index, "mask_invert", "反转蒙版需要选择独立蒙版目录")
    if not (folder or subset.get("alpha_mask")) and subset.get("mask_floor"):
        raise SubsetError(index, "mask_floor", "设置背景权重需要先启用蒙版")
    if subset.get("regularization", "off") != "off" and subset.get("validation_only"):
        raise SubsetError(index, "regularization", "正则化数据集不能同时用于验证")


def _validate_data(data, base, fields):
    if data["validation_split"] >= 1:
        raise UserError("data.validation_split 必须小于 1，需保留训练样本")
    if bool(data["directory"]) == bool(data["subsets"]):
        raise UserError("data.directory 与 data.subsets 需要且只能指定一个")
    dirs, masks = [], {}
    uses_tags = False
    for index, raw in enumerate(data["subsets"] or [data]):
        if raw is not data:
            if not isinstance(raw, dict) or not raw.get("directory") or raw.keys() - SUBSET_FIELDS:
                raise UserError(f"data.subsets 每个数据集都需要 directory，允许字段 {sorted(SUBSET_FIELDS)}")
            for k, v in raw.items():
                raw[k] = parse_value(f"data.subsets.{k}", fields["data." + k], v)
            if (not raw["directory"].strip() or "\0" in raw["directory"]
                    or (Path(raw["directory"]).drive and not Path(raw["directory"]).is_absolute())):
                raise UserError("data.subsets.directory 路径无效")
            raw["directory"] = str((base / raw["directory"]).resolve())
            if raw.get("mask_directory"):
                raw["mask_directory"] = resolve_path("data.subsets.mask_directory", raw["mask_directory"],
                                                     base, None, resuming=False)
        if raw.get("caption_format", data["caption_format"]) == "variants":
            raw["caption_extension"] = ".json"
        subset = {**data, **raw}
        folder = Path(subset["directory"])
        if not folder.is_dir() or (not data.get("stages") and str(folder) in dirs):
            raise UserError(f"数据集目录不存在或重复 {folder}")
        dirs.append(str(folder))
        validate_caption(subset, index)
        validate_regions(subset, index)
        if subset["mask_directory"]:
            masks[index] = Path(subset["mask_directory"])
        uses_tags |= subset["caption_format"] in ("auto", "tags", "layout_json")
    for index, mask in masks.items():
        if any(mask.is_relative_to(d) or Path(d).is_relative_to(mask) for d in dirs):
            raise SubsetError(index, "mask_directory", "独立蒙版目录与任一图片目录都不能重叠")
    subsets = [{**data, **s} for s in data["subsets"]] or [data]
    if stages := data.get("stages"):
        for i, stage in enumerate(stages, 1):
            local = [subsets[n - 1] for n in stage["sources"]]
            try:
                if len({Path(s["directory"]) for s in local}) != len(local):
                    raise UserError("同一阶段的数据集目录不能重复")
                _validate_mix(data, local)
            except UserError as exc:
                raise UserError(f"data.stages 第 {i} 段 {exc}") from exc
    else:
        _validate_mix(data, subsets)
    if data["tag_csv"] and (not uses_tags or not Path(data["tag_csv"]).is_file()):
        raise UserError("标签分类表必须是 auto、layout_json 或 tags 使用的本地 CSV 文件")
    return [*dirs, *map(str, masks.values())]


def _validate_mix(data, subsets):
    from .data.adjustments import mixture

    mixture(subsets)
    held = [s["validation_only"] for s in subsets]
    if all(held):
        raise UserError("data.validation_only 至少保留一个用于训练的目录")
    if not any(s["regularization"] == "off" and not s["validation_only"] for s in subsets):
        raise UserError("data.regularization 正则化数据集需要搭配至少一个普通训练数据集")
    if any(held) and data["validation_split"]:
        raise UserError("data.validation_split 与独立验证目录不能同时使用")


def _validate_sample(sample, fields):
    validate_prompt_rows(sample["prompts"], fields["sample.width"], fields["sample.height"])
    if "\0" in sample["negative_prompt"]:
        raise UserError("sample.negative_prompt 含非法字符")
    if not sample.get("enabled", True):
        return
    triggers = sample["every_steps"] or sample["every_epochs"] or sample["at_start"]
    if triggers and not sample["prompts"]:
        raise UserError("设置了出图时间但未指定 sample.prompts")
    if sample["prompts"] and not (triggers or sample["at_end"]):
        raise UserError("请指定至少一种采样时机")


def _validate_training(config, items, selected, fields):
    train = config["training"]
    if config.get("lora", {}).get("down_init", "kaiming") != "kaiming" and config["resume"]["weights"]:
        raise UserError("resume.weights 已提供初始权重，请移除 SVD 初始化设置")
    if train["dynamic_batch_size"] and not train["max_batch_tokens"]:
        raise UserError("training.dynamic_batch_size 需要设置正数 training.max_batch_tokens")
    if config["runtime"]["prefetch_batches"] and not config["runtime"]["ram_cache_mib"]:
        raise UserError("runtime.prefetch_batches 需要启用 runtime.ram_cache_mib 内存缓存")
    if train["beta2"] < 0 and train["beta2"] != -1:
        raise UserError("training.beta2 请选择 -1 或非负系数")
    if 0 < train["eps"] < 1e-30:
        raise UserError("training.eps 过小，请设为 0 或至少 1e-30")
    kind = train["optimizer"]
    if kind == "prodigy" and "training.learning_rate" not in items:
        train["learning_rate"] = 1.
    for k in unused_options(kind):
        if train[k] != COMMON_FIELDS["training." + k].default:
            raise UserError(f"training.{k} 不用于 {kind} 优化器")
    if train["max_epochs"] and "training.max_steps" in items:
        raise UserError("training.max_epochs 与显式 max_steps 只能选择一个")
    if train["stages"]:
        from .phases import validate_stages

        if "training.max_steps" in items or train["max_epochs"]:
            raise UserError("training.stages 已定义每段时长，请移除外层 training.max_steps 和 training.max_epochs")
        train["stages"] = validate_stages(train["stages"], selected, fields)
        if train["stage_optimizer"] != "restart":
            for row in train["stages"]:
                row.setdefault("stage_optimizer", train["stage_optimizer"])
            train["stage_optimizer"] = "restart"
    elif train["stage_optimizer"] != "restart":
        raise UserError("training.stage_optimizer 需要设置 training.stages")
    arrangement.duration(config["data"], train, items)
    if train["warmup_ratio"] and train["warmup_steps"]:
        raise UserError("training.warmup_ratio 与预热步数不能同时大于 0")
    if train["warmup_start_ratio"] and not (train["warmup_ratio"] or train["warmup_steps"]):
        raise UserError("training.warmup_start_ratio 需要启用预热比例或预热步数")
    if train["schedule"] == "constant":
        for key in ("min_lr_ratio", "hold_steps"):
            if train[key]:
                raise UserError(f"恒定学习率不使用 training.{key}")
    for field, curve in (("lr_cycles", "cosine_restarts"), ("lr_power", "polynomial")):
        if train["schedule"] != curve and train[field] != COMMON_FIELDS["training." + field].default:
            raise UserError(f"training.{field} 只用于 training.schedule = {curve}")
    if config["sample"].get("enabled", True) and config["sample"]["use_ema"] and not train["ema_window"]:
        raise UserError("sample.use_ema 需要启用 training.ema_window")


def schema(base_model=None, adapter=None) -> dict:
    selected = registry.REGISTRY.resolve({}, base_model=base_model, adapter=adapter)
    fields = fields_for(selected)
    return {"engine_id": "lp_trainer", "engine_version": __version__, "schema_version": 1,
            **selected.ids, "components": registry.REGISTRY.catalog(),
            "compatibility": selected.support.describe(selected.model.id),
            "legacy_selectors": ["architecture", "variant"],
            "fields": {k: {**asdict(f), "type": type(f.default).__name__}
                       for k, f in fields.items()},
            "exclusive": [["resume.state", "resume.weights"], ["output.directory", "output.parent"],
                          list(SIZE_FIELDS)],
            "requires": {"data.caption_format=fixed": ["data.fixed_caption"],
                         **{"data.slider_mode=" + mode: list(keys) for mode, keys in SLIDER_REQUIRED.items()}},
            "one_of": [["data.directory", "data.subsets", "data.slider_mode"]],
            "subset_fields": sorted(SUBSET_FIELDS)}


def load(path: Path, *, models_only=False, data_only=False, base_model=None, adapter=None) -> dict:
    path = path.resolve(strict=True)
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    return parse(raw, path.parent, models_only=models_only, data_only=data_only,
                 base_model=base_model, adapter=adapter)


def _explicit_items(raw, fields, *, models_only, data_only):
    # Reject unknown names even in an unrequested section. Only values are scoped.
    items = {}
    groups = {k.split(".")[0] for k in fields if "." in k}
    for k, v in raw.items():
        if k in groups and isinstance(v, dict):
            items.update((f"{k}.{sub}", value) for sub, value in v.items())
        elif k in fields and "." not in k:
            items[k] = v
        else:
            raise UserError(f"不支持的配置项 {k}")
    unknown = items.keys() - fields.keys()
    if unknown:
        raise UserError("不支持的配置项 " + ", ".join(sorted(unknown)))

    if models_only:
        # Planning and model installation should work before a dataset is ready.
        items = {k: v for k, v in items.items()
                 if k.startswith(("model.", "components.")) or "." not in k}
    elif data_only:
        items = {k: v for k, v in items.items()
                 if k.startswith(("components.", "data.", "training.")) or "." not in k}
    return items


def _resolve_values(items, fields: dict[str, Field], selected: Selection, base):
    # Defaults apply to the active unit only. Old files keep their exact resolved shape.
    active = active_size(items)
    config = {}
    for key, field in fields.items():
        if key in SIZE_FIELDS and key != active:
            continue
        if field.required and key not in items:
            raise UserError(f"缺少 {key}")
        value = parse_value(key, field, items.get(key, field.default))
        if isinstance(value, list):
            value = value.copy()
        if field.path and key in items:
            value = resolve_path(key, value, base, selected.adapter, resuming=bool(items.get("resume.state")))
        if key == "model.search_dirs":
            value = search_dirs(value, base)
        if "." in key:
            group, name = key.split(".")
            config.setdefault(group, {})[name] = value
        else:
            config[key] = value
    data = config["data"]
    bucket_stride(data, selected.model.stride)
    if not data["buckets"]:
        data["bucket_step"] = 0
    arrangement.normalize(data, fields, selected.model.stride)
    return config


def _resume_optimizer(config, fields, items):
    # A full resume may omit the optimizer or Muon's storage and compute modes.
    # Weight-only initialization always follows the new task's settings.
    resume, train = config["resume"], config["training"]
    explicit = "training.optimizer" in items
    if not resume["state"] or resume["weights"] or (explicit and train["optimizer"] != "muon"):
        return
    from .checkpoint import state_header

    path = Path(resume["state"])
    if not (path / "state.json").is_file():
        return
    state = state_header(path)
    prior = state.get("optimizer_name")
    if prior is not None and not explicit:
        train["optimizer"] = parse_value("training.optimizer", fields["training.optimizer"], prior)
    if prior == train["optimizer"] == "muon":
        for key, value in muon_precisions(state.get("optimizer")).items():
            if "training." + key in items and train[key] != value:
                raise UserError(f"training.{key} 完整续训需匹配检查点的 {value.upper()}，"
                                "要变更精度请用权重初始化")
            train[key] = value


def parse(raw, base, *, models_only=False, data_only=False, base_model=None, adapter=None) -> dict:
    """Resolve a native document already parsed in memory, using an explicit base."""
    if not isinstance(base, Path) or not base.is_absolute():
        raise UserError("配置基准位置必须为绝对目录")
    raw = deepcopy(raw)
    selected = registry.REGISTRY.resolve(raw, base_model=base_model, adapter=adapter, base=base)
    fields = fields_for(selected)
    items = _explicit_items(raw, fields, models_only=models_only, data_only=data_only)
    config = _resolve_values(items, fields, selected, base)

    data, out, resume = config["data"], config["output"], config["resume"]
    slider_dirs = None if models_only else validate_slider(config, fields)
    if data_only:
        if slider_dirs is None:
            _validate_data(data, base, fields)
        _validate_training(config, items, selected, fields)
        return config
    validate_name(out["name"], "output.name")
    validate_model_paths(config, base)
    if models_only:
        return config

    directories = _validate_data(data, base, fields) if slider_dirs is None else slider_dirs
    _resume_optimizer(config, fields, items)
    _validate_sample(config["sample"], fields)
    _validate_training(config, items, selected, fields)
    if config["runtime"].get("low_vram"):
        # Resolve the policy before preflight, cache identity and worker snapshots.
        # The caller's editable values stay untouched. Depth is known at placement.
        config["runtime"].update(auto_offload=True, activation_offload=True,
                                 activation_cache_mib=0, adaptive_cache=False, vae_tiling=True)
    selected.validate_choices(config)
    check_dependency(config["training"]["optimizer"])
    validate_requests(config)
    selected.model.validate_config(config, set(items))
    selected.adapter.validate_options(config[selected.adapter.id], set(items))
    if config["training"]["extra_steps"] and not resume["state"]:
        raise UserError("training.extra_steps 仅适用于完整续训，请先选择已达目标的检查点")
    if resume["state"] and resume["weights"]:
        raise UserError("resume.state 和 resume.weights 只能选择一种")
    validate_output(config, base, fields, directories)
    return config
