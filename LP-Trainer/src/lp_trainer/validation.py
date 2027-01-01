"""Preflight shared by check and preparation. No models or CUDA contexts."""

from dataclasses import dataclass
from pathlib import Path

from .checkpoint import inspect_only, inspect_state
from .components import registry
from .components.selection import Selection
from .data.samples import build_manifest, measure_captions, scan, tag_digest
from .files import UserError, plain_path, sha256
from .identity import execution_identity, training_identity, verify_resume
from .plan import TrainingPlan, cursor, scheduled_previews, training_plan, uses_tokens


@dataclass(frozen=True)
class Preflight:
    selection: Selection
    samples: list[dict]
    plan: TrainingPlan
    parts: dict
    target_count: int
    state: dict | None
    estimates: dict
    resume_source: dict | None
    manifest: dict | None
    token_stats: dict | None = None
    adapter_sources: dict | None = None


def adapter_digests(cfg, selection):
    if any(cfg["resume"].values()):
        return None
    files = selection.adapter.initialization_files(cfg[selection.adapter.id])
    hashes = {}
    for key, name in files.items():
        path = plain_path(Path(name))
        if not path.is_file():
            raise UserError(f"{selection.adapter.id}.{key} 初始化文件不存在")
        hashes[key] = sha256(path)
    return hashes or None


def verify_adapter_sources(cfg, selection, expected):
    if adapter_digests(cfg, selection) != expected:
        raise UserError("准备后微调初始化文件发生变化，请重新准备任务")


def resume_digest(cfg):
    """A checkpoint manifest pins all its payloads. A warm start pins the actual file."""
    src = cfg["resume"]
    if src["weights"] and src["state"]:
        raise UserError("resume.state 和 resume.weights 只能选择一种")
    if not (src["weights"] or src["state"]):
        return None
    key = "weights" if src["weights"] else "state"
    path = Path(src[key])
    if key == "state":
        path = path / "manifest.json"
    if not plain_path(path).is_file():
        raise UserError(f"缺少续训文件 {path}")
    return {key: sha256(path)}


def check_resume_source(cfg, expected):
    if expected is not None and resume_digest(cfg) != expected:
        raise UserError("准备后续训保存点或初始权重发生变化，请重新准备任务")


def check_dora_resume(state, cfg, model, part, targets):
    """Old NVFP4 magnitudes and optimizer state used the packed bytes as weights."""
    from .checkpoint import DORA_NORM

    if (cfg["components"]["adapter"] != "lora" or not cfg.get("lora", {}).get("dora")
            or state.get("dora_norm") == DORA_NORM):
        return
    formats = {}
    for raw, row in part.get("quantization", {}).items():
        if model.storage_projection(raw):
            formats.update(dict.fromkeys(model.storage_targets(raw), row["format"]))
    storage = cfg["runtime"]["base_storage"]
    if any(formats.get(key, storage) == "nvfp4" for key in targets if key != "shared_block_modulation"):
        raise UserError("此检查点中的 DoRA 幅度使用了旧版 NVFP4 范数，无法安全恢复优化器状态。"
                        "请保留原记录并新建训练。")


def preflight(cfg, *, acquire=False, emit=None, check=None, resume_sha256=None,
              verify_files=False, model_plan=None, token_report=False, layer_report=False) -> Preflight:
    """Use identical inputs and selection for a dry check and actual preparation."""
    selection = registry.REGISTRY.resolve(cfg)
    selection.validate_choices(cfg)
    tags = tag_digest(cfg["data"])
    samples = scan(cfg["data"], stride=selection.model.stride, check=check)
    bind_tokens = uses_tokens(cfg["training"])
    plan = None if bind_tokens else training_plan(cfg["training"], samples)
    if acquire:
        from .models.scope import verify_scan

        verify_scan(samples, tags)
    pinned = resume_digest(cfg)
    adapter_sources = adapter_digests(cfg, selection)
    if resume_sha256 is not None and (not pinned or resume_sha256 not in pinned.values()):
        raise UserError("续训来源与管理器提交时记录的 SHA-256 不一致，拒绝使用已替换的文件")
    state = _validate_resume(cfg, plan)
    source = cfg["resume"]["weights"]
    weights = Path(source) if source else None
    if weights:
        selection.adapter.check_source(weights, selection.model)
    # A dry full-resume check must compare real file digests as well as options.
    full = acquire or verify_files or state is not None
    if check:
        check()
    options = {"plan": model_plan} if model_plan is not None else {}
    parts = selection.model.resolve(cfg["model"], full=full, acquire=acquire, emit=emit, **options)
    if scheduled_previews(cfg["sample"]):
        selection.model.validate_prompts(cfg["sample"], parts)
    token_stats, conditions = measure_captions(selection.model, cfg, parts, samples, report=token_report, check=check)
    if bind_tokens:
        plan = training_plan(cfg["training"], samples)
        if state:
            _validate_position(cfg["training"], state, plan)
    targets = selection.layout(cfg, parts, weights=weights)
    if state is not None:
        check_dora_resume(state, cfg, selection.model, parts["transformer"], targets)
    if stages := getattr(plan, "stages", None):
        from .phases import stage_updates

        masks = targets.stage_masks
        for row, active in zip(stages, masks, strict=True):
            row["projection_count"] = len(active)
        if state and state.get("stage_updates") != stage_updates(stages, masks, state["params"], state["step"]):
            raise UserError("检查点的优化器参数与训练阶段不一致")
    elif state and "stage_updates" in state:
        raise UserError("该检查点需要匹配的训练阶段")
    if adapter_sources:
        selection.adapter.check_initialization(cfg[selection.adapter.id], targets)
    estimates = selection.estimate(cfg, parts, samples, targets, tokens=(token_stats or {}).get("longest"))
    if layer_report:
        from .components.layer_report import describe_layers

        if layers := describe_layers(selection, cfg, targets, plan, state["step"] if state else 0):
            estimates["layer_map"] = layers
    manifest = build_manifest(cfg, parts, samples, scanned_tags=tags, conditions=conditions) if full else None
    if state is not None:
        verify_resume(state, execution_identity(cfg, parts, manifest), cfg, plan=plan)
    check_resume_source(cfg, pinned)
    verify_adapter_sources(cfg, selection, adapter_sources)
    result = Preflight(selection, samples, plan, parts, len(targets), state, estimates, pinned, manifest,
                       token_stats, adapter_sources)
    if acquire:
        from .models.scope import verify_inputs

        verify_inputs(result)
    return result


def _validate_resume(cfg, plan):
    """Reject a mismatched full restore before any acquisition or output reservation."""
    source = cfg["resume"]
    if source["state"]:
        state = inspect_state(Path(source["state"]))
        if inspect_only(state):
            raise UserError("旧保存点格式或计算模式版本（execution）不兼容。请用原引擎恢复，"
                            "或用 resume.weights 从导出的权重新建任务")
        verify_resume(state, training_identity(cfg), cfg)
        if plan is not None:
            _validate_position(cfg["training"], state, plan)
        return state
    return None


def _validate_position(args, state, plan):
    delta = args.get("extra_steps", 0) - state.get("extra_steps", 0)
    if delta and state["step"] != plan.total_steps - delta:
        raise UserError("仅可从原计划终点追加训练")
    if (state["epoch"], state["offset"]) != cursor(state["step"], plan.batches,
                                                   args["gradient_accumulation_steps"]):
        raise UserError("保存点的数据游标与步数不一致")
    if state["step"] >= plan.total_steps:
        raise UserError("已达到更新目标，请从终点检查点追加训练，或使用 resume.weights 开始新任务")
