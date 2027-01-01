"""Preflight shared by check and preparation. No models or CUDA contexts."""

from dataclasses import dataclass
from pathlib import Path

from .checkpoint import STATE_VERSION, inspect_state
from .components import registry
from .components.selection import Selection
from .data.samples import build_manifest, scan, tag_digest
from .files import UserError, plain_path, sha256
from .identity import execution_identity, training_identity, verify_identity
from .plan import TrainingPlan, cursor, training_plan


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


def preflight(cfg, *, acquire=False, emit=None, check=None, resume_sha256=None,
              verify_files=False, model_plan=None) -> Preflight:
    """Use identical inputs and selection for a dry check and actual preparation."""
    selection = registry.REGISTRY.resolve(cfg)
    selection.validate_choices(cfg)
    tags = tag_digest(cfg["data"])
    samples = scan(cfg["data"], stride=selection.model.stride, check=check)
    plan = training_plan(cfg["training"], samples)
    if acquire:
        from .models.scope import verify_scan

        verify_scan(samples, tags)
    pinned = resume_digest(cfg)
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
    selection.model.validate_prompts(cfg["sample"], parts)
    targets = selection.layout(cfg, parts, weights=weights)
    estimates = selection.estimate(cfg, parts, samples, targets)
    manifest = build_manifest(cfg, parts, samples, scanned_tags=tags) if full else None
    if state is not None:
        verify_identity(state["identity"], execution_identity(cfg, parts, manifest))
    check_resume_source(cfg, pinned)
    result = Preflight(selection, samples, plan, parts, len(targets), state, estimates, pinned, manifest)
    if acquire:
        from .models.scope import verify_inputs

        verify_inputs(result)
    return result


def _validate_resume(cfg, plan):
    """Reject a mismatched full restore before any acquisition or output reservation."""
    source = cfg["resume"]
    if source["state"]:
        state = inspect_state(Path(source["state"]))
        if state["state_version"] != STATE_VERSION or state["identity"].get("execution") == "deterministic-v1":
            raise UserError("旧保存点请使用原引擎恢复，或用 resume.weights 从导出的权重新建任务")
        verify_identity(state["identity"], training_identity(cfg), preflight=True)
        args = cfg["training"]
        if (state["epoch"], state["offset"]) != cursor(state["step"], plan.batches,
                                                       args["gradient_accumulation_steps"]):
            raise UserError("保存点的数据游标与步数不一致")
        if state["step"] >= plan.total_steps:
            raise UserError("已达到更新目标，请使用 resume.weights 开始新任务")
        return state
    return None
