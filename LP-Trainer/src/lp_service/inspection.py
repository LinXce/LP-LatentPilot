"""A check never acquires a model, imports torch, reserves output or starts training."""

from dataclasses import asdict
from datetime import date
from pathlib import Path

from lp_trainer import __version__
from lp_trainer.components.registry import REGISTRY
from lp_trainer.data.report import summarize
from lp_trainer.data.samples import scan, tag_digest
from lp_trainer.data.size import inactive_size
from lp_trainer.files import UserError, fingerprint, sha256
from lp_trainer.models.inventory import verification_reader
from lp_trainer.models.scope import limited_to
from lp_trainer.plan import exposure, training_plan, uses_tokens
from lp_trainer.validation import adapter_digests, preflight, resume_digest

from .compiler import located


def authorized(roots):
    return [
        Path(entry["path"])
        for entry in roots.describe()
        if entry["available"] and entry["role"] in ("models", "cache")
    ]


def model_identity(plan):
    return {
        "repo": plan.repo["id"],
        "revision": plan.repo["revision"],
        "files": {k: [str(p) for p in v] for k, v in plan.sources.items()},
        "missing": {k: {"path": str(p), **plan.repo["files"][k]} for k, p in plan.missing.items()},
    }


def input_identity(samples, tags):
    # Token lengths are derived from the separately pinned tokenizer after scanning.
    if samples and "text_tokens" in samples[0]:
        samples = [{k:v for k,v in row.items() if k not in ("text_tokens", "source_tokens", "budget_text", "image_tokens")}
                   for row in samples]
    return fingerprint([tags, samples])


def actual_hashes(parts):
    return {entry["path"]: entry["sha256"] for part in parts.values() for entry in part["files"]}


def check_plan(identity, plan, approved):
    """Revalidate before acquisition, including any changed local part of a partial plan."""
    expected = identity["model"]
    found = model_identity(plan)
    original = expected["missing"]
    subset = all(original.get(k) == v for k, v in found["missing"].items())
    if not subset or any(expected[k] != found[k] for k in ("repo", "revision", "files")):
        raise UserError("模型来源或缺件范围发生变化，请重新预检")
    if plan.missing:
        if not approved or plan.strict:
            raise UserError("未获本次补件授权或当前为离线模式")
        for path, digest in identity["hashes"].items():
            if sha256(Path(path)) != digest:
                raise UserError("补件前本地模型内容发生变化，请重新预检")


def check_data(identity, samples, tags):
    if input_identity(samples, tags) != identity["data"]:
        raise UserError("预检后数据、图像或文本标签发生变化，请重新预检")


def check_inputs(identity, checked):
    """Runs inside the first stage on the exact hashes that will enter resolved.json."""
    hashes = actual_hashes(checked.parts)
    if any(hashes.get(p) != digest for p, digest in identity["hashes"].items()):
        raise UserError("预检后模型内容发生变化，请重新预检")
    check_data(identity, checked.samples, checked.manifest["tag_csv"])
    if checked.adapter_sources != identity.get("adapter_sources"):
        raise UserError("预检后微调初始化文件发生变化，请重新预检")
    if checked.resume_source != identity["resume"]:
        raise UserError("预检后恢复来源发生变化，请重新预检")


def _model_check(selection, cfg, plan, result, identity, emit, check):
    info = plan.summary()
    result["models"] = info
    info["sizes"] = {name: plan.repo["files"][name]["size"] for name in plan.missing}
    identity["model"] = model_identity(plan)
    if plan.missing:
        result["state"] = "download"
        if info["offline"]:
            result.update(state="blocked", reason="严格离线，需在本机补齐模型")
        elif info["max_download_gib"] and info["download_bytes"] > info["max_download_gib"] * 2**30:
            result.update(state="blocked", reason="缺件总大小超出下载上限")
        if result["state"] == "download":
            pending = set(plan.missing.values())
            existing = {p for group in plan.sources.values() for p in group if p not in pending}
            identity["hashes"] = {}
            reader = verification_reader(emit, sum(file.stat().st_size for file in existing))
            for file in existing:
                check()
                identity["hashes"][str(file)] = reader(file)
        return
    if result["scope"] == "model":
        parts = selection.model.resolve(cfg["model"], full=True, acquire=False, emit=emit, plan=plan)
        identity["hashes"] = actual_hashes(parts)
        return
    checked = preflight(cfg, verify_files=True, emit=emit, model_plan=plan, check=check, token_report=True)
    identity.update(
        hashes=actual_hashes(checked.parts),
        resume=checked.resume_source, adapter_sources=checked.adapter_sources,
        data=input_identity(checked.samples, checked.manifest["tag_csv"]),
    )
    result.update(
        dataset=summarize(checked.samples, cfg["data"]),
        plan=dict(**asdict(checked.plan), exposure=exposure(cfg["training"],checked.samples,checked.plan)),
        token_stats=checked.token_stats,
        targets=checked.target_count,
        estimates=checked.estimates,
        start_step=checked.state["step"] if checked.state else 0,
    )
    if result["scope"] == "train" and checked.manifest:
        from .forecasts import cache_space

        try:
            result["encoding_cache"] = cache_space(selection.model, checked)
        except (KeyError, TypeError, AttributeError, ArithmeticError):
            # Future encoders may have different cache layouts. Never block preflight.
            pass


def _inspect(roots, comp, scope, emit, check):
    cfg = comp.cfg
    selection = REGISTRY.resolve(cfg)
    inactive = {inactive_size(comp.sources),
                "training.max_steps" if cfg["training"]["max_epochs"] else "training.max_epochs"}
    origins = {
        k: comp.sources.get(
            k,
            "service"
            if k.split(".")[0] in comp.raw and "." in k and k.split(".")[1] in comp.raw[k.split(".")[0]]
            else "default",
        )
        for k in comp.branch.fields if k not in inactive
    }
    result = dict(
        state="ready",
        scope=scope,
        sources={**origins, **{k: v for k, v in comp.sources.items() if k not in inactive}},
        signature=comp.key,
        target=comp.branch.target,
        effective=cfg,
    )
    identity = dict(config=comp.key, engine=__version__)
    if scope == "train":
        output = cfg["output"]
        preview = f"{output['name']}-{date.today():%Y%m%d}-NNN"
        result.update(native=comp.native, preview=str(Path(output["parent"]) / preview))
    if scope not in ("dataset", "preview", "statistics"):
        with limited_to(authorized(roots)):
            plan = selection.model.plan(cfg["model"])
            _model_check(selection, cfg, plan, result, identity, emit, check)
    if scope != "model" and "dataset" not in result:
        tags = tag_digest(cfg["data"])
        rows = scan(cfg["data"], stride=selection.model.stride, check=check)
        result["dataset"] = summarize(rows, cfg["data"])
        args = cfg["training"]
        if scope == "statistics" and comp.branch.groups["model"]:
            with limited_to(authorized(roots)):
                assets = selection.model.plan(cfg["model"])
                files = assets.sources.get("tokenizer", [])
                if not files or any(not p.is_file() for p in files):
                    raise UserError("model.tokenizer 本机缺少分词器，统计不会下载文件")
                tokenizer = {"files": [{"path": str(p)} for p in files]}
                result["token_stats"] = selection.model.measure_tokens(
                    cfg, {"tokenizer": tokenizer}, rows, bind=uses_tokens(args), check=check)
        if uses_tokens(args) and "text_tokens" not in rows[0]:
            if scope == "statistics":
                raise UserError("Token 批次需要底模组件提供本地分词器，请连接底模")
            result["plan_pending"] = "模型补齐后才能核对基于 Token 的批次计划"
        else:
            result["plan"] = asdict(training_plan(args, rows))
        if scope == "preview":
            from .preview import thumbnails

            result["examples"] = thumbnails(rows, check)
        identity.update(data=input_identity(rows, tags), resume=resume_digest(cfg),
                        adapter_sources=adapter_digests(cfg, selection))
    if scope == "plan_preview" and result["state"] == "download":
        result.update(state="blocked", reason="计划预览不下载模型，请先用训练预检补齐缺件")
    if scope == "train":
        for kind in ("state", "weights"):
            if comp.branch.groups.get(kind):
                origin = comp.branch.groups[kind][0].get("origin")
                if origin and origin["sha256"] != (identity.get("resume") or {}).get(kind):
                    raise UserError("所选保存点或权重已被替换，请重新选择")
                result["initial"] = {"mode": kind, "origin": origin, "digest": identity.get("resume")}
    return result, identity


def inspect_branch(roots, comp, scope="train", emit=lambda *a, **kw: None, check=lambda: None):
    try:
        return _inspect(roots, comp, scope, emit, check)
    except (UserError, OSError) as exc:
        raise located(comp.branch, str(exc), comp.sources) from exc
