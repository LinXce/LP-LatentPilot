"""A check never acquires a model, imports torch, reserves output or starts training."""

from dataclasses import asdict
from datetime import date
from pathlib import Path

from lp_trainer import __version__
from lp_trainer.components.registry import REGISTRY
from lp_trainer.data.report import summarize
from lp_trainer.data.samples import scan, tag_digest
from lp_trainer.files import UserError, fingerprint, sha256
from lp_trainer.models.scope import limited_to
from lp_trainer.plan import training_plan
from lp_trainer.validation import preflight, resume_digest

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
        raise UserError("预检后数据、图像或字幕发生变化，请重新预检")


def check_inputs(identity, checked):
    """Runs inside the first stage on the exact hashes that will enter resolved.json."""
    hashes = actual_hashes(checked.parts)
    if any(hashes.get(p) != digest for p, digest in identity["hashes"].items()):
        raise UserError("预检后模型内容发生变化，请重新预检")
    check_data(identity, checked.samples, checked.manifest["tag_csv"])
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
            for file in existing:
                check()
                identity["hashes"][str(file)] = sha256(file)
        return
    if result["scope"] == "model":
        parts = selection.model.resolve(cfg["model"], full=True, acquire=False, emit=emit, plan=plan)
        identity["hashes"] = actual_hashes(parts)
        return
    checked = preflight(cfg, verify_files=True, emit=emit, model_plan=plan, check=check)
    identity.update(
        hashes=actual_hashes(checked.parts),
        resume=checked.resume_source,
        data=input_identity(checked.samples, checked.manifest["tag_csv"]),
    )
    result.update(
        dataset=summarize(checked.samples),
        plan=asdict(checked.plan),
        targets=checked.target_count,
        estimates=checked.estimates,
        start_step=checked.state["step"] if checked.state else 0,
    )


def _inspect(roots, comp, scope, emit, check):
    cfg = comp.cfg
    selection = REGISTRY.resolve(cfg)
    origins = {
        k: comp.sources.get(
            k,
            "service"
            if k.split(".")[0] in comp.raw and "." in k and k.split(".")[1] in comp.raw[k.split(".")[0]]
            else "default",
        )
        for k in comp.branch.fields
    }
    result = dict(
        state="ready",
        scope=scope,
        sources={**origins, **comp.sources},
        signature=comp.key,
        target=comp.branch.target,
        effective=cfg,
    )
    identity = dict(config=comp.key, engine=__version__)
    if scope == "train":
        output = cfg["output"]
        preview = f"{output['name']}-{date.today():%Y%m%d}-NNN"
        result.update(native=comp.native, preview=str(Path(output["parent"]) / preview))
    if scope not in ("dataset", "preview"):
        with limited_to(authorized(roots)):
            plan = selection.model.plan(cfg["model"])
            _model_check(selection, cfg, plan, result, identity, emit, check)
    if scope != "model" and "dataset" not in result:
        tags = tag_digest(cfg["data"])
        rows = scan(cfg["data"], stride=selection.model.stride, check=check)
        result.update(dataset=summarize(rows), plan=asdict(training_plan(cfg["training"], rows)))
        if scope == "preview":
            from .preview import thumbnails

            result["examples"] = thumbnails(rows, check)
        identity.update(data=input_identity(rows, tags), resume=resume_digest(cfg))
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
