"""Offline, read-only previews for user-selected model library entries."""

import shutil
from dataclasses import dataclass
from pathlib import Path

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import fingerprint, plain_path
from lp_trainer.models import packing
from lp_trainer.models.scope import limited_to

from .errors import Problem, require
from .library_content import model_config
from .model_locations import destination
from .resources import authorized


@dataclass(frozen=True)
class Preview:
    plan: packing.Plan
    root: Path
    target: Path
    params: dict
    review: dict


def _sources(model, cfg, component):
    require(component in ("transformer", "text_encoder"), "请选择底模主干或文本编码器")
    local = model.plan({**cfg["model"], "offline": True}, transformer_only=component == "transformer")
    paths = local.sources.get(component)
    label = "文本编码器" if component == "text_encoder" else "主干"
    require(paths and all(path not in local.missing.values() and path.is_file() for path in paths),
            f"缺少{label}文件，请先在本机补齐。量化不会下载文件")
    return paths


def source(roots, params, mode, component="transformer"):
    config = model_config(roots, params)
    model = REGISTRY.resolve(config).model
    with limited_to(authorized(roots)):
        paths = _sources(model, config, component)
        return packing.prepare(model, paths, mode, component=component)


def _entry(library, body):
    key = body.get("id")
    require(isinstance(key, str) and key and len(key) <= 120, "请选择已保存的底模")
    item = library.read(key)
    require(item["kind"] == "model", "只能量化底模条目")
    revision = body.get("revision")
    require(type(revision) is int and item["revision"] == revision, "底模条目已更新，请刷新后重试", status=409)
    group = item.get("collection")
    index = body.get("index", group["primary"] if group else 0)
    require(type(index) is int and 0 <= index < (len(group["entries"]) if group else 1), "请选择已有的路径组")
    require(not any(issue.get("index", 0) == index for issue in item["issues"]),
            "该路径组有失效路径，请先修复或选择其他路径组")
    params = group["entries"][index]["params"] if group else item["payload"]
    return item, index, params


def prepare(library, body):
    require(body.keys() <= {"id", "revision", "index", "mode", "component", "folder", "proof"}, "量化选项无效")
    item, index, params = _entry(library, body)
    roots = library.roots
    root = destination(roots, body.get("folder", ""))
    plan = source(roots, params, body.get("mode"), body.get("component", "transformer"))
    tag = "文本 " if plan.component == "text_encoder" else ""
    name = item["name"][:88].rstrip() + " · " + tag + packing.FORMATS[plan.mode]
    target = plain_path(root / f"{Path(plan.filename).stem}-{plan.signature[:10]}")
    free = shutil.disk_usage(root if root.exists() else root.parent).free
    extra = plan.config.stat().st_size if plan.config else 0
    request = dict(id=item["id"], revision=item["revision"], index=index,
                   mode=plan.mode, folder=body.get("folder", ""))
    if plan.component == "text_encoder":
        request["component"] = plan.component
    proof = fingerprint([request, params, plan.signature, str(target), plan.file_size])
    review = {
        **plan.summary, "name": name, "original": item["name"], "request": request, "proof": proof,
        "path": str(target / plan.component / plan.filename), "free_bytes": free,
        "exists": target.exists(), "sufficient": free >= plan.file_size + extra + 16 * 1024**2,
    }
    return Preview(plan, root, target, params, review)


def confirm(library, body):
    approved = prepare(library, body)
    review = approved.review
    require(body.get("proof") == review["proof"], "源文件、路径组或选项有变化，请重新预览", status=409)
    require(not review["exists"], "已有同名副本，请直接使用或更换保存目录", status=409)
    require(review["sufficient"], "目标磁盘空间不足，请更换保存目录", status=409)
    return approved


def register_copy(library, approved, path):
    """Override one component. Preserve all other references and the original entry."""
    roots = library.roots
    if not approved.review["request"]["folder"]:
        roots.add("models", approved.root)
    component = approved.plan.component
    params = {**approved.params, "model." + component: roots.reference(path, ("models",))}
    cfg = model_config(roots, params)
    model = REGISTRY.models[approved.plan.base]
    with limited_to(authorized(roots)):
        paths = _sources(model, cfg, component)
        require(path in paths, "量化副本路径未匹配，请手动导入")
        packing.validate_component(model, approved.plan, paths)
    name = approved.review["name"]
    for i in range(1, 101):
        try:
            label = name if i == 1 else f"{name} · {i}"
            saved = library.save(dict(kind="model", name=label, payload=params))
            return dict(id=saved["id"], name=label)
        except Problem as exc:
            if exc.info["code"] != "duplicate":
                raise
    raise Problem("已有过多同名条目，请手动添加量化副本")
