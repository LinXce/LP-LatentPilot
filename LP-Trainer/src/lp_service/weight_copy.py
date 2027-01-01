"""Explicit, non-overwriting transfer of a verified adapter to a chosen local folder."""

import shutil

from lp_trainer.files import atomic_file, plain_path, sha256, validate_name

from . import assets
from .errors import Problem, require


def destination(roots, ref, name):
    folder = roots.resolve(ref, ("output",))
    require(folder.is_dir(), "请选择已有的输出目录")
    require(not any((p / "resolved.json").is_file() and (p / "inputs.json").is_file()
                    for p in (folder, *folder.parents)), "请选择训练任务目录以外的位置")
    stem = validate_name(name, "权重名称")
    path = plain_path(folder / (stem + ".safetensors"))
    require(not path.exists(), "已有同名权重，请更换名称或目录", status=409)
    return path


def copy_weight(store, roots, key, body):
    require(not store.closing and isinstance(body.get("asset"), str), "请选择已核验的权重")
    _, item, source = assets.source(store, key, body["asset"], ("exports",))
    require(not item.get("inspect_only") and item["sha256"] == body.get("sha256"),
            "来源权重已变化，请重新选择", status=409)
    target = destination(roots, body.get("destination"), body.get("name"))
    try:
        with atomic_file(target, replace=False) as tmp:
            with source.open("rb") as src, tmp.open("xb") as dst:
                shutil.copyfileobj(src, dst, 2 ** 20)
            require(sha256(tmp) == item["sha256"], "复制期间内容发生变化，未写入目标文件", status=409)
    except FileExistsError as exc:
        raise Problem("已有同名权重，请更换名称或目录", status=409) from exc
    return {"path": str(target), "sha256": item["sha256"], "bytes": item["bytes"]}


def register(app, store, roots):
    @app.post("/api/v1/runs/{key}/copy-weight")
    def transfer(key: str, body: dict):
        return copy_weight(store, roots, key, body)
