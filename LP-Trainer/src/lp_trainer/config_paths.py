"""Resolve native document paths and guard writable destinations before a run."""

import os
from pathlib import Path

from .files import UserError, enclosing_run, plain_path


def resolve_path(key, value, base, adapter, *, resuming):
    if not value.strip() or "\0" in value:
        raise UserError(f"{key} 路径为空或无效")
    dest = Path(value)
    if dest.drive and not dest.is_absolute():
        raise UserError(f"{key} 不能使用驱动器相对路径")
    dest = base / dest
    if key.startswith("output.") or key in ("model.cache_dir", "runtime.cache_dir"):
        return str(plain_path(dest))
    if (resuming and key.startswith(adapter.id + ".")
            and key.split(".", 1)[1] in adapter.initialization_paths):
        # The checkpoint already contains the initialized matrices. Keep the
        # original path in its settings digest, even if the file was archived.
        return str(plain_path(dest))
    if key == "model.root":
        return str(dest.resolve())
    if not dest.exists():
        raise UserError(f"{key} 不存在 {dest}")
    return str(dest.resolve(strict=True))


def search_dirs(values, base):
    dirs = []
    for item in values:
        if (not isinstance(item, str) or not item.strip() or "\0" in item
                or (Path(item).drive and not Path(item).is_absolute())):
            raise UserError("model.search_dirs 需要非空目录名")
        dest = base / item
        if not dest.is_dir():
            raise UserError(f"model.search_dirs 中的目录不存在 {dest}")
        dirs.append(str(dest.resolve()))
    return list(dict.fromkeys(dirs))


def validate_model_paths(config, base):
    model = config["model"]
    if not model["root"]:
        model["root"] = str((base / "models").resolve())
    if model["root"] and Path(model["root"]).exists() and not Path(model["root"]).is_dir():
        raise UserError("model.root 必须是目录")
    for folder in (model["cache_dir"], config["runtime"]["cache_dir"]):
        if not folder:
            continue
        cache = Path(folder)
        if cache.exists() and not cache.is_dir():
            raise UserError(f"缓存路径必须为目录 {cache}")
        if ancestor := enclosing_run(cache):
            raise UserError(f"共享缓存不能指向历史任务目录 {ancestor}")


def validate_output(config, base, fields, directories):
    model, out, resume = config["model"], config["output"], config["resume"]
    if out["directory"] and out["parent"]:
        raise UserError("output.directory 和 output.parent 不能同时指定")
    if not (out["directory"] or out["parent"]):
        out["parent"] = str(plain_path(base / "runs"))
    target = Path(out["directory"] or out["parent"])
    protected = directories.copy()
    protected.extend(v for k, v in model.items() if fields["model." + k].path and v)
    if resume["state"]:
        protected.append(resume["state"])
    if resume["weights"]:
        # An individual initialization file can sit next to a new run. Keep
        # directory inputs and historical run trees protected independently.
        weights = Path(resume["weights"])
        if not weights.is_file() or weights.suffix.lower() != ".safetensors":
            raise UserError("resume.weights 需要已有的 .safetensors 权重文件")
        if target.is_relative_to(weights) or (out["directory"] and weights.is_relative_to(target)):
            raise UserError("权重文件不能与独占输出目录重叠")
    for ck in (config["runtime"]["cache_dir"], model["cache_dir"]):
        if not ck:
            continue
        cache = Path(ck)
        if any(cache.is_relative_to(Path(d)) for d in directories):
            raise UserError(f"缓存目录无效或位于数据集内 {cache}")
        if out["directory"] and cache.is_relative_to(target):
            raise UserError(f"缓存目录不能位于独占输出目录内 {cache}")
    for source in protected:
        src = Path(source)
        if target.is_relative_to(src.parent if src.is_file() else src):
            raise UserError(f"输出不得位于输入目录内 {target}")
    # Staged commands may reopen their explicit run, but not a child of another run.
    if ancestor := enclosing_run(target, include_self=not out["directory"]):
        raise UserError(f"输出目录位于历史任务内 {ancestor}")
    if out["directory"] and os.path.lexists(target) and not target.is_dir():
        raise UserError(f"输出目录无效 {target}")
