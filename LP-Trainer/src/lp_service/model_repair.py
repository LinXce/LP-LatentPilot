"""Repair path grants, not training records. A batch publishes one resources.json or nothing."""

import json
from collections import defaultdict
from copy import copy
from pathlib import Path

from lp_trainer.files import file_stamp, fingerprint, plain_path, read_json, write_json

from .catalog import BASE, MODEL_PATHS
from .errors import Problem, require
from .library_content import resolve_path
from .model_scan import verify
from .resources import safe_root


def _parameters(document):
    if isinstance(document, dict):
        if any(k in document for k in MODEL_PATHS):
            yield {k: v for k, v in document.items() if k in MODEL_PATHS or k == BASE}
        for value in document.values():
            yield from _parameters(value)
    elif isinstance(document, list):
        for child in document:
            yield from _parameters(child)


def _refs(roots, params):
    for field, value in params.items():
        if field not in MODEL_PATHS:
            continue
        for ref in value if isinstance(value, list) else [value]:
            if isinstance(ref, str) and ref.startswith("@models_"):
                yield field, roots.relocated(ref)


def _scan(library):
    roots = library.roots
    library.workflows.sync()
    with library.store.connection() as db:
        rows = db.execute("SELECT id,kind,name,payload,revision,file_path,file_hash FROM library "
                          "WHERE kind IN ('model','workflow','preset') ORDER BY kind,name").fetchall()
    usages = defaultdict(list)
    for row in rows:
        data = library.workflows.read(row) if row["kind"] == "workflow" else json.loads(row["payload"])
        for params in _parameters(data):
            for field, ref in _refs(roots, params):
                usages[ref].append((field, row, params))
    grants = {r["ref"]: r for r in roots.describe() if r["role"] == "models"}
    groups = {}
    for ref in [*grants, *usages]:
        base, _, tail = ref.partition("/")
        grant = grants.get(base)
        if not grant:
            continue
        folders = usages.get(ref, [])
        if grant["available"]:
            if not tail:
                continue
            try:
                for field, _, _ in folders:
                    resolve_path(roots, field, ref)
                continue
            except ValueError:
                pass
            key = ref
        else:
            key = base
        entry = groups.setdefault(key, dict(source=key, old=str(Path(grant["path"]) / (tail if key == ref else "")),
                                            file=key != base and tail.lower().endswith(".safetensors"),
                                            models=[], workflows=[], presets=[], references=[]))
        entry["references"].extend((field, ref, row["id"], row["revision"]) for field, row, _ in folders)
        for field, row, _ in folders:
            names = entry[row["kind"] + "s"]
            if row["name"] not in names:
                names.append(row["name"])
    return groups, usages


def _nearby(roots, parent, entry):
    old, options = Path(entry["old"]), set()
    # Match the longest preserved directory suffix. Never scan the whole replacement drive.
    for n in range(1, min(len(old.parts), 8)):
        trial = parent.joinpath(*old.parts[-n:])
        try:
            if (plain_path(trial).is_file() if entry["file"] else plain_path(trial).is_dir()):
                options.add(roots.reference(trial, ("models",)))
        except (OSError, ValueError):
            continue
    if not entry["file"] and old.name.casefold() == parent.name.casefold():
        options.add(roots.reference(parent, ("models",)))
    if len(options) == 1:
        return options.pop()
    return ""


def _public(group):
    return {key: value for key, value in group.items() if key != "references"}


def missing(library, parent=None):
    groups, _ = _scan(library)
    if parent:
        folder = library.roots.resolve(parent, ("models",))
        require(folder.is_dir(), "请选择移动后的模型目录")
        for row in groups.values():
            row["suggested"] = _nearby(library.roots, folder, row)
    return {"items": list(map(_public, groups.values()))}


def _prepare(library, moves):
    require(isinstance(moves, dict) and 0 < len(moves) <= 128, "请选择 1 到 128 条需要修复的路径")
    roots = library.roots
    groups, usages = _scan(library)
    trial = copy(roots)
    trial.items = dict(roots.items)
    changes, stamps, checks = [], [], {}
    for source, target in moves.items():
        require(source in groups, "路径已恢复或已被修改，请刷新", status=409)
        group = groups[source]
        destination = roots.resolve(target, ("models",))
        require(destination.is_file() if group["file"] else destination.is_dir(), "新旧路径类型不一致")
        key, _, tail = source[1:].partition("/")
        record = dict(trial.items[key])
        if tail:
            record["relocated"] = {**record.get("relocated", {}), tail: roots.relocated(target)}
        else:
            safe_root(destination)
            record.update(path=str(destination), name=destination.name, project=False)
        trial.items[key] = record
        stamps.append((group, target, str(destination), file_stamp(destination.stat())))
        changes.append({**_public(group), "new": str(destination)})
    for group in changes:
        source = group["source"]
        for field, ref, _, _ in groups[source]["references"]:
            file = resolve_path(trial, field, ref)
            stamps.append((str(file), file_stamp(file.stat())))
            for _, row, params in usages[ref]:
                if BASE in params and row["kind"] in ("model", "workflow"):
                    checks[fingerprint(params)] = (row["name"], params)
    warnings = []
    for name, params in checks.values():
        if any(not _ready(trial, field, ref) for field, ref in _refs(trial, params)):
            warnings.append(f"{name} 还有其他失效路径，请继续修复。")
            continue
        try:
            result = verify(trial, params)
        except (ValueError, OSError, KeyError, IndexError, TypeError, OverflowError, RecursionError) as exc:
            raise Problem(f"{name} 的新目录验证失败。{exc}") from exc
        # Partial manual entries are legal, but a completely unrelated folder cannot repair a model.
        require(any(p["files"] for p in result["parts"]), f"{name} 的新目录未找到匹配分件")
        require(not result.get("incompatible"), f"{name} 的新目录包含不匹配的模型分件，请重新选择")
        if result["missing"]:
            warnings.append(f"{name} 的分件尚不完整，请在训练前检查。")
        stamps.append(result.get("proof") or result["parts"])
    return trial.items, dict(items=changes, warnings=list(dict.fromkeys(warnings)),
                             proof=fingerprint([stamps, trial.items]))


def _ready(roots, field, ref):
    try:
        resolve_path(roots, field, ref)
        return True
    except (OSError, ValueError):
        return False


def preview(library, moves):
    return _prepare(library, moves)[1]


def apply(library, moves, proof):
    roots = library.roots
    with library.store.idle_operation("修复模型路径"), roots.lock:
        updated, review = _prepare(library, moves)
        require(proof and proof == review["proof"] and read_json(roots.path) == roots.items,
                "条目、路径或文件已变化，请重新预览", status=409)
        write_json(roots.path, updated)
        roots.items = updated
    return {"count": len(moves)}
