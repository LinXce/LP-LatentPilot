"""Named alternatives for one base model and ordered data subsets, separate from training config."""

from . import library_content as content
from .errors import Problem, require
from .library_order import normalized

LIMIT = 256
MAX_PATHS = 1024


def _entry(roots, kind, item, base, names, signatures, folders):
    require(isinstance(item, dict) and set(item) == {"name", "params"}, "路径组需要名称和参数")
    name, params = item["name"], item["params"]
    require(
        isinstance(name, str) and name.isprintable() and 0 < len(name.strip()) <= 80,
        "名称需要 1 到 80 个可见字符",
    )
    key = normalized(name)
    require(key not in names, "组内名称重复")
    names.add(key)
    bindings = {}
    info = content.validate(roots, kind, params, bindings=bindings)
    # Compare authorized filesystem paths, not the spelling of root aliases.
    signature = tuple(sorted((k, v) for k, v in bindings.items() if v))
    if kind == "model":
        require(not base or base == info["base_model"], "一个模型的所有路径组必须使用相同的底模类型")
        require(signature not in signatures, "该组的模型路径与已有组完全相同")
    else:
        require(signature not in signatures, "该组的数据目录重复")
        directory = bindings[content.DATA_PATH]
        require(directory not in folders, "该组的数据目录重复")
        for other, recursive in folders.items():
            require(
                not (
                    (recursive and directory.is_relative_to(other))
                    or (info["recursive"] and other.is_relative_to(directory))
                ),
                "目录与另一个递归读取的目录重叠，请关闭父目录的递归读取或选择其他目录",
            )
        folders[directory] = info["recursive"]
    signatures.add(signature)
    return {"name": name.strip(), "params": params}, info


def pack(roots, kind, group):
    require(kind in ("model", "dataset"), "只有模型与数据集支持路径组")
    require(isinstance(group, dict) and group.keys() <= {"primary", "entries", "note", "paired", "caption"}, "路径组格式无效")
    entries, primary, note = group.get("entries"), group.get("primary"), group.get("note", "")
    require(isinstance(entries, list) and 1 <= len(entries) <= LIMIT, f"请提供 1 到 {LIMIT} 个路径组或数据集")
    require(type(primary) is int and 0 <= primary < len(entries), "默认条目无效")
    paired = group.get("paired", False)
    require(type(paired) is bool, "配对标记无效")
    caption = group.get("caption", "")
    require(isinstance(caption, str) and len(caption) <= 4096 and "\0" not in caption and (paired or not caption),
            "配对图片的共用文本标签需在 4096 字以内")
    if paired:
        require(kind == "dataset" and len(entries) == 2 and primary == 0, "配对图片需要负向、正向两个目录")
    require(
        isinstance(note, str) and len(note) <= 2048 and all(c.isprintable() or c in "\r\n\t" for c in note),
        "备注需为 2048 字以内的文本",
    )
    results, parts = [], []
    names, signatures, folders = set(), set(), {}
    base, total = None, 0
    for index, item in enumerate(entries):
        try:
            entry, info = _entry(roots, kind, item, base, names, signatures, folders)
        except (ValueError, TypeError, OverflowError) as exc:
            label = "路径组" if kind == "model" else "数据集"
            raise Problem(
                f"第 {index + 1} 个{label} · {exc}",
                field=exc.info["field"] if isinstance(exc, Problem) else "",
            ) from exc
        base = info.get("base_model")
        total += info.get("paths", 1)
        require(total <= MAX_PATHS, f"一个条目最多绑定 {MAX_PATHS} 条路径")
        results.append(entry)
        parts.append(info)

    # Store an envelope only for explicitly saved collections. A normal GET
    # projects the selected default for clients that only know flat presets.
    data = {"primary": primary, "entries": results, "note": note.strip()}
    if paired:
        for entry in results:
            params = entry["params"]
            require(params.keys() == {content.DATA_PATH, "data.recursive"} and params["data.recursive"] is True,
                    "配对图片仅保存两个递归读取的图片目录")
        data["paired"] = True
        if caption.strip():
            data["caption"] = caption.strip()
    info = {
        **parts[primary],
        "groups": len(entries),
        "paths": total,
        "primary_name": results[primary]["name"],
    }
    if kind == "dataset":
        info["validation_count"] = sum(p["validation_only"] for p in parts)
    # Never send the full note and alternate names on paginated list calls.
    info["_keywords"] = normalized("\n".join([entry["name"] for entry in results] + [note]))
    if paired:
        info.update(paired=True, _keywords=info["_keywords"] + " 配对图片 slider")
    return {"format": 2, "collection": data}, info


def unpack(item):
    if item["kind"] in ("workflow", "preset"):
        return []
    payload = item["payload"]
    if payload.get("format") == 2 and "collection" in payload:
        group = item["collection"] = payload["collection"]
        item["payload"] = group["entries"][group["primary"]]["params"]
        return [entry["params"] for entry in group["entries"]]
    return [payload]


def path_issues(roots, item):
    problems = []
    for index, params in enumerate(unpack(item)):
        for field, value in params.items():
            if field not in (*content.MODEL_PATHS, *content.DATA_PATHS):
                continue
            for ref in value if isinstance(value, list) else [value]:
                try:
                    content.resolve_path(roots, field, ref)
                except Problem as exc:
                    issue = {"field": field, "ref": ref, "message": str(exc)}
                    if "collection" in item:
                        issue["index"] = index
                    problems.append(issue)
    return problems
