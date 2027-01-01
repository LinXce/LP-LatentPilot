"""Immutable, relative image adjustments and comma-delimited text label edits."""

import math
from pathlib import PureWindowsPath

from ..files import UserError

_LIMIT = 10000


def _label(value):
    return (type(value) is str and value == value.strip() and 0 < len(value) <= 256
            and value.isprintable() and "," not in value)


def changes(items):
    if not isinstance(items, list) or len(items) > _LIMIT:
        raise UserError(f"data.edits 应为列表，最多 {_LIMIT} 项")
    images, rules = {}, []
    for item in items:
        if not isinstance(item, dict):
            raise UserError("data.edits 需要图片调整或标签操作")
        keys = set(item)
        if "action" in item:
            replace = item["action"] == "replace"
            if (item["action"] not in ("add", "remove", "replace")
                    or keys != ({"action", "tag", "to"} if replace else {"action", "tag"})
                    or not _label(item["tag"]) or (replace and not _label(item["to"])) or len(rules) >= 128):
                raise UserError("data.edits 标签操作无效，单个标签不能含逗号，最多 128 条规则")
            rules.append(item)
            continue
        name = item.get("image")
        if (not isinstance(name, str) or not name.isprintable() or len(name) > 4096 or PureWindowsPath(name).anchor
                or "\\" in name or ":" in name or any(s in ("", ".", "..") for s in name.split("/"))
                or name.casefold() in images or not {"image"} < keys <= {"image", "x", "y", "exclude"}
                or type(item.get("exclude", False)) is not bool):
            raise UserError("data.edits 图片名应为不重复的目录内相对路径，按 / 分隔")
        for axis in ("x", "y"):
            v = item.get(axis, .5)
            if type(v) not in (int, float) or not 0 <= v <= 1:
                raise UserError("data.edits 裁切位置应在 0 到 1 之间")
        images[name.casefold()] = item
    return images, rules


def labels(text, rules):
    if not rules:
        return text
    items = [part.strip() for part in text.split(",") if part.strip()]
    for rule in rules:
        tag = rule["tag"]
        if rule["action"] == "add":
            if tag not in items:
                items.append(tag)
        elif rule["action"] == "remove":
            items = [part for part in items if part != tag]
        else:
            items = [rule["to"] if part == tag else part for part in items]
        items = list(dict.fromkeys(items))
    result = ", ".join(items)
    if not result or len(result.encode()) > 2**20:
        raise UserError("data.edits 调整后文本标签为空或超过 1 MiB，请检查规则")
    return result


def mixture(subsets):
    groups = {}
    for row in subsets:
        ratio = row.get("sampling_share", 0)
        if row.get("validation_only"):
            if ratio:
                raise UserError("data.sampling_share 验证集不参与采样配比")
            continue
        if ratio and row.get("repeats", 1) != 1:
            raise UserError("data.sampling_share 与自定义重复次数互斥，请选择一种")
        groups[row["directory"]] = ratio
    if not any(groups.values()):
        return {}
    if not all(groups.values()) or len(groups) < 2:
        raise UserError("data.sampling_share 需连接至少两个训练数据集，并为每个训练集填写正整数份数")
    divisor = math.gcd(*groups.values())
    return {k: v // divisor for k, v in groups.items()}


def allocate(samples, subsets):
    """Smallest exact ratio that visits every variant. Stable before epoch shuffling."""
    shares = mixture(subsets)
    if not shares:
        return samples
    groups = {folder: [] for folder in shares}
    for row in samples:
        if not row.get("validation"):
            groups[row["directory"]].append(row)
    if not all(groups.values()):
        raise UserError("data.sampling_share 排除或划分验证集后，有参与配比的目录没有训练样本")
    unit = max((len(group) + shares[k] - 1) // shares[k] for k, group in groups.items())
    for name, group in groups.items():
        total = unit * shares[name]
        if total > len(group) * 1000:
            raise UserError("data.sampling_share 会导致单张图片重复超过 1000 次，请减小比例差距")
        whole, extra = divmod(total, len(group))
        for i, row in enumerate(sorted(group, key=lambda s: (s["image_hash"], s["flip"]))):
            row["repeats"] = whole + (i < extra)
    return samples
