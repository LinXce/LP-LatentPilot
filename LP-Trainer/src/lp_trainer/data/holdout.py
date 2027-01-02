"""Seeded, image-content-disjoint validation sets, independent of filesystem order."""

import hashlib
import math

from ..files import UserError


def _order(key, seed):
    return hashlib.sha256(f"{seed}:{key}".encode("ascii")).digest()


def _stage_candidates(samples, ordered):
    """Reserve a training example in every stage before applying the split."""
    priority = {key: i for i, key in enumerate(ordered)}
    keep = {}
    for row in samples:
        if row.get("regularization"):
            continue
        # Photos used as regularizers elsewhere already stay in training.
        end = row["data_end"]
        keep[end] = max(keep.get(end, -1), priority.get(row["image_hash"], len(ordered)))
    protected = set(keep.values())
    return [key for i, key in enumerate(ordered) if i not in protected]


def partition(samples, config):
    ratio = config.get("validation_split", 0.)
    if not ratio and not any(s.get("validation") for s in samples):
        return samples
    reserved = {s["image_hash"] for s in samples if s.get("validation")}
    if reserved and ratio:
        raise UserError("data.validation_split 与独立验证目录不能同时使用")
    training = {s["image_hash"] for s in samples if not s.get("validation")}
    if training & reserved:
        raise UserError("data.validation_only 验证集有与训练集内容相同的图片，请排除重复文件")
    if not training:
        raise UserError("data.validation_only 至少保留一个用于训练的目录")
    if ratio:
        regularization = {s["image_hash"] for s in samples if s.get("regularization")}
        training -= regularization
        if len(training) < 2:
            raise UserError("data.validation_split 至少需要两张内容不同的图片，正则化图片除外")
        n = min(len(training) - 1, max(1, int(len(training) * ratio + 0.5)))
        ordered = sorted(training, key=lambda key: _order(key, config["validation_seed"]))
        if config.get("stages"):
            ordered = _stage_candidates(samples, ordered)
            if len(ordered) < n:
                raise UserError("data.validation_split 留出后有阶段没有训练图片，请降低比例或增加图片")
        reserved = set(ordered[:n])
    result = []
    for item in samples:
        if item["image_hash"] not in reserved:
            result.append(item)
        elif not item["flip"]:
            result.append({**item, "validation": True})
    return result


def validation_indices(samples, config):
    """Evaluate the same original once, with no training repeats or augmentation."""
    choices = {}
    for index, row in enumerate(samples):
        if row.get("validation") and not row.get("flip"):
            first = choices.setdefault(row["image_hash"], index)
            if row.get("data_end") and math.prod(row["bucket"]) > math.prod(samples[first]["bucket"]):
                choices[row["image_hash"]] = index
    if not choices:
        return []
    keys = sorted(choices, key=lambda key: _order(key, config["validation_seed"]))
    limit = config.get("validation_limit", 0) or len(keys)
    return [choices[key] for key in keys[:limit]]
