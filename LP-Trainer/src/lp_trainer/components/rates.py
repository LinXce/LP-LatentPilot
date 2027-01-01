"""Layer-level learning rates shared by model policies, the report and both adapters."""

from ..files import UserError
from .base import Field

BLOCK_LR = Field([], "按连续的层号区间设置学习率倍率。范围含两端且不能重叠，未指定层为 1。仅作用于已选择的层，与分组、阶段和投影倍率相乘。")


def ranges(items, depth=4096, key="block_lr"):
    if not isinstance(items, list) or len(items) > depth:
        raise UserError(f"{key} 需要至多 {depth} 项区间")
    normalized = []
    for i, row in enumerate(items, 1):
        if not isinstance(row, dict) or row.keys() != {"start", "end", "ratio"}:
            raise UserError(f"{key} 第 {i} 项请指定 start、end 和 ratio")
        start, end, ratio = row["start"], row["end"], row["ratio"]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end < depth:
            raise UserError(f"{key} 第 {i} 项层号必须在 0 至 {depth-1} 内且起点不大于终点")
        if type(ratio) not in (int, float) or not 1e-6 <= ratio <= 1000.:
            raise UserError(f"{key} 第 {i} 项倍率必须在 0.000001 至 1000 内，冻结请使用训练范围")
        normalized.append(dict(start=start, end=end, ratio=float(ratio)))
    normalized.sort(key=lambda item: item["start"])
    for left, right in zip(normalized, normalized[1:], strict=False):
        if left["end"] >= right["start"]:
            raise UserError(f"{key} 第 {right['start']} 层被重复设置")
    return normalized


def layer_rates(items, depth):
    return {i: row["ratio"] for row in ranges(items, depth)
            for i in range(row["start"], row["end"] + 1)}


def scaled_groups(params, layout, options, base_lr):
    """Exactly one group per distinct effective factor, including the unmodified tensors."""
    overrides = getattr(layout, "overrides", {})
    factors = getattr(layout, "lr_factors", {})
    up, magnitude = options.get("up_lr_ratio", 1.), options.get("dora_lr_ratio", 1.)
    if not overrides and not factors and up == magnitude == 1.:
        return None
    groups = {}
    for name, param in params.items():
        target, side = name.rsplit(".", 1)
        rate = overrides.get(target, {}).get("learning_rate", base_lr)
        scale = (rate / base_lr) * factors.get(target, 1.)
        scale *= up if side == "up" else magnitude if side == "magnitude" else 1.
        groups.setdefault(scale, []).append(param)
    if set(groups) != {1.}:
        return [{"params": tensors, "lr_scale": scale} for scale, tensors in groups.items()]
    return None
