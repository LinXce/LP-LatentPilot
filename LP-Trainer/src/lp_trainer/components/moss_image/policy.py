"""Resolve MOSS projection ownership once, before any tensors are allocated."""

import math

from ...files import UserError
from ...models.moss_layout import PROJECTIONS, projections, selected_projections


class PolicyLayout(dict):
    """Dimensions stay compatible with existing model and adapter interfaces."""

    def __init__(self):
        super().__init__()
        self.overrides = {}
        self.groups = []


def _number(group, key, i, low, high):
    if key not in group:
        return
    value = group[key]
    if (type(value) not in (float, int) or not low <= value <= high or not math.isfinite(value)
            or (key == "rank" and type(value) is not int)):
        raise UserError(f"lora.groups 第 {i} 组 {key} 范围为 {low} 至 {high}")


def validate_groups(options, depth=42):
    groups = options.get("groups", [])
    if not isinstance(groups, list):
        raise UserError("lora.groups 必须是有序分组列表")
    if not groups:
        return
    if options.get("blocks") or options.get("targets", "all") != "all" or options.get("projections"):
        raise UserError("lora.groups 与独立训练范围不能同时设置，请把范围填入对应分组")
    if len(groups) > depth * len(PROJECTIONS):
        raise UserError("lora.groups 分组数量超过投影总数")
    allowed = {"blocks", "targets", "projections", "rank", "alpha", "learning_rate"}
    owners = {}
    for i, item in enumerate(groups, 1):
        if not isinstance(item, dict) or item.keys() - allowed:
            raise UserError(f"lora.groups 第 {i} 组需要参数表，仅支持 {', '.join(sorted(allowed))}")
        blocks = item.get("blocks", [])
        if (not isinstance(blocks, list) or any(type(b) is not int or b<0 or b>=depth for b in blocks)
                or len(set(blocks)) != len(blocks)):
            raise UserError(f"lora.groups 第 {i} 组层号必须在 0 至 {depth-1} 内且不重复")
        target, custom = item.get("targets", "all"), item.get("projections", [])
        if not isinstance(target, str) or not isinstance(custom, list):
            raise UserError(f"lora.groups 第 {i} 组投影类型无效")
        try:
            names = selected_projections(target, custom)
        except UserError as exc:
            raise UserError(f"lora.groups 第 {i} 组 {exc}") from exc
        _number(item, "rank", i, 1, 256)
        _number(item, "alpha", i, 1e-6, 4096)
        _number(item, "learning_rate", i, 1e-12, 1.)
        for index in blocks or range(depth):
            for name in names:
                previous = owners.setdefault((index, name), i)
                if previous != i:
                    raise UserError(f"lora.groups 第 {previous} 和第 {i} 组重复选择第 {index} 层的 {name}")


def resolve_layout(dit, options, default_lr):
    groups = options.get("groups", [])
    validate_groups(options, dit["num_layers"])
    if not groups and not options.get("mod_rank"):
        return projections(dit, options["targets"], options["blocks"], options.get("projections", ()))
    result = PolicyLayout()
    for idx, group in enumerate(groups or [options], 1):
        targets = projections(dit, group.get("targets", "all"), group.get("blocks", []),
                              group.get("projections", []))
        opts = {"rank":group.get("rank",options["rank"]), "alpha":group.get("alpha",options["alpha"]),
                "learning_rate":group.get("learning_rate",default_lr)}
        result.update(targets)
        result.overrides.update(dict.fromkeys(targets, opts))
        result.groups.append({"index":idx, "targets":len(targets), **opts,
                              "trainable":opts["rank"]*sum(a+b for a,b in targets.values())})
    if rank := options.get("mod_rank"):
        name = "shared_block_modulation"
        alpha = options["mod_alpha"] or options["alpha"] * math.sqrt(rank / options["rank"])
        result[name] = dit["dim"], dit["dim"]*6
        result.overrides[name] = dict(rank=rank, alpha=alpha, learning_rate=default_lr, modulation=True)
        result.groups.append(dict(index=0, targets=1, rank=rank, alpha=alpha, learning_rate=default_lr,
                                  trainable=rank*dit["dim"]*7))
    return result


def first_adapted(options):
    if options.get("mod_rank"):
        return 0
    return min(min(item.get("blocks", []),default=0) for item in options.get("groups") or [options])


def max_rank(options):
    return max(options.get("mod_rank",0),
               *(item.get("rank",options["rank"]) for item in options.get("groups") or [options]))
