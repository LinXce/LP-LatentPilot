"""Projection selection, shape validation and group ownership for homogeneous DiT blocks."""

import math
from collections.abc import Callable
from dataclasses import dataclass

from ..files import UserError
from .base import Field
from .rates import layer_rates, ranges


class PolicyLayout(dict):
    """Projection keys stay native in checkpoints. External adapters may use aliases."""

    def __init__(self, *, include_bias=False):
        super().__init__()
        self.overrides = {}
        self.groups = []
        self.spans = []
        self.policy = None
        self.include_bias = include_bias
        self.export_names = {}
        self.lr_factors = {}


def selected_projections(presets, target, custom):
    allowed = presets["all"]
    if target == "custom":
        if (not custom or any(type(n) is not str or n not in allowed for n in custom)
                or len(set(custom)) != len(custom)):
            raise UserError("projections 需要不重复的投影名，可选 " + ", ".join(allowed))
        return tuple(n for n in allowed if n in custom)
    if custom:
        raise UserError("projections 仅用于 targets = custom")
    if not isinstance(target, str) or target not in presets:
        raise UserError("不支持的目标投影")
    return presets[target]


def validate_blocks(blocks, depth, field):
    if (not isinstance(blocks, (list, tuple))
            or any(type(b) is not int or not 0 <= b < depth for b in blocks)
            or len(set(blocks)) != len(blocks)):
        raise UserError(f"{field} 层号必须在 0 至 {depth-1} 内且不重复")


def _number(group, key, i, low, high):
    if key not in group:
        return
    value = group[key]
    if (type(value) not in (float, int) or not low <= value <= high or not math.isfinite(value)
            or (key == "rank" and type(value) is not int)):
        raise UserError(f"lora.groups 第 {i} 组 {key} 范围为 {low} 至 {high}")


def validate_groups(options, depth, targets):
    groups = options.get("groups", [])
    if not isinstance(groups, list):
        raise UserError("lora.groups 必须是有序分组列表")
    if not groups:
        return
    if options.get("blocks") or options.get("targets", "all") != "all" or options.get("projections"):
        raise UserError("lora.groups 与独立训练范围不能同时设置，请把范围填入对应分组")
    if len(groups) > depth * len(targets["all"]):
        raise UserError("lora.groups 分组数量超过投影总数")
    allowed = {"blocks", "targets", "projections", "rank", "alpha", "learning_rate"}
    owners = {}
    for i, item in enumerate(groups, 1):
        if not isinstance(item, dict) or item.keys() - allowed:
            raise UserError(f"lora.groups 第 {i} 组需要参数表，仅支持 {', '.join(sorted(allowed))}")
        blocks = item.get("blocks", [])
        validate_blocks(blocks, depth, f"lora.groups 第 {i} 组")
        target, custom = item.get("targets", "all"), item.get("projections", [])
        if not isinstance(target, str) or not isinstance(custom, list):
            raise UserError(f"lora.groups 第 {i} 组投影类型无效")
        try:
            names = selected_projections(targets, target, custom)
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


@dataclass(frozen=True)
class ProjectionPolicy:
    depth: int
    targets: dict[str, tuple[str, ...]]
    sizes: dict[str, tuple[int, int]]
    pattern: str | Callable[[int, str], str]
    include_bias: bool = False

    def __post_init__(self):
        if (self.depth < 1 or not self.sizes or set(self.targets["all"]) != self.sizes.keys()
                or "custom" in self.targets or any(not names or len(names) != len(set(names))
                or not self.sizes.keys() >= set(names) for names in self.targets.values())):
            raise ValueError("底模投影规格不完整")

    def fields(self):
        return {
            "targets": Field("all", "参与微调的投影类型", (*self.targets, "custom")),
            "projections": Field([], "自定义投影，至少选择一项且不重复。可选 " + "、".join(self.targets["all"])),
            "blocks": Field([], f"从 0 到 {self.depth-1} 的训练块编号，空列表表示全部"),
        }

    def describe(self):
        return {"depth": self.depth, "targets": {k: list(v) for k, v in self.targets.items()},
                "sizes": {name: list(dims) for name, dims in self.sizes.items()}}

    def validate(self, cfg):
        method = cfg["components"]["adapter"]
        options = cfg[method]
        validate_blocks(options.get("blocks", []), self.depth, f"{method}.blocks")
        selected_projections(self.targets, options.get("targets", "all"), options.get("projections", ()))
        validate_groups(options, self.depth, self.targets)
        if options.get("block_lr"):
            options["block_lr"] = ranges(options["block_lr"], self.depth, f"{method}.block_lr")
        if groups := options.get("groups"):
            options["groups"] = [{k: float(v) if k in ("alpha", "learning_rate") else v
                                  for k, v in group.items()} for group in groups]

    def _key(self, i, name):
        if callable(self.pattern):
            return self.pattern(i, name)
        return self.pattern.format(i=i, name=name)

    def layout(self, options, default_lr):
        groups = options.get("groups", [])
        validate_groups(options, self.depth, self.targets)
        result = PolicyLayout(include_bias=self.include_bias)
        result.policy = self
        factors = layer_rates(options.get("block_lr", []), self.depth)
        for idx, group in enumerate(groups or [options], 1):
            blocks = group.get("blocks", [])
            validate_blocks(blocks, self.depth, "blocks")
            names = selected_projections(self.targets, group.get("targets", "all"), group.get("projections", []))
            indices = sorted(blocks) or list(range(self.depth))
            targets = {self._key(i, n): self.sizes[n] for i in indices for n in names}
            if len(targets) != (len(blocks) or self.depth) * len(names) or targets.keys() & result.keys():
                raise UserError("训练范围映射到重复的底模投影")
            result.update(targets)
            if factors:
                by_factor = {}
                for i in indices:
                    factor = factors.get(i, 1.)
                    by_factor.setdefault(factor, []).append(i)
                    for n in names:
                        result.lr_factors[self._key(i, n)] = factor
                for subset in by_factor.values():
                    keys = tuple(self._key(subset[0], n) for n in names)
                    result.spans.append((idx, subset, names, keys))
            else:
                result.spans.append((idx, indices, names, tuple(targets)[:len(names)]))
            if groups or options.get("mod_rank"):
                opts = {"rank": group.get("rank", options["rank"]), "alpha": group.get("alpha", options["alpha"]),
                        "learning_rate": group.get("learning_rate", default_lr)}
                result.overrides.update(dict.fromkeys(targets, opts))
                result.groups.append({"index": idx, "targets": len(targets), **opts,
                                      "trainable": opts["rank"]*sum(a+b for a, b in targets.values())
                                      + (sum(b for _, b in targets.values()) if options.get("dora") else 0)})
        return result
