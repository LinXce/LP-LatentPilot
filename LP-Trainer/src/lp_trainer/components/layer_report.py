"""Compact training ranges from verified projection shapes, before device allocation."""

import math

from ..plan import learning_rate
from .adapters import PROJECTION_METHODS


def describe_layers(selection, cfg, layout, plan, start_step):
    if not getattr(layout, "spans", None) or selection.adapter.id not in PROJECTION_METHODS:
        return None
    args = cfg["training"]
    method = selection.adapter.id
    options = cfg[method]
    exports = selection.adapter.projection_export(options, layout)
    base = args["learning_rate"]
    step = start_step + 1
    next_rate = learning_rate(args, step, plan.total_steps, stages=getattr(plan, "stages", None))
    ratio = options.get("up_lr_ratio", 1.)
    ranges = []
    # Each span selects the same projections and matrix shapes in every block.
    # Use the same export map as initialization checks, including the effective
    # LoKr alpha and the actual auto-selected factor for each projection.
    for index, blocks, names, targets in layout.spans:
        owner = layout.overrides.get(targets[0], options)
        factor = getattr(layout, "lr_factors", {}).get(targets[0], 1.)
        rate = owner.get("learning_rate", base)
        rank = owner.get("rank", 0)
        alpha = exports.alpha_for(targets[0])
        detail = []
        for name, key in zip(names, targets, strict=True):
            shapes = exports.shapes[key]
            item = dict(name=name, trainable=sum(math.prod(shape) for shape in shapes.values()))
            if method == "lokr":
                item["factor"] = shapes["lokr_w1"][0]
            if method == "boft":
                stages, groups, width, _ = shapes["oft_blocks"]
                item.update(stages=stages, block_size=width, block_count=groups)
            detail.append(item)
        extra = {}
        if options.get("block_lr"):
            extra.update(block_ratio=factor, group_index=index)
        elif options.get("groups") and options.get("block_ranks"):
            extra["group_index"] = index
        if options.get("block_lr") or options.get("block_ranks"):
            index = len(ranges)+1 if index else 0
        ranges.append(dict(index=index, blocks=blocks, projections=detail,
                           trainable=(len(blocks) or 1) * sum(p["trainable"] for p in detail),
                           rank=rank, alpha=alpha, scale=alpha / rank if rank else 1.,
                           learning_rate=rate * factor, next_lr=next_rate * ((rate / base) * factor), **extra))
    report = dict(depth=layout.policy.depth, names=list(layout.policy.targets["all"]),
                  next_step=step, method=method, up_lr_ratio=ratio, ranges=ranges)
    if options.get("dora"):
        report["dora_lr_ratio"] = options.get("dora_lr_ratio", 1.)
    if stages := getattr(plan, "stages", None):
        from ..phases import window
        from .projection_policy import selected_projections

        stage = window(stages, step)
        active = selected_projections(layout.policy.targets, stage["targets"], stage["projections"])
        report["stage"] = dict(index=stage["index"], blocks=stage["blocks"], projections=active,
                               modulation=not stage["blocks"] and stage["targets"] == "all")
    return report
