"""Compact training ranges from verified projection shapes, before device allocation."""

import math

from ..plan import learning_rate


def describe_layers(selection, cfg, layout, plan, start_step):
    if not getattr(layout, "spans", None) or selection.adapter.id not in ("lora", "lokr"):
        return None
    args = cfg["training"]
    method = selection.adapter.id
    options = cfg[method]
    exports = selection.adapter.projection_export(options, layout)
    base = args["learning_rate"]
    step = start_step + 1
    next_rate = learning_rate(args, step, plan.total_steps)
    ratio = options.get("up_lr_ratio", 1.)
    ranges = []
    # Each span selects the same projections and matrix shapes in every block.
    # Use the same export map as initialization checks, including the effective
    # LoKr alpha and the actual auto-selected factor for each projection.
    for index, blocks, names, targets in layout.spans:
        owner = layout.overrides.get(targets[0], options)
        rate = owner.get("learning_rate", base)
        rank = owner["rank"]
        alpha = exports.alpha_for(targets[0])
        detail = []
        for name, key in zip(names, targets, strict=True):
            shapes = exports.shapes[key]
            item = dict(name=name, trainable=sum(math.prod(shape) for shape in shapes.values()))
            if method == "lokr":
                item["factor"] = shapes["lokr_w1"][0]
            detail.append(item)
        ranges.append(dict(index=index, blocks=blocks, projections=detail,
                           trainable=(len(blocks) or 1) * sum(p["trainable"] for p in detail),
                           rank=rank, alpha=alpha, scale=alpha / rank if rank else 1.,
                           learning_rate=rate, next_lr=next_rate * (rate / base)))
    return dict(depth=layout.policy.depth, names=list(layout.policy.targets["all"]),
                next_step=step, method=method, up_lr_ratio=ratio, ranges=ranges)
