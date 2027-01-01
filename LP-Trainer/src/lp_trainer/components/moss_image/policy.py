"""Resolve MOSS projection ownership once, before any tensors are allocated."""

import math

from ...models.moss_layout import TARGETS, moss_policy
from ..projection_policy import validate_groups as check_groups


def validate_groups(options, depth=42):
    check_groups(options, depth, TARGETS)


def resolve_layout(dit, options, default_lr):
    result = moss_policy(dit).layout(options, default_lr)
    if rank := options.get("mod_rank"):
        name = "shared_block_modulation"
        alpha = options["mod_alpha"] or options["alpha"] * math.sqrt(rank / options["rank"])
        result[name] = dit["dim"], dit["dim"]*6
        result.spans.append((0, [], (name,), (name,)))
        result.overrides[name] = dict(rank=rank, alpha=alpha, learning_rate=default_lr, modulation=True)
        result.groups.append(dict(index=0, targets=1, rank=rank, alpha=alpha, learning_rate=default_lr,
                                  trainable=rank*dit["dim"]*7 + (dit["dim"]*6 if options.get("dora") else 0)))
    return result


def first_adapted(options):
    if options.get("mod_rank"):
        return 0
    return min(min(item.get("blocks", []),default=0) for item in options.get("groups") or [options])


def max_rank(options):
    return max(options.get("mod_rank",0),
               *(item.get("rank",options["rank"]) for item in options.get("groups") or [options]))
