"""Summarize one training plan without reading files or expanding complete epochs."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..plan import buckets, cursor, epoch_batches

# No proportional expansion for large repeat counts in a UI preflight.
_SHUFFLE_LIMIT = 200_000


def batch_detail(args, samples, plan, start=0, check=None):
    if getattr(plan, "data_stages", None):
        return _arranged_detail(args, samples, plan, start, check)
    resolutions = {}
    sources = {}
    for sample in samples:
        directory = sample["directory"]
        if directory not in sources:
            sources[directory] = dict(index=len(sources) + 1, name=Path(directory).name,
                                      files=0, validation=0, variants=0, repeats=sample["repeats"], raw=0)
        row = sources[directory]
        if sample.get("validation"):
            row["validation"] += int(not sample["flip"])
        else:
            repeats = sample["repeats"]
            if not row["variants"]:
                row["repeats"] = repeats
            elif row["repeats"] != repeats:
                row["repeats_max"] = max(row.get("repeats_max", row["repeats"]), repeats)
                row["repeats"] = min(row["repeats"], repeats)
            row["files"] += int(not sample["flip"] and not sample.get("scale_variant"))
            row["variants"] += 1
            if sample.get("text_slider"):
                row["raw"] = plan.examples
            else:
                row["raw"] += sample["repeats"]
            # Preserve rows trigger an extra frozen forward for their microbatch.
            # Count before dropping mixed tails, whose membership changes each epoch.
            if sample.get("regularization") == "preserve":
                resolutions.setdefault(tuple(sample["bucket"]), Counter())["preserve_raw"] += repeats

    per_epoch = Counter()
    uncertain = set()
    for group in buckets(args, samples, track=True):
        part = resolutions.setdefault(group.resolution, Counter())
        full, tail = divmod(group.kept, group.size)
        part.update(raw=group.count, dropped=group.dropped, batches=full + bool(tail), kept=group.kept)
        for directory, count in group.sources.items():
            if group.dropped and group.kept and len(group.sources) > 1:
                uncertain.add(directory)
                per_epoch[directory] += count * group.kept / group.count
            else:
                per_epoch[directory] += group.kept if group.dropped else count

    # A partial epoch follows the actual shuffled microbatches used by the trainer.
    # Bound replay for the two partial epochs and mixed-source dropped tails.
    count = plan.examples + plan.dropped
    accumulation = args["gradient_accumulation_steps"]
    begin, first = cursor(start, plan.batches, accumulation)
    end, last = cursor(plan.total_steps, plan.batches, accumulation)
    exact_total = True
    approximate = set()
    partial_total = 0
    order = None
    cached_epoch = None

    def interval(epoch, left, right):
        nonlocal exact_total, order, cached_epoch
        if check:
            check()
        if count > _SHUFFLE_LIMIT:
            if len(per_epoch) > 1 or plan.batch_min != plan.batch_max:
                approximate.update(per_epoch)
            exact_total = plan.batch_min == plan.batch_max
            return Counter({key: value * (right - left) / plan.batches for key, value in per_epoch.items()})
        if cached_epoch != epoch:
            order = epoch_batches(samples, args["batch_size"], args["seed"], epoch, settings=args)
            cached_epoch = epoch
        seen = Counter()
        for i in range(left, right):
            if check and i % 4096 == 0:
                check()
            for index in order[i]:
                seen[samples[index]["directory"]] += 1
        return seen

    remaining = Counter()
    if begin == end:
        remaining.update(interval(begin, first, last))
        if first and plan.batch_min != plan.batch_max:
            partial_total = sum(interval(end, 0, first).values())
        else:
            partial_total = first * plan.batch_min
        partial_total += sum(remaining.values())
    else:
        if first:
            remaining.update(interval(begin, first, plan.batches))
            begin += 1
        complete = end - begin
        if uncertain and complete <= 32 and count * complete <= _SHUFFLE_LIMIT:
            for epoch in range(begin, end):
                remaining.update(interval(epoch, 0, plan.batches))
        elif complete:
            approximate.update(uncertain)
            remaining.update({k: n * complete for k, n in per_epoch.items()})
        if last:
            tail = interval(end, 0, last)
            partial_total = sum(tail.values())
            remaining.update(tail)
    for key, source in sources.items():
        source.update(per_epoch=round(per_epoch[key], 2), uncertain=key in uncertain,
                      remaining=round(remaining[key], 2), estimated=key in approximate)

    return {**asdict(plan), "exposure": end * plan.examples + round(partial_total),
            "remaining_exposure": round(sum(remaining.values())), "exposure_estimated": not exact_total,
            "by_source": list(sources.values()),
            "by_resolution": [dict(width=w, height=h, **row) for (w, h), row in sorted(resolutions.items())]}


def _arranged_detail(args, samples, plan, start, check):
    from .window_plan import local_plans

    sources, sizes = [], {}
    full = remaining = 0
    estimated = False
    for stage, local, rows, section in local_plans(args, samples, plan):
        skip = min(section.total_steps, max(0, start - stage["start"] + 1))
        detail = batch_detail(local, rows, section, skip, check)
        full += detail["exposure"]
        remaining += detail["remaining_exposure"]
        estimated |= detail["exposure_estimated"]
        for source in detail["by_source"]:
            sources.append({**source, "index": len(sources) + 1,
                            "stage_start": stage["start"], "stage_end": stage["end"]})
        for row in detail["by_resolution"]:
            key = row["width"], row["height"]
            sizes.setdefault(key, Counter()).update({k: v for k, v in row.items() if k not in ("width", "height")})
    return {**asdict(plan), "exposure": full, "remaining_exposure": remaining,
            "exposure_estimated": estimated, "by_source": sources,
            "by_resolution": [dict(width=w, height=h, **row) for (w, h), row in sorted(sizes.items())]}
