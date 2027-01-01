"""Training calendar shared by the forecast, preflight and the run inspector."""

import math

from lp_trainer.plan import exports_ema, learning_rate, preview_due, scheduled_previews, warmup_updates


def ticks(start, end, steps, period):
    """Count the union of both period schedules in (start, end]."""
    def count(every):
        return end // every - start // every if every > 0 and start < end else 0

    return count(steps) + count(period) - (count(math.lcm(steps, period)) if steps and period else 0)


def events(cfg, plan, start):
    last = plan["total_steps"]
    per = plan["steps_per_epoch"]
    args = cfg["training"]
    sample = cfg["sample"]

    def lane(steps, epochs, *, initial=False, final=True, copies=1):
        count = ticks(start, last - 1, steps, epochs * per) + int(initial) + int(final)
        return dict(steps=steps, epochs=epochs, initial=initial, final=final, count=count, copies=copies)

    steps, epochs = args.get("save_every", 10), args.get("save_every_epochs", 0)
    ss, se = args.get("checkpoint_every", -1), args.get("checkpoint_every_epochs", -1)
    # A terminal save overrides cadence, even when terminal checkpoints are disabled.
    rows = {
        "weights": lane(steps, epochs, copies=2 if exports_ema(cfg) else 1),
        "states": lane(steps if ss < 0 else ss, epochs if se < 0 else se,
                       final=args.get("checkpoint_at_end", True)),
    }
    if scheduled_previews(sample):
        rows["images"] = lane(sample["every_steps"], sample["every_epochs"], initial=sample["at_start"],
                              final=preview_due(sample, last, last // per, last % per == 0, last),
                              copies=len(sample["prompts"]))
    if plan.get("validation_files"):
        rows["validation"] = lane(cfg["data"]["validation_every"], 0)
    return rows


def timeline(cfg, plan, start):
    """Sample the actual one-based scheduler with bounded work, even for 100M steps."""
    end, per = plan["total_steps"], plan["steps_per_epoch"]
    if not (0 <= start < end and per > 0) or plan.get("pending"):
        return None
    args = cfg["training"]
    stages = plan.get("stages")
    windows = stages or [dict(start=1, end=end, warmup_steps=warmup_updates(args, end),
                              schedule=args["schedule"])]
    marks = {start + 1 + (end - start - 1) * i // 96 for i in range(97)}
    sections = []
    for w in windows:
        first, last = w["start"], w["end"]
        if last <= start:
            continue
        warm = first + w["warmup_steps"] - 1
        peak = max(first, warm + args.get("hold_steps", 0))
        marks.update((first, last, warm, peak))
        cycles = args.get("lr_cycles", 2)
        if w["schedule"] == "cosine_restarts" and 1 < cycles <= 32:
            for i in range(1, cycles):
                boundary = peak + ((last - peak) * i + cycles - 1) // cycles
                marks.update((boundary - 1, boundary))
        sections.append(dict(start=first, end=last, warm=warm, schedule=w["schedule"]))
    rates = [(step, learning_rate(args, step, end, stages=stages)) for step in sorted(marks)
             if start < step <= end]
    return dict(start=start, end=end, per=per, rates=rates, sections=sections,
                minutes=args.get("checkpoint_minutes", 0), lanes=events(cfg, plan, start))
