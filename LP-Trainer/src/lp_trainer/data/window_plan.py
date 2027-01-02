"""Resolve step or epoch boundaries without restarting a training run."""
from collections import Counter
from dataclasses import asdict, dataclass, fields

from ..files import UserError
from ..plan import TrainingPlan, check_schedule, single_plan
from .arrangement import groups


@dataclass(frozen=True)
class ArrangedPlan(TrainingPlan):
    data_stages: list[dict]
    stages: list[dict] | None = None


def _model_schedule(args, windows):
    """A model phase can span several datasets with different epoch lengths."""
    from ..phases import timeline

    if args["stages"][0].get("max_epochs"):
        converted = []
        epoch = previous = 0
        for stage in args["stages"]:
            epoch += stage["max_epochs"]
            window = next(w for w in windows if epoch <= w["epoch_offset"] + w["total_epochs"])
            step = window["start"] - 1 + (epoch - window["epoch_offset"]) * window["steps_per_epoch"]
            row = dict(stage, max_steps=step - previous)
            del row["max_epochs"]
            converted.append(row)
            previous = step
        args = {**args, "stages": converted}
    # timeline adds any requested extra steps to the last model phase once.
    return timeline(args, windows[0]["steps_per_epoch"])


def arrange(args, samples):
    # A local plan only determines batch boundaries. Optimizer and LR settings
    # are applied to the whole run (or independent model stages) exactly once.
    local = {**args, "schedule": "constant", "warmup_steps": 0, "warmup_ratio": 0.,
             "hold_steps": 0, "stages": [], "max_epochs": 0, "extra_steps": 0}
    windows = []
    previous = epochs = 0
    by_epoch = bool(samples[0].get("data_by_epoch"))
    counts = Counter()
    for end, rows in groups(samples):
        length = end - (epochs if by_epoch else previous) if type(end) is int else 0
        if length <= 0 or bool(rows[0].get("data_by_epoch")) != by_epoch:
            raise UserError("data.stages 样本顺序与阶段范围不一致")
        extra = args.get("extra_steps", 0) if end == samples[-1]["data_end"] else 0
        unit = "max_epochs" if by_epoch else "max_steps"
        try:
            plan = single_plan({**local, unit: length, "extra_steps": extra}, rows)
        except UserError as exc:
            raise UserError(f"data.stages 第 {len(windows) + 1} 段 {exc}") from exc
        target = previous + plan.total_steps
        counts.update({item["size"]: item["batches"] for item in plan.batch_counts})
        windows.append(dict(start=previous + 1, end=target, data_end=end, epoch_offset=epochs, **asdict(plan)))
        epochs += plan.total_epochs
        previous = target
    if previous > 100_000_000:
        raise UserError("总更新次数超过 1 亿，请调整数据集排布")
    stages = None
    if args.get("stages"):
        stages = _model_schedule(args, windows)
        if stages[-1]["end"] != previous:
            raise UserError("training.stages 总步数需与数据集排布一致")
        warmup = sum(row["warmup_steps"] for row in stages)
    else:
        warmup = check_schedule(args, previous)
    return ArrangedPlan(
        examples=sum(r["examples"] for r in windows), batches=sum(r["batches"] for r in windows),
        steps_per_epoch=windows[0]["steps_per_epoch"], total_steps=previous, total_epochs=epochs,
        dropped=sum(r["dropped"] for r in windows), batch_min=min(counts), batch_max=max(counts),
        batch_counts=[dict(size=n, batches=v) for n, v in sorted(counts.items())],
        peak_tokens=max(row["peak_tokens"] for row in windows),
        validation_files=len({s["image_hash"] for s in samples if s.get("validation")}),
        warmup_steps=warmup, data_stages=windows, stages=stages,
    )


def local_plans(args, samples, plan):
    """Use the same shuffle seed as the trainer for exact exposure reports."""
    for window, (_, rows) in zip(plan.data_stages, groups(samples), strict=True):
        local = TrainingPlan(**{f.name: window[f.name] for f in fields(TrainingPlan)})
        yield window, {**args, "seed": args["seed"] + window["epoch_offset"]}, rows, local
