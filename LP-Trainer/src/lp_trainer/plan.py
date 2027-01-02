"""Shared step counts, bucketing, learning rates and preview scheduling."""

import math
import random
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from operator import itemgetter

from .files import UserError


@dataclass(frozen=True)
class TrainingPlan:
    examples: int
    batches: int
    steps_per_epoch: int
    total_steps: int
    total_epochs: int
    dropped: int
    batch_min: int
    batch_max: int
    batch_counts: list[dict]
    peak_tokens: int
    validation_files: int
    warmup_steps: int


def uses_tokens(args):
    return bool(args.get("max_batch_tokens") or args.get("token_bucketing") or args.get("dynamic_batch_size"))


@dataclass
class Bucket:
    size: int
    indices: array | None
    count: int = 0
    longest: int = 0
    dropped: int = 0
    resolution: tuple[int, int] | None = None
    sources: Counter | None = None

    @property
    def kept(self):
        return self.count - self.dropped


def buckets(args, samples, *, expand=False, track=False, data_end=None):
    """Identical partitions for preflight, memory estimates, shuffle and restore.

    A sample's capacity is computed before shuffling. Equal capacities remain
    safe after padding to the longest text and arbitrary within-bucket shuffles.
    """
    limit = args.get("max_batch_tokens", 0)
    dynamic = args.get("dynamic_batch_size")
    measured = uses_tokens(args)
    if dynamic and not limit:
        raise UserError("training.dynamic_batch_size 需要设置正数 training.max_batch_tokens")
    groups = {}
    indexed = enumerate(samples)
    if data_end is not None:
        # The manifest is ordered by increasing end step. Preserve absolute
        # indices without scanning other stages or copying their crop metadata.
        key = itemgetter("data_end")
        start = bisect_left(samples, data_end, key=key)
        stop = bisect_right(samples, data_end, lo=start, key=key)
        indexed = ((i, samples[i]) for i in range(start, stop))
    for i, sample in indexed:
        size, tokens, band = args["batch_size"], 0, 0
        if measured:
            text, image = sample.get("budget_text"), sample.get("image_tokens")
            if type(text) is not int or type(image) is not int or min(text,image) < 1:
                raise UserError("计算 Token 批次需使用本地分词器，请进行完整训练预检")
            tokens = image + text
            if limit and tokens > limit:
                raise UserError(f"第 {i+1} 个样本单张需要 {tokens} 个 Token，"
                                f"超过 training.max_batch_tokens={limit}。可调大预算或降低分辨率")
            if dynamic:
                size = min(size, limit // tokens)
            if args.get("token_bucketing"):
                band = (text - 1) // 64
        if sample.get("validation"):
            continue
        key = (*sample["bucket"], band, size, sample.get("data_end"))
        group = groups.get(key)
        if group is None:
            group = groups[key] = Bucket(size, array("I") if expand else None)
            if track:
                group.resolution = tuple(sample["bucket"])
                group.sources = Counter()
        # A text direction has no file count. One epoch draws one full
        # accumulation group of fresh noise, respecting the dynamic token limit.
        repeats = size * args.get("gradient_accumulation_steps", 1) if sample.get("text_slider") else sample["repeats"]
        if track:
            group.sources[sample["directory"]] += repeats
        group.count += repeats
        group.longest = max(group.longest, tokens)
        if expand:
            group.indices.extend(array("I", [i]) * repeats)
    for g in groups.values():
        if args.get("drop_last"):
            g.dropped = g.count % g.size
        required = min(g.size, g.kept) * g.longest
        if limit and required > limit:
            raise UserError(f"固定微批最多需要 {required} 个 Token，超过 training.max_batch_tokens={limit}。"
                            "请启用动态批次或减小 Batch Size")
    return groups.values()


def warmup_updates(args, target):
    """Count optimizer updates, including the completed prefix on resume."""
    ratio = args.get("warmup_ratio", 0.)
    return max(1, int(target * ratio)) if ratio else args["warmup_steps"]


def dual_boundary(target):
    """Nearest whole update at two thirds of this stage."""
    return (2 * target + 1) // 3


def check_schedule(args, target):
    warmup = warmup_updates(args, target)
    if warmup > target:
        raise UserError(f"预热步数不能超过总更新次数 {target}")
    hold = args.get("hold_steps", 0)
    if hold and warmup + hold >= target:
        raise UserError(f"training.hold_steps 与预热步数之和必须小于总更新次数 {target}")
    if args.get("schedule") == "dual_cosine":
        boundary = dual_boundary(target)
        if boundary <= max(1, warmup + hold) or target - boundary < 2:
            raise UserError("training.schedule 双段余弦需要至少 5 步，预热和保持必须在首段结束前完成")
        if args.get("min_lr_ratio", 0.) not in (0., .01):
            raise UserError("双段余弦末步固定为首峰的 1%，请重置 training.min_lr_ratio 或使用 0.01")
    if args.get("schedule") == "cosine_restarts":
        remaining = target - max(1, warmup + hold)
        if remaining < 2 * args.get("lr_cycles", 2):
            raise UserError(f"training.lr_cycles 每个周期至少需要两个衰减步，当前可用 {remaining} 步")
    return warmup


@dataclass(frozen=True)
class StagedPlan(TrainingPlan):
    stages: list[dict]


def training_plan(args, samples):
    if samples and "data_end" in samples[0]:
        from .data.window_plan import arrange

        return arrange(args, samples)
    return single_plan(args, samples)


def single_plan(args, samples):
    counts = Counter()
    peak = dropped = 0
    for group in buckets(args, samples):
        dropped += group.dropped
        full, tail = divmod(group.kept, group.size)
        if full:
            counts[group.size] += full
        if tail:
            counts[tail] += 1
        peak = max(peak, group.longest * min(group.size, group.kept))
    batches = sum(counts.values())
    per_epoch = math.ceil(batches / args["gradient_accumulation_steps"])
    if not per_epoch:
        if dropped:
            raise UserError("training.drop_last 丢弃了全部样本，请关闭丢尾或减小 Batch Size")
        raise UserError("没有可用训练样本")
    target = per_epoch * args["max_epochs"] if args["max_epochs"] else args["max_steps"]
    target += args.get("extra_steps", 0)
    stages = None
    if args.get("stages"):
        from .phases import timeline

        stages = timeline(args, per_epoch)
        target = stages[-1]["end"]
        warmup = sum(row["warmup_steps"] for row in stages)
    else:
        warmup = check_schedule(args, target)
    if target > 100000000:
        raise UserError("总更新次数超过 1 亿，请调整轮次或重复数")
    examples = sum(size*n for size,n in counts.items())
    values = (examples, batches, per_epoch, target, math.ceil(target / per_epoch),
              dropped, min(counts), max(counts),
              [dict(size=size, batches=n) for size,n in sorted(counts.items())], peak,
              len({s["image_hash"] for s in samples if s.get("validation")}), warmup)
    return StagedPlan(*values, stages) if stages else TrainingPlan(*values)


@dataclass(frozen=True)
class EpochBatches(Sequence):
    """Compact order. Construct Python microbatch lists only when a group is consumed."""

    samples: array
    offsets: array | None = None
    order: array | None = None

    def __len__(self):
        return len(self.samples) if self.order is None else len(self.order)

    def __getitem__(self, pos):
        if isinstance(pos, slice):
            return [self[i] for i in range(*pos.indices(len(self)))]
        if self.order is None:
            return [self.samples[pos]]
        batch = self.order[pos]
        return self.samples[self.offsets[batch]:self.offsets[batch + 1]].tolist()


def epoch_batches(samples, batch_size, seed, epoch, *, settings=None, data_end=None, limit=None):
    """Preserve the original shuffle calls and the exact order of short tails."""
    rng = random.Random(seed + epoch)
    groups = buckets(settings or {"batch_size": batch_size}, samples, expand=True, data_end=data_end)
    indices = array("I")
    if batch_size == 1:
        for group in groups:
            indices.extend(group.indices)
        rng.shuffle(indices)
        if limit is not None:
            del indices[limit:]
        return EpochBatches(indices)
    offsets = array("Q", [0])
    for group in groups:
        if not group.kept:
            continue
        rng.shuffle(group.indices)
        if group.dropped:
            del group.indices[group.kept:]
        offsets.extend(len(indices) + i for i in range(group.size, group.kept, group.size))
        indices.extend(group.indices)
        offsets.append(len(indices))
    order = array("I" if len(offsets) <= 2**32 else "Q", range(len(offsets) - 1))
    rng.shuffle(order)
    if limit is not None:
        del order[limit:]
    return EpochBatches(indices, offsets, order)


def exposure(args, samples, plan):
    """Exact exposure for a partial final epoch; avoid expanding fully completed epochs."""
    if getattr(plan, "data_stages", None):
        from .data.window_plan import local_plans

        return sum(exposure(local, rows, p) for _, local, rows, p in local_plans(args, samples, plan))
    full, remainder = divmod(plan.total_steps, plan.steps_per_epoch)
    result = full * plan.examples
    if not remainder:
        return result
    stop = remainder * args["gradient_accumulation_steps"]
    if plan.batch_min == plan.batch_max:
        return result + stop * plan.batch_min
    batches = epoch_batches(samples, args["batch_size"], args["seed"], full, settings=args)
    return result + sum(batches.offsets[b+1] - batches.offsets[b] for b in batches.order[:stop])


def data_window(windows, update):
    """The one-based update belongs to the window ending at or after it."""
    return next((row for row in windows if update <= row["end"]), windows[-1])


def update_epoch(plan, update):
    if windows := plan.get("data_stages"):
        row = data_window(windows, update)
        return row["epoch_offset"] + (update - row["start"]) // row["steps_per_epoch"] + 1
    return (update - 1) // plan["steps_per_epoch"] + 1


def cursor(step, count, accumulation, windows=None):
    """Position for the next update. At a switch, discard the old partial epoch."""
    base = 0
    if windows:
        row = data_window(windows, step + 1)
        base, count = row["epoch_offset"], row["batches"]
        step -= row["start"] - 1
    groups = math.ceil(count / accumulation)
    return base + step // groups, (step % groups) * accumulation


def exports_comfy(cfg):
    return bool(cfg.get("lora", {}).get("dora")) and cfg.get("output", {}).get("dora_format", "comfy") == "comfy"


def exports_ema(cfg):
    """Older configs always exported both variants when averaging was active."""
    return bool(cfg["training"].get("ema_window")) and cfg["output"].get("export_ema", True)


def save_due(args, step, epoch, boundary, target):
    """Return (adapter weights, resumable state). A legacy schedule pairs both."""
    if step == target:
        return True, args.get("checkpoint_at_end", True)

    def due(steps, epochs):
        return (steps > 0 and step % steps == 0) or (boundary and epochs > 0 and epoch % epochs == 0)

    steps, epochs = args.get("save_every", 10), args.get("save_every_epochs", 0)
    state_steps = args.get("checkpoint_every", -1)
    state_epochs = args.get("checkpoint_every_epochs", -1)
    return due(steps, epochs), due(steps if state_steps < 0 else state_steps,
                                  epochs if state_epochs < 0 else state_epochs)


def learning_rate(args, step, target, *, stages=None):
    """The next update is one-based. Resume recomputes the schedule from its cursor."""
    if stages:
        from .phases import settings, window

        stage = window(stages, step)
        # An extension after a completed run must validate the saved rate
        # against the previous end of the last stage, not the extended target.
        args = settings(args, args["stages"][stage["index"] - 1])
        step = step - stage["start"] + 1
        target = min(target, stage["end"]) - stage["start"] + 1
    base, warmup = args["learning_rate"], warmup_updates(args, target)
    if step <= warmup:
        start = args.get("warmup_start_ratio", 0.)
        if not start:
            return base * step / warmup
        return base * (start + (1 - start) * step / warmup)
    peak = max(1, warmup + args.get("hold_steps", 0))
    curve = args["schedule"]
    if curve == "constant" or step <= peak:
        return base
    if curve == "dual_cosine":
        split = dual_boundary(target)
        if step <= split:
            lo, hi, fraction = .08, 1., (step - peak) / max(1, split - peak)
        else:
            lo, hi, fraction = .01, .45, (step - split - 1) / max(1, target - split - 1)
        return base * (lo + .5 * (hi - lo) * (1 + math.cos(math.pi * fraction)))
    fraction = (step - peak) / max(1, target - peak)
    factor = 1 - fraction
    if curve == "cosine_restarts":
        # Compute cycle boundaries with integer steps. Resume never accumulates drift.
        phase = ((step - peak) * args.get("lr_cycles", 2)) % (target - peak)
        fraction = 1. if step == target else phase / (target - peak)
    if curve in ("cosine", "cosine_restarts"):
        factor = 0.5 * (1 + math.cos(math.pi * fraction))
    elif curve == "polynomial":
        factor = factor ** args.get("lr_power", 1.)
    floor = args["min_lr_ratio"]
    return base * (floor + (1 - floor) * factor)


def scheduled_previews(sample):
    """Scheduled training previews only. Older configs used the prompt list as the switch."""
    return sample.get("enabled", True) and bool(sample.get("prompts"))


def preview_due(cfg, step, epoch, boundary, target):
    if not scheduled_previews(cfg):
        return False
    return bool((cfg["at_end"] and step == target)
                or (cfg["every_steps"] and step % cfg["every_steps"] == 0)
                or (boundary and cfg["every_epochs"] and epoch % cfg["every_epochs"] == 0))
