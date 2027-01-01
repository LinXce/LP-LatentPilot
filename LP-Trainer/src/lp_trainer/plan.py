"""Shared step counts, bucketing, learning rates and preview scheduling."""

import math
import random
from array import array
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from .files import UserError


@dataclass(frozen=True)
class TrainingPlan:
    examples: int
    batches: int
    steps_per_epoch: int
    total_steps: int
    total_epochs: int


def training_plan(args, samples):
    counts = Counter()
    for item in samples:
        counts[tuple(item["bucket"])] += item["repeats"]
    batches = sum(math.ceil(n / args["batch_size"]) for n in counts.values())
    per_epoch = math.ceil(batches / args["gradient_accumulation_steps"])
    if not per_epoch:
        raise UserError("没有可用训练样本")
    target = per_epoch * args["max_epochs"] if args["max_epochs"] else args["max_steps"]
    if args["warmup_steps"] > target:
        raise UserError(f"预热步数不能超过总更新次数 {target}")
    if target > 100000000:
        raise UserError("总更新次数超过 1 亿，请调整轮次或重复数")
    return TrainingPlan(sum(counts.values()), batches, per_epoch, target, math.ceil(target / per_epoch))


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


def epoch_batches(samples, batch_size, seed, epoch):
    """Preserve the original shuffle calls and the exact order of short tails."""
    rng = random.Random(seed + epoch)
    groups = defaultdict(lambda: array("I"))
    for i, sample in enumerate(samples):
        groups[tuple(sample["bucket"])].extend(array("I", [i]) * sample["repeats"])
    indices = array("I")
    if batch_size == 1:
        for group in groups.values():
            indices.extend(group)
        rng.shuffle(indices)
        return EpochBatches(indices)
    offsets = array("Q", [0])
    for group in groups.values():
        rng.shuffle(group)
        offsets.extend(len(indices) + i for i in range(batch_size, len(group), batch_size))
        indices.extend(group)
        offsets.append(len(indices))
    order = array("I" if len(offsets) <= 2**32 else "Q", range(len(offsets) - 1))
    rng.shuffle(order)
    return EpochBatches(indices, offsets, order)


def cursor(step, count, accumulation):
    groups = math.ceil(count / accumulation)
    return step // groups, (step % groups) * accumulation


def learning_rate(args, step, target):
    """The next update is one-based. Resume recomputes the schedule from its cursor."""
    base, warmup = args["learning_rate"], args["warmup_steps"]
    if step <= warmup:
        return base * step / warmup
    if args["schedule"] == "constant":
        return base
    # Start at the peak. For very short runs do not turn the only update into zero.
    fraction = (step - max(1, warmup)) / max(1, target - max(1, warmup))
    factor = 1 - fraction
    if args["schedule"] == "cosine":
        factor = 0.5 * (1 + math.cos(math.pi * fraction))
    floor = args["min_lr_ratio"]
    return base * (floor + (1 - floor) * factor)


def preview_due(cfg, step, epoch, boundary, target):
    if not cfg["prompts"]:
        return False
    return bool((cfg["at_end"] and step == target)
                or (cfg["every_steps"] and step % cfg["every_steps"] == 0)
                or (boundary and cfg["every_epochs"] and epoch % cfg["every_epochs"] == 0))
