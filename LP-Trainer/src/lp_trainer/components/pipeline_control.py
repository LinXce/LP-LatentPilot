"""Bounded CUDA lookahead / residency comparisons on normal training updates."""

import math
from statistics import median
from typing import NamedTuple

from .cache_speed import paired_speed, timed_batch
from .scheduling import MIB

_MEASURE = 6
_WARM = 2
# A one-off promotion (and possible rollback) has a cost. Don't trade cache
# for transfers that are already hidden on the current machine.
_MIN_WAIT = .03
_MIN_GAIN = 1.03


class Candidate(NamedTuple):
    slots: int
    resident: int
    reduce: bool


def candidates(spec, block_bytes, reading, budget, saving, wait_ratio, copy_ratio):
    """Return only affordable options. Include allocator rounding for every copy."""
    count = spec["pipeline_blocks"]
    minimum = max(2, spec["pipeline_floor"])
    if wait_ratio < _MIN_WAIT or count <= 2 or not block_bytes:
        return []
    slot = (block_bytes + 2 * MIB - 1) // (2 * MIB) * (2 * MIB)
    room = min(reading.free - 1024 * MIB, spec["pipeline_slack_bytes"] - 256 * MIB)
    if budget:
        room = min(room, budget - reading.reserved - 256 * MIB)
    options = []
    if room >= slot:
        options.append(Candidate(3, 0, False))
    # If the bus is saturated, looking another layer ahead cannot make the
    # link faster. Prefer eliminating transfers of the last, twice-used blocks.
    for released in (0, saving):
        if released and wait_ratio < .08:
            continue
        available = min(room + released, reading.free - 768 * MIB)
        if budget:
            available = min(available, budget - reading.reserved - 128 * MIB)
        blocks = min(count - minimum, available // slot)
        if blocks < 2 or (released and blocks <= max(0, room // slot)):
            continue
        item = Candidate(2, blocks, bool(released))
        if item not in options:
            options.append(item)
    if copy_ratio >= .8:
        options.sort(key=lambda item: -item.resident)
    return options


class PipelineTrial:
    """One optional adjustment at an update boundary. Never repeat samples."""

    def __init__(self, window, samples, schedule, *, history=None, allocator_limit=0):
        self.window = window
        self.samples = samples
        self.spec = schedule
        self.history = history
        self.allocator_limit = allocator_limit
        self.baseline = []
        self.candidate = []
        self.skip = _WARM
        self.finished = False
        self.changed = None
        self.attempts = 0
        self.metrics = {}

    def observe(self, group, seconds):
        if self.finished:
            return False
        if not 0 < seconds < math.inf:
            self.attempts = 3
            return True
        if self.skip:
            self.skip -= 1
            return False
        phase = self.candidate if self.changed else self.baseline
        if len(phase) < _MEASURE:
            phase.append(timed_batch(self.samples, group, seconds))
        return len(phase) == _MEASURE

    def stats(self):
        return dict(self.metrics, pipeline_slots=len(self.window.slots),
                    pipeline_streamed_blocks=self.window.streamed,
                    pipeline_retained_blocks=len(self.window.resident))

    def _finish(self, run, step, message):
        self.finished = True
        run.emit("activation_policy", step=step, message=message, **self.stats())

    def _reset(self):
        if self.changed:
            if not self.window.resize(2, 0):
                return False
            self.changed = None
        return True

    def pressure(self, run, step):
        """Drop speculative copies before asking the activation controller for memory."""
        self.finished = True
        if not self.changed or not self._reset():
            return False
        self.metrics.update(pipeline_kept=0, pipeline_pressure_release=1)
        self._finish(run, step, "显存余量不足，已释放额外驻留权重和预取缓冲")
        return True

    def _compare(self, run, step):
        result = paired_speed(self.baseline, self.candidate, 3)
        keep = False
        if result:
            pairs, before, after = result
            keep = after >= _MIN_GAIN * before
            self.metrics.update(pipeline_pairs=pairs, pipeline_initial_images_per_sec=before,
                                pipeline_candidate_images_per_sec=after)
        choice = self.changed
        if not keep and not self._reset():
            return
        self.metrics["pipeline_kept"] = int(keep)
        if result and self.history:
            self.history.save(choice, keep)
        if keep:
            message = "权重调度对比完成，吞吐提高至少 3%，保留试用方案"
        elif result:
            message = "权重调度增益不足 3%，恢复原方案"
        else:
            message = "权重调度可比批次不足，恢复原方案"
        self._finish(run, step, message)

    def poll(self, run, step, remaining, reading, budget, saving):
        if self.finished:
            return
        if self.changed:
            if len(self.candidate) >= _MEASURE or self.attempts >= 3:
                self._compare(run, step)
            return
        if self.attempts >= 3:
            self.finished = True
            return
        if len(self.baseline) < _MEASURE:
            return
        profile = self.window.profile.summary(wait=False)
        if not profile:
            self.attempts += 1
            return
        micro_ms = 1000 * median(sec / len(layout) for layout, _, sec in self.baseline)
        wait, copy = profile["wait_ms"], profile["copy_ms"]
        if not (0 < micro_ms < math.inf and 0 <= wait < math.inf and 0 < copy < math.inf):
            self.finished = True
            return
        self.metrics.update(pipeline_wait_ms=wait, pipeline_copy_ms=copy,
                            pipeline_wait_pct=round(100 * wait / micro_ms, 3))
        size = profile["profile_copies"] * self.window.block_bytes / profile["profile_batches"]
        self.metrics["pipeline_copy_gbps"] = round(size / (copy * 1e6), 2)
        if wait / micro_ms < _MIN_WAIT:
            self._finish(run, step, "等待权重时间低于微批用时的 3%，保持双缓冲预取")
            return
        if remaining < _MEASURE + 2:
            self._finish(run, step, "剩余更新不足以比较权重调度，保持原方案")
            return
        if self.allocator_limit:
            budget = min(self.allocator_limit, budget or self.allocator_limit)
        options = candidates(self.spec, self.window.block_bytes, reading, budget, saving,
                             wait / micro_ms, copy / micro_ms)
        if self.history and len(options) > 1 and self.history.prioritize(options):
            self.metrics["pipeline_history_hit"] = 1
        if not options:
            self._finish(run, step, "未找到符合显存预算和手动卸载下限的调整，保持原方案")
            return
        choice = options[0]
        if not self.window.resize(choice.slots, choice.resident):
            self._finish(run, step, "无法分配额外权重缓冲，保持原方案")
            return
        self.changed = choice
        self.skip = 1
        self.metrics.update(pipeline_trial_slots=choice.slots, pipeline_trial_retained=choice.resident,
                            pipeline_trial_reduced=int(choice.reduce))
        run.emit("activation_policy", step=step, **self.stats(),
                 message=f"正在比较权重调度，预取 {choice.slots} 槽，额外驻留 {choice.resident} 块")


def create(run, device, window, schedule):
    import torch

    if torch.version.hip or device.type != "cuda":
        return None
    from ..kernels.hardware import indexed_device
    from ..kernels.profile import TransferProfile
    from .pipeline_history import history_for

    device = indexed_device(device)
    window.profile = window.profile or TransferProfile()
    limit = 0
    if fraction := getattr(torch.cuda, "get_per_process_memory_fraction", None):
        try:
            if 0 < (cap := fraction(device)) < 1:
                limit = int(torch.cuda.get_device_properties(device).total_memory * cap)
        except (RuntimeError, NotImplementedError):
            pass  # Pluggable allocators may not expose a fraction.
    return PipelineTrial(window, run.inputs["samples"], schedule,
                         history=history_for(run, device), allocator_limit=limit)
