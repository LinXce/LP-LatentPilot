"""Opt-in control of optional activation retention between complete optimizer updates."""

from typing import NamedTuple

from .memory import device_budget

_MIB = 2**20
_INTERVAL = 8
_STABLE = 3
_NAMES = ("关闭", "缩减", "初始")


class Reading(NamedTuple):
    free: int
    reserved: int

    def pressured(self, budget):
        return self.free < 384 * _MIB or (budget > 0 and self.reserved > budget + 64 * _MIB)


class Retention:
    """A model supplies only controls which can be changed after backward."""

    def __init__(self, ceiling, *, reduced_bytes=None):
        self.ceiling = int(ceiling)
        self.reduced = None if reduced_bytes is None else min(self.ceiling, max(0, int(reduced_bytes)))
        self.controls = []

    def increment(self, current, target):
        """Budget the next allocation only when the model knows both footprints."""
        if self.reduced is None:
            return self.ceiling
        sizes = (0, self.reduced, self.ceiling)
        return sizes[target] - sizes[current]

    def track(self, target, field, minimum, reduced):
        initial = getattr(target, field)
        if initial != minimum:
            self.controls.append((target, field, (minimum, reduced, initial)))

    def levels(self):
        if not self.controls or not self.ceiling:
            return ()
        states = list(zip(*(v for _, _, v in self.controls), strict=True))
        return (0, 1, 2) if states[1] not in (states[0], states[2]) else (0, 2)

    def apply(self, level):
        for target, field, values in self.controls:
            setattr(target, field, values[level])


class AdaptiveCache:
    def __init__(self, retention, budget, trial=None, *, residency=None, samples=None):
        self.retention = retention
        self.levels = retention.levels() or (0,)
        self.index = len(self.levels) - 1
        self.budget = budget
        self.stable = self.reductions = self.restores = 0
        self.next_check = 1
        self.largest_batch = 0
        self.trial = trial
        self.remaining = 0
        self.residency = residency
        self.samples = samples
        self.largest_area = 0

    def upcoming(self, updated, group):
        if not self.samples:
            return
        area = max(len(indices) * self.samples[indices[0]]["bucket"][0] * self.samples[indices[0]]["bucket"][1]
                   for indices in group)
        if area > self.largest_area:
            self.largest_area = area
            self.next_check = min(self.next_check, updated)

    def observe(self, updated, group, elapsed=0., remaining=0):
        # A one-image tail can precede the first full microbatch. Do not wait
        # eight more updates to notice the higher peak in that case.
        size = max(map(len, group))
        if size > self.largest_batch:
            self.largest_batch = size
            self.next_check = min(self.next_check, updated)
        self.remaining = remaining
        if self.trial and not self.trial.finished:
            self.trial.record(group, elapsed)

    def decide(self, reading):
        """Reduce immediately under pressure. Restore only after sustained headroom."""
        free, reserved = reading
        previous = self.index
        if reading.pressured(self.budget):
            if self.trial and not self.trial.finished:
                self.trial.cancel()
            self.stable = 0
            self.index = 0 if free < 128 * _MIB else max(0, self.index - 1)
        elif self.index < len(self.levels) - 1:
            if self.trial and self.index == 1 and self.trial.prefer_reduced:
                return None
            need = self.retention.increment(self.levels[self.index], self.levels[self.index + 1])
            room = free >= need + 1024 * _MIB and (not self.budget or self.budget - reserved > need + 256 * _MIB)
            self.stable = self.stable + 1 if room else 0
            if self.stable >= _STABLE and not (self.trial and self.trial.active):
                self.index += 1
                self.stable = 0
        elif (self.trial and self.trial.ready(self.remaining) and free >= 1024 * _MIB
              and (not self.budget or self.budget - reserved > 256 * _MIB)):
            self.trial.start()
            self.index -= 1
            self.stable = 0
        if self.index == previous:
            return None
        if self.index < previous:
            self.reductions += 1
        else:
            self.restores += 1
        return self.levels[self.index]

    def poll(self, run, device, updated, step):
        if updated < self.next_check:
            return
        self.next_check = updated + _INTERVAL
        import torch

        reading = Reading(torch.cuda.mem_get_info(device)[0], torch.cuda.memory_reserved(device))
        if (self.largest_batch > 1 or self.residency) and reading.free < 1024 * _MIB:
            # Under a GiB, a new wide shape can consume the remaining space
            # before another eight updates. Recheck at the next boundary.
            self.next_check = updated + 1
        previous = self.levels[self.index]
        if self.residency and not previous and (self.residency.count or reading.pressured(self.budget)):
            change = self.residency.adjust(reading, self.budget, device)
            if change:
                index, size, released = change
                if released:
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                    self.next_check = updated + 1
                action = "转入内存" if released else "恢复显存驻留"
                run.emit("residency", step=step, block=index, host=bool(released), size_bytes=size,
                         message=f"第 {index} 块冻结投影{action}，{size / _MIB:.1f} MiB")
            # Restore original placement before expanding optional activations.
            if self.residency.count or change:
                return
        if self.trial and self.trial.active and not reading.pressured(self.budget):
            result = self.trial.compare()
            if result is not None:
                if result:
                    message = f"同类批次实测，初始 {result[0]:.3f} 张/秒，缩减 {result[1]:.3f} 张/秒"
                    message += "，优先缩减档" if self.trial.prefer_reduced else "，显存允许时恢复初始档"
                else:
                    message = "可对比批次不足，显存允许时恢复初始档"
                run.emit("activation_policy", step=step, message=message)
        level = self.decide(reading)
        if level is None:
            return
        self.retention.apply(level)
        if level < previous:
            # Release only inactive allocator blocks, once per downward change.
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        reason = "比较吞吐量" if self.trial and self.trial.active else "显存调节"
        run.emit("activation_policy", step=step, level=level, free_bytes=reading.free,
                 change_bytes=self.retention.increment(min(level, previous), max(level, previous)),
                 reserved_bytes=reading.reserved,
                 message=f"动态激活缓存切换到「{_NAMES[level]}」，{reason}，调整前设备可用 {reading.free / 2**30:.2f} GiB")

    def stats(self):
        stats = {"activation_reductions": self.reductions, "activation_restores": self.restores,
                 "activation_final_level": self.levels[self.index]}
        if self.residency:
            stats.update(residency_moves=self.residency.moves, residency_peak_host_blocks=self.residency.peak)
        return stats


def controller(run, session, device):
    runtime = run.cfg["runtime"]
    if not runtime.get("adaptive_cache"):
        return None
    factory = getattr(session, "activation_controls", None)
    enabled = (device.type == "cuda" and not runtime.get("low_vram")
               and not runtime.get("activation_offload") and runtime.get("activation_cache_mib", -1) != 0
               and run.cfg["training"]["gradient_checkpointing"] and runtime["compute_mode"] != "deterministic")
    retention = factory() if enabled and factory else None
    from .residency import create

    residency = create(runtime, session) if enabled else None
    if not (retention and retention.levels() or residency):
        run.emit("activation_policy", message="当前计算配置没有可动态调整的额外激活缓存或冻结投影")
        return None
    retention = retention or Retention(0)
    scope = "动态激活缓存和冻结投影调度" if residency else "动态激活缓存"
    run.emit("activation_policy", ceiling_bytes=retention.ceiling,
             message=f"{scope}已开启，通常每 {_INTERVAL} 步检查显存余量，微批或分辨率增大时提前检查")
    trial = None
    if (retention.reduced is not None and retention.levels() == (0, 1, 2)
            and run.resources.get("microbatch_items", 1) > 1):
        from .cache_speed import CacheTrial

        trial = CacheTrial(run.inputs["samples"])
    return AdaptiveCache(retention, device_budget(runtime), trial, residency=residency,
                         samples=getattr(run, "inputs", {}).get("samples"))
