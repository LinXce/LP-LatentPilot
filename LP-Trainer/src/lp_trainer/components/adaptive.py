"""Opt-in control of optional activation retention between complete optimizer updates."""

from .cache_speed import DEFAULT_POLICY, POLICIES, CacheTrial
from .memory import device_budget
from .memory_pressure import BatchDemand, Reading
from .scheduling import PRESSURE_BYTES, checkpoint_mode, checkpoint_stats, dynamic_offload

_MIB = 2**20
_INTERVAL = 8
_STABLE = 3
_RETRY_WINDOW = 4 * _INTERVAL
_MAX_RETRY = 8 * _RETRY_WINDOW
_NAMES = ("关闭", "缩减", "初始")


class _RestoreGuard:
    """Back off only the tier that exhausted memory soon after a promotion."""

    def __init__(self):
        self.restored_at = None
        self.delay = self.retry_at = 0

    def rejected(self, updated):
        if self.restored_at is not None and 0 < updated - self.restored_at <= _RETRY_WINDOW:
            self.delay = min(_MAX_RETRY, max(_RETRY_WINDOW, self.delay * 2))
            self.retry_at = updated + self.delay
        else:
            self.delay = self.retry_at = 0
        self.restored_at = None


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
        if initial != minimum or reduced != minimum:
            self.controls.append((target, field, (minimum, reduced, initial)))

    def track_attention(self, model, *, full_blocks):
        """Halve a standalone SDPA cache. Gate replay and eager blocks own their own tiers."""
        partial = getattr(model, "retained_attention_blocks", 0)
        split = model.retain_attention and full_blocks > 1
        self.track(model, "retain_attention", False, model.retain_attention and not split)
        if split:
            # In the full tier the boolean covers all blocks. Only the middle
            # tier needs a nonzero prefix, even when both edge tiers store zero.
            partial = full_blocks
            attention_bytes = self.ceiling if self.reduced is None else self.reduced
            self.reduced = attention_bytes * (partial // 2) // partial
        if partial:
            self.track(model, "retained_attention_blocks", 0, partial // 2)

    def levels(self):
        if not self.controls or not self.ceiling:
            return ()
        states = list(zip(*(v for _, _, v in self.controls), strict=True))
        return (0, 1, 2) if states[1] not in (states[0], states[2]) else (0, 2)

    def apply(self, level):
        for target, field, values in self.controls:
            setattr(target, field, values[level])


class AdaptiveCache:
    def __init__(self, retention, budget, trial=None, *, residency=None, samples=None,
                 resources=None, stride=1, model=None, pipeline=None):
        self.retention = retention
        self.levels = retention.levels() or (0,)
        self.index = len(self.levels) - 1
        self.guards = [_RestoreGuard() for _ in self.levels]
        self.budget = budget
        self.stable = self.reductions = self.restores = 0
        self.next_check = 1
        self.largest_batch = 0
        self.trial = trial
        self.pipeline = pipeline
        self.remaining = 0
        self.residency = residency
        self.model = model
        self.depth = len((resources or {}).get("layer_bytes", ()))
        self.demand = BatchDemand(samples, resources or {}, stride) if samples else None
        self.checks = self.pressures = self.anticipated = 0
        self.minimum = None
        self.warning = False

    def upcoming(self, updated, group):
        if self.demand and self.demand.upcoming(group):
            self.next_check = min(self.next_check, updated)

    def observe(self, updated, group, elapsed=0., remaining=0):
        # A one-image tail can precede the first full microbatch. Do not wait
        # eight more updates to notice the higher peak in that case.
        size = max(map(len, group))
        if size > self.largest_batch:
            self.largest_batch = size
            self.next_check = min(self.next_check, updated)
        self.remaining = remaining
        if self.pipeline and self.pipeline.observe(group, elapsed):
            self.next_check = min(self.next_check, updated)
        if self.trial and not self.trial.finished:
            self.trial.record(group, elapsed)

    def decide(self, reading, reduced=None, *, updated=0):
        """Reduce immediately under pressure. Restore only after sustained headroom."""
        free, reserved = reading
        previous = self.index
        if reading.pressured(self.budget):
            if self.trial and not self.trial.finished:
                self.trial.cancel()
            self.stable = 0
            if reduced is not None and self.levels[self.index] == 2:
                self.index = 0 if reduced.pressured(self.budget) else self.index - 1
            else:
                self.index = 0 if free < 128 * _MIB else max(0, self.index - 1)
        elif self.index < len(self.levels) - 1:
            # Count completed updates, not polls. Forecast and emergency polls
            # can happen at every boundary. A cooldown never delays a reduction.
            if updated < self.guards[self.index + 1].retry_at:
                self.stable = 0
                return None
            if self.trial and self.index == 1 and self.trial.prefer_reduced:
                return None
            need = self.retention.increment(self.levels[self.index], self.levels[self.index + 1])
            room = free >= need + 1024 * _MIB and (not self.budget or self.budget - reserved > need + 256 * _MIB)
            self.stable = self.stable + 1 if room else 0
            if self.stable >= _STABLE and not (self.trial and self.trial.active):
                self.index += 1
                self.stable = 0
        elif (self.trial and self.trial.ready(self.remaining, _INTERVAL) and free >= 1024 * _MIB
              and (not self.budget or self.budget - reserved > 256 * _MIB)):
            self.trial.start()
            self.index -= 1
            self.stable = 0
        if self.index == previous:
            return None
        if self.index < previous:
            self.reductions += 1
            if reading.pressured(self.budget):
                self.guards[previous].rejected(updated)
        else:
            self.restores += 1
            self.guards[self.index].restored_at = updated
        return self.levels[self.index]

    def checkpoint_stats(self):
        return checkpoint_stats(self.model, self.depth)

    def _relocate(self, run, device, updated, step, reading, details):
        changes = self.residency.rebalance(reading, self.budget, device, forecast=details["trigger"] == "forecast")
        if not changes:
            return False
        import torch

        size = sum(change[1] for change in changes)
        index, _, released = changes[0]
        if released:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
            self.next_check = updated + 1
        action = "转入内存" if released else "恢复显存驻留"
        run.emit("residency", step=step, block=index, blocks=[change[0] for change in changes],
                 host=bool(released), size_bytes=size, **details, host_blocks=self.residency.count,
                 message=f"{len(changes)} 块冻结投影{action}，{size / _MIB:.1f} MiB")
        return True

    def _pipeline(self, run, device, updated, step, reading, pressure):
        """Only one experiment may own the activation level at a time."""
        pipeline = self.pipeline
        if pressure:
            if pipeline.pressure(run, step):
                import torch

                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            return False
        if pipeline.finished:
            return bool(pipeline.changed)
        before = pipeline.changed
        can_reduce = (self.levels == (0, 1, 2) and self.retention.reduced is not None
                      and not (pipeline.spec.get("checkpoint_eager") and pipeline.spec.get("policy") == "speed"))
        saving = self.retention.increment(1, 2) if can_reduce else 0
        pipeline.poll(run, step, self.remaining, reading, self.budget, saving)
        if before != pipeline.changed:
            # Promotion/rollback uses immutable weights, never optimizer state.
            if self.trial and not self.trial.finished:
                self.trial.cancel()
            self.stable = 0
            if pipeline.changed and pipeline.changed.reduce:
                self.index = 1
                self.reductions += 1
                self.retention.apply(1)
            elif before and before.reduce:
                # A competing process may have consumed memory during the
                # trial. Roll back transfers now, but never force a larger
                # activation level until it fits the new headroom.
                growth = max(0, saving - before.resident * pipeline.window.block_bytes)
                if (reading.free >= growth + PRESSURE_BYTES
                        and (not self.budget or reading.reserved + growth <= self.budget)):
                    self.index = 2
                    self.restores += 1
                    self.retention.apply(2)
                else:
                    run.emit("activation_policy", step=step, level=1,
                             message="额外驻留已释放，显存余量恢复后再增加激活缓存")
            self.next_check = updated + 1
            return True
        return bool(pipeline.changed)

    def poll(self, run, device, updated, step):
        if updated < self.next_check:
            return
        self.next_check = updated + _INTERVAL
        import torch

        current = Reading(torch.cuda.mem_get_info(device)[0], torch.cuda.memory_reserved(device))
        previous = self.levels[self.index]
        needed = self.demand.required(self.retention, previous) if self.demand else 0
        allocated = torch.cuda.memory_allocated(device) if needed else 0
        reading = current.project(allocated, needed) if needed else current
        pressure = reading.pressured(self.budget)
        forecast = pressure and not current.pressured(self.budget)
        self.checks += 1
        self.pressures += int(pressure)
        self.anticipated += int(forecast)
        self.minimum = current.free if self.minimum is None else min(self.minimum, current.free)
        if self.pipeline:
            held = self.pipeline.changed
            if self._pipeline(run, device, updated, step, reading, pressure):
                if reading.free < 1024 * _MIB:
                    self.next_check = updated + 1
                return
            if pressure and held and not self.pipeline.changed:
                # Re-read after releasing the copies. If still short, reduce
                # activations or relocate more weights before this very update.
                self.next_check = updated + 1
                current = Reading(torch.cuda.mem_get_info(device)[0], torch.cuda.memory_reserved(device))
                allocated = torch.cuda.memory_allocated(device) if needed else 0
                reading = current.project(allocated, needed) if needed else current
                pressure = reading.pressured(self.budget)
                forecast = pressure and not current.pressured(self.budget)
                if not pressure:
                    return
        if not pressure:
            self.warning = False
        if ((self.largest_batch > 1 or self.residency or self.demand)
                and (reading.free < 1024 * _MIB or pressure)):
            # Under a GiB, a new wide shape can consume the remaining space
            # before another eight updates. Recheck at the next boundary.
            self.next_check = updated + 1
        details = dict(free_bytes=current.free, reserved_bytes=current.reserved, budget_bytes=self.budget,
                       projected_growth_bytes=reading.reserved - current.reserved,
                       trigger="forecast" if forecast else "pressure" if pressure else "stable")
        if self.residency and not previous and (self.residency.count or pressure):
            change = self._relocate(run, device, updated, step, reading, details)
            # Restore original placement before expanding optional activations.
            if change or (self.residency.count and not pressure):
                return
        if self.trial and self.trial.active and not reading.pressured(self.budget):
            result = self.trial.compare()
            if result is not None:
                if result:
                    message = (f"{self.trial.policy.title} · 同类批次实测，初始 {result[0]:.3f} 张/秒，"
                               f"缩减 {result[1]:.3f} 张/秒（{result[1]/result[0]-1:+.2%}），"
                               f"保留门槛为初始吞吐的 {self.trial.policy.min_throughput:.0%}")
                    message += "，保持缩减档" if self.trial.prefer_reduced else "，显存允许时恢复初始档"
                else:
                    message = "可对比批次不足，显存允许时恢复初始档"
                run.emit("activation_policy", step=step, message=message, **self.trial.metrics)
        reduced = None
        if forecast and self.index == 2 and self.retention.reduced is not None:
            # A large upcoming bucket may fit with partial checkpoints even
            # when the full cache would exhaust the device. Check before use.
            reduced = current.project(allocated, self.demand.required(self.retention, 1))
        old_index = self.index
        level = self.decide(reading, reduced, updated=updated)
        if level is None:
            if pressure and not self.warning:
                self.warning = True
                run.emit("activation_policy", step=step, **details,
                         message="显存余量偏低，已无可安全缩减的缓存或可转移的冻结投影")
            return
        self.retention.apply(level)
        if level < previous:
            if pressure and (delay := self.guards[old_index].delay):
                details["retry_after_steps"] = delay
            moved = False
            if self.residency and level == 0 and forecast:
                baseline = current.project(allocated, self.demand.required(self.retention, 0))
                if baseline.pressured(self.budget):
                    moved = self._relocate(run, device, updated, step, baseline, details)
            if not moved:
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
        else:
            # Measure the first update with the new footprint before the
            # normal eight-update cadence resumes.
            self.next_check = updated + 1
        if self.trial and self.trial.active:
            details["trigger"] = "trial"
        reason = {"trial": "比较吞吐量", "forecast": "预计下一批显存紧张",
                  "pressure": "可用显存或预算不足", "stable": "显存余量持续充足"}[details["trigger"]]
        stats = self.checkpoint_stats()
        if "checkpoint_blocks" in stats:
            reason += f"，当前 {stats['checkpoint_blocks']} 个块使用梯度检查点"
        run.emit("activation_policy", step=step, level=level, **details, **stats,
                 change_bytes=self.retention.increment(min(level, previous), max(level, previous)),
                 message=f"动态激活缓存切换到「{_NAMES[level]}」，{reason}，调整前设备可用 {current.free / 2**30:.2f} GiB")

    def stats(self):
        stats = {**self.checkpoint_stats(), "activation_reductions": self.reductions, "activation_restores": self.restores,
                 "activation_final_level": self.levels[self.index]}
        if self.checks:
            stats.update(adaptive_checks=self.checks, adaptive_pressure_checks=self.pressures,
                         adaptive_predicted_checks=self.anticipated, adaptive_min_free_mib=round(self.minimum / _MIB, 2),
                         adaptive_budget_mib=self.budget // _MIB)
        if self.residency:
            stats.update(residency_moves=self.residency.moves, residency_peak_host_blocks=self.residency.peak)
        if self.trial:
            stats.update(self.trial.metrics)
        if self.pipeline:
            stats.update(self.pipeline.stats())
        return stats


def eager_retention(model, schedule):
    """Re-enable checkpoints on half, then all active blocks under pressure."""
    span, size = schedule["checkpoint_span"], schedule["eager_bytes"]
    first = schedule["depth"] - span
    keep = span // 2
    control = Retention(size, reduced_bytes=size * keep // span)
    prefix = "uncheckpointed_prefix" if hasattr(model, "uncheckpointed_prefix") else "first_adapted"
    control.track(model, "gradient_checkpointing", True, True)
    control.track(model, prefix, first, first + keep)
    return control


def controller(run, session, device):
    runtime = run.cfg["runtime"]
    if not runtime.get("adaptive_cache"):
        return None
    factory = getattr(session, "activation_controls", None)
    enabled = checkpoint_mode(run.cfg, device.type) == "adaptive"
    schedule = getattr(run, "resources", {}).get("schedule", {})
    if enabled and schedule.get("checkpoint_eager"):
        retention = eager_retention(session.model, schedule)
    else:
        retention = factory() if enabled and factory else None
    from .residency import create as make_residency

    residency = make_residency(runtime, session) if dynamic_offload(run.cfg, device.type) else None
    pipeline = None
    window = getattr(session, "prefetch_window", None)
    if (enabled and window and not window.staging and schedule.get("pipeline_blocks")
            and getattr(run, "inputs", {}).get("samples")):
        from .pipeline_control import create as make_pipeline

        pipeline = make_pipeline(run, device, window, schedule)
    if not (retention and retention.levels() or residency or pipeline):
        run.emit("activation_policy", message="当前计算配置没有可动态调整的额外激活缓存或冻结投影")
        return None
    retention = retention or Retention(0)
    scope = "、".join(name for name, active in (("梯度重算与激活缓存调度", retention.levels()),
                                             ("冻结投影调度", residency or pipeline)) if active)
    policy = runtime.get("adaptive_cache_policy", DEFAULT_POLICY)
    # A trial on a fully eager model would introduce backward recomputation
    # solely to time it. Keep pressure handling active even when skipping it.
    eager_speed = policy == "speed" and schedule.get("checkpoint_eager")
    note = "。已免重算，速度优先仅在显存紧张时恢复检查点" if eager_speed else ""
    run.emit("activation_policy", ceiling_bytes=retention.ceiling, budget_bytes=device_budget(runtime),
             adaptive_cache_policy=policy,
             message=f"{scope}已开启（{POLICIES[policy].title}），通常每 {_INTERVAL} 步检查显存余量，首批和更大的微批在更新前预估{note}")
    trial = None
    if (not eager_speed and retention.reduced is not None and retention.reduced < retention.ceiling
            and retention.levels() == (0, 1, 2)
            and (run.resources.get("microbatch_items", 1) > 1 or policy == "memory")):
        trial = CacheTrial(run.inputs["samples"], policy)
    return AdaptiveCache(retention, device_budget(runtime), trial, residency=residency, pipeline=pipeline,
                         samples=getattr(run, "inputs", {}).get("samples"), resources=getattr(run, "resources", {}),
                         stride=getattr(getattr(run, "component", None), "stride", 1),
                         model=getattr(session, "model", None))
