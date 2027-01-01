"""Optional per-update timeline. Never synchronize between operators or reset peaks."""
import math
import os
import time
from collections import defaultdict


def requested(runtime):
    return runtime.get("kernel_profile") or os.environ.get("LP_KERNEL_PROFILE") == "1"


class TransferProfile:
    """Copy and consumer wait intervals overlap. Never sum the two totals."""

    def __init__(self):
        self.active = False
        self.samples = 0
        self.events = []
        self.result = {}

    def begin(self, completed):
        self.active = 0 < completed <= 4

    def start(self, kind, stream):
        if not self.active or len(self.events) >= 1024:
            return None
        import torch

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        self.events.append((kind, start, end))
        return end

    def end(self):
        self.samples += int(self.active)
        self.active = False

    def summary(self, *, wait=True):
        if self.result:
            return self.result
        if not self.samples or not self.events or len(self.events) >= 1024:
            return {}
        # An in-training decision can be postponed. Never stall either stream
        # to read a measurement, even if the next batch is already being primed.
        if not wait and (self.samples < 4 or self.active):
            return {}
        for end in {key: end for key, _, end in self.events}.values():
            if wait:
                end.synchronize()
            elif not end.query():
                return {}
        totals = {"copy": 0., "wait": 0.}
        for key, start, end in self.events:
            totals[key] += start.elapsed_time(end)
        self.result = dict(profile_batches=self.samples, profile_copies=sum(k == "copy" for k, _, _ in self.events),
                           **{key + "_ms": round(ms / self.samples, 4) for key, ms in totals.items()})
        self.events.clear()
        return self.result


class StepProfile:
    """Record a bounded window on the consumer stream, including its waits.

    CUDA events on other streams overlap. Each interval is charged once to
    the consumer that waits for it. Host timings apply to CPU-only sessions.
    """
    def __init__(self, device, steps=32):
        self.device = device
        self.remaining = steps
        self.samples = 0
        self.intervals = []
        self.previous = None
        self.totals = defaultdict(float)
        self.gpu = device.type == "cuda"
        self.recording = False
        self.limit = 2048
        self.truncated = False
        self.skipped = 0
        self.next_preview = 1

    @classmethod
    def optional(cls, runtime, device):
        if requested(runtime):
            return cls(device)
        return None

    def _clock(self):
        if not self.gpu:
            return time.perf_counter()
        import torch
        stamp = torch.cuda.Event(enable_timing=True)
        stamp.record(torch.cuda.current_stream(self.device))
        return stamp

    def begin(self, *, warmup=False):
        if warmup:
            self.skipped += 1
            return None
        self.recording = self.remaining > 0
        if self.recording:
            self.previous = self._clock()
        return self if self.recording else None

    def mark(self, name):
        if not self.recording:
            return
        current = self._clock()
        self.intervals.append((name, self.previous, current))
        self.previous = current
        # Keep long accumulation schedules bounded without forcing a sync.
        if len(self.intervals) >= self.limit:
            self._collect(block=False)
            if len(self.intervals) >= self.limit:
                self.recording = False
                self.remaining = 0
                self.truncated = True

    def end(self, *, ema=True):
        if self.recording:
            self.mark("ema" if ema else "finish")
            self.samples += 1
            self.remaining -= 1
            self.recording = False

    def _collect(self, *, block):
        if not self.intervals:
            return
        if self.gpu and block:
            self.intervals[-1][2].synchronize()
        for index, (name, start, end) in enumerate(self.intervals):
            if self.gpu and not block and not end.query():
                self.intervals = self.intervals[index:]
                return
            elapsed = start.elapsed_time(end) if self.gpu else (end - start) * 1000
            if math.isfinite(elapsed):
                self.totals[name] += max(0., elapsed)
        self.intervals.clear()

    def preview(self):
        """At most four partial reports. Never synchronize the training stream."""
        if self.recording or self.truncated or self.samples < self.next_preview:
            return None
        if self.gpu and self.intervals and not self.intervals[-1][2].query():
            return None
        self._collect(block=False)
        if self.intervals:
            return None
        self.next_preview = next((n for n in (4, 16, 32) if n > self.samples), float("inf"))
        return self._summary()

    def report(self):
        self._collect(block=True)
        return self._summary()

    def _summary(self):
        return {"clock": "cuda" if self.gpu else "cpu", "updates": self.samples,
                "skipped": self.skipped, "truncated": self.truncated,
                "mean_ms": {name: round(ms / self.samples, 4) for name, ms in self.totals.items()}
                if self.samples and not self.truncated else {}}
