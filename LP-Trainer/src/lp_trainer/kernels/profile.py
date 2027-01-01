"""Optional per-update timeline. Never synchronize between operators or reset peaks."""
import math
import os
import time
from collections import defaultdict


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

    @classmethod
    def optional(cls, runtime, device):
        if runtime.get("kernel_profile") or os.environ.get("LP_KERNEL_PROFILE") == "1":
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

    def report(self):
        self._collect(block=True)
        return {"clock": "cuda" if self.gpu else "cpu", "updates": self.samples,
                "skipped": self.skipped, "truncated": self.truncated,
                "mean_ms": {name: round(ms / self.samples, 4) for name, ms in self.totals.items()}
                if self.samples and not self.truncated else {}}
