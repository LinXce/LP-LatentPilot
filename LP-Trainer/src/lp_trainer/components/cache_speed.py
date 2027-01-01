"""One bounded comparison of two valid activation plans on real updates."""

import math
from collections import defaultdict, deque
from statistics import median

_WINDOW = 16
_MIN_PAIRS = 8
_WARMUP = 8
_MIN_GAIN = 1.03


class CacheTrial:
    """Never re-run a sample or time an export. The memory controller owns safety."""

    def __init__(self, samples):
        self.samples = samples
        self.full = deque(maxlen=_WINDOW)
        self.reduced = []
        self.active = False
        self.finished = False
        self.prefer_reduced = False
        self.skip = _WARMUP

    def record(self, group, elapsed):
        if self.finished:
            return
        if not math.isfinite(elapsed) or elapsed <= 0:
            # Do not hold the lower level indefinitely on invalid timings.
            self.cancel()
            return
        if self.skip:
            self.skip -= 1
            return
        if len(self.reduced) >= _WINDOW:
            return
        # Match the microbatch pattern and approximate image cost, including
        # incomplete buckets. Ignore ordering, not the amount of work.
        layout = []
        for indices in group:
            width, height = self.samples[indices[0]]["bucket"]
            layout.append((len(indices), (width * height + 32768) // 65536))
        count = sum(map(len, group))
        window = self.reduced if self.active else self.full
        window.append((tuple(sorted(layout)), count, elapsed))

    def ready(self, remaining):
        return (not self.active and not self.finished and len(self.full) == _WINDOW
                and remaining > 2 * _WINDOW)

    def start(self):
        self.active = True
        # Ignore cache release, allocator warmup and the first changed step.
        self.skip = 2

    def cancel(self):
        self.active = False
        self.finished = True
        self.full.clear()
        self.reduced.clear()

    def compare(self):
        """Return paired images/s, or no verdict when the workloads diverge."""
        if not self.active or len(self.reduced) < _WINDOW:
            return None
        times = defaultdict(lambda: ([], []))
        for side, window in enumerate((self.full, self.reduced)):
            for key, count, seconds in window:
                times[key][side].append(seconds / count)
        # Use the same weights for both measurements. Medians resist one-off
        # library compilation and transient operating-system stalls.
        pairs = images = 0
        full = reduced = 0.
        for key, (first, second) in times.items():
            size = min(len(first), len(second))
            if size < 2:
                continue
            pairs += size
            weight = size * sum(n for n, _ in key)
            images += weight
            full += weight * median(first)
            reduced += weight * median(second)
        self.cancel()
        if pairs < _MIN_PAIRS:
            return ()
        self.prefer_reduced = full >= _MIN_GAIN * reduced
        return images / full, images / reduced
