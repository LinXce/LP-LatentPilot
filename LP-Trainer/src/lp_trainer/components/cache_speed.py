"""One bounded comparison of two valid activation plans on real updates."""

import math
from collections import defaultdict, deque
from statistics import median
from typing import NamedTuple

_WINDOW = 16
_MIN_PAIRS = 8
_WARMUP = 8
_SETTLE = 2


class CachePolicy(NamedTuple):
    title: str
    min_throughput: float   # reduced images/s divided by initial images/s


DEFAULT_POLICY = "balanced"
POLICIES = {
    "balanced": CachePolicy("均衡", 0.98),
    "speed": CachePolicy("速度优先", 1.03),
    "memory": CachePolicy("显存优先", 0.90),
}


def timed_batch(samples, group, elapsed):
    # Match the microbatch pattern and approximate image cost, including
    # incomplete buckets. Ignore ordering, not the amount of work.
    layout = []
    for indices in group:
        width, height = samples[indices[0]]["bucket"]
        layout.append((len(indices), (width * height + 32768) // 65536))
    count = sum(map(len, group))
    return tuple(sorted(layout)), count, elapsed


def paired_speed(baseline, candidate, minimum):
    times = defaultdict(lambda: ([], []))
    for side, window in enumerate((baseline, candidate)):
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
    if (pairs < minimum or not (0 < full < math.inf and 0 < reduced < math.inf)):
        return ()
    return pairs, images / full, images / reduced


class CacheTrial:
    """Never re-run a sample or time an export. The memory controller owns safety."""

    def __init__(self, samples, policy=DEFAULT_POLICY):
        self.samples = samples
        self.policy = POLICIES[policy]
        self.memory_first = policy == "memory"
        self.metrics = {}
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
        window = self.reduced if self.active else self.full
        window.append(timed_batch(self.samples, group, elapsed))

    def ready(self, remaining, interval=8):
        # Memory-first also admits shorter runs if the reduced window, settling
        # updates and a subsequent poll all fit. Never redo a training update.
        reserve = _WINDOW + _SETTLE + interval if self.memory_first else 2 * _WINDOW
        return (not self.active and not self.finished and len(self.full) == _WINDOW
                and remaining > reserve)

    def start(self):
        self.active = True
        # Ignore cache release, allocator warmup and the first changed step.
        self.skip = _SETTLE

    def cancel(self):
        self.active = False
        self.finished = True
        self.full.clear()
        self.reduced.clear()

    def compare(self):
        """Return paired images/s, or no verdict when the workloads diverge."""
        if not self.active or len(self.reduced) < _WINDOW:
            return None
        result = paired_speed(self.full, self.reduced, _MIN_PAIRS)
        self.cancel()
        if not result:
            return ()
        pairs, initial_rate, reduced_rate = result
        # Both timings represent the same weighted image count. Compare the
        # unrounded throughput ratio, not the percentage increase in latency.
        ratio = reduced_rate / initial_rate
        minimum = self.policy.min_throughput
        self.prefer_reduced = ratio >= minimum or math.isclose(ratio, minimum, rel_tol=1e-12)
        self.metrics = dict(adaptive_matched_pairs=pairs,
                            adaptive_initial_images_per_sec=initial_rate,
                            adaptive_reduced_images_per_sec=reduced_rate,
                            adaptive_min_throughput_pct=round(minimum * 100),
                            adaptive_prefer_reduced=int(self.prefer_reduced))
        return initial_rate, reduced_rate
