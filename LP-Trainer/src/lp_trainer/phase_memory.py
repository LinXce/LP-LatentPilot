"""CUDA allocator peaks at stage boundaries, independent of training step profiling."""

from contextlib import contextmanager

from .runtime import peak

KINDS = ("latents", "text", "setup", "train", "validation", "save", "sample")
QUANTITIES = ("allocated", "reserved")
FIELDS = tuple(f"phase_{kind}_{q}_mib" for kind in KINDS for q in QUANTITIES)


def encoding_peaks(item):
    """Encoding has separate processes. A cache hit without an encoder has no observation."""
    if (item.get("status") != "completed" or item.get("encoding_device") != "cuda"
            or item.get("stage") not in ("cache-latents", "cache-text")):
        return {}
    key = item["stage"].removeprefix("cache-")
    pair = [item.get("peak_" + q + "_mib") for q in QUANTITIES]
    if not all(type(n) in (float, int) and 0 < n < 2**30 for n in pair) or pair[0] > pair[1]:
        return {}
    return {f"phase_{key}_{q}_mib": n for q, n in zip(QUANTITIES, pair, strict=True)}


class DevicePeaks:
    """Reset counters only between phases, never free caches or synchronize a stream."""

    def __init__(self, device, *, probe=False):
        self.device = device
        self.cuda = None
        self.current = "setup"
        self.values = {}
        self.global_peaks = {}
        if device.type == "cuda" and not probe:
            from torch import cuda

            self.cuda = cuda

    def _close(self):
        for q, read in (("allocated", self.cuda.max_memory_allocated),
                        ("reserved", self.cuda.max_memory_reserved)):
            value = round(read(self.device) / 2**20, 2)
            field = f"peak_{q}_mib"
            self.global_peaks[field] = max(value, self.global_peaks.get(field, 0))
            if self.current:
                field = f"phase_{self.current}_{q}_mib"
                self.values[field] = max(value, self.values.get(field, 0))

    def _begin(self, kind):
        # Counters keep advancing between named phases too. Preserve a peak
        # reached by pending copies or callbacks without charging it to a phase.
        self._close()
        self.cuda.reset_peak_memory_stats(self.device)
        self.current = kind

    def training(self):
        if self.cuda is not None and self.current != "train":
            self._begin("train")

    def reading(self):
        """One allocator snapshot on the host, before validation, saves and sampling."""
        if self.cuda is None:
            return {}
        # Unlike two memory_stats() calls this avoids flattening the whole table
        # twice. Optional telemetry must not affect an update or the peak counters.
        try:
            stats = self.cuda.memory.memory_stats_as_nested_dict(self.device)
            return {
                f"{q}_mib": round(stats[q + "_bytes"]["all"]["current"] / 2**20, 2)
                for q in QUANTITIES
            }
        except (AttributeError, KeyError, TypeError, RuntimeError, NotImplementedError):
            return {}

    @contextmanager
    def during(self, kind):
        if self.cuda is None or self.current == kind:
            yield
            return
        self._begin(kind)
        try:
            yield
        finally:
            self._close()
            self.current = None

    def summary(self):
        if self.cuda is not None:
            self._close()
        return {**peak(self.device), **self.global_peaks, **self.values}
