"""Pure microbatch memory forecasts. No allocator, model, or driver dependencies."""

from typing import NamedTuple

from .scheduling import MIB, PRESSURE_BYTES


class Reading(NamedTuple):
    free: int
    reserved: int

    def pressured(self, budget):
        return self.free < PRESSURE_BYTES or (budget > 0 and self.reserved > budget + 64 * MIB)

    def shortfall(self, budget):
        return max(0, PRESSURE_BYTES - self.free, self.reserved - budget if budget else 0)

    def project(self, allocated, needed):
        # Peak activation storage can reuse cached allocator blocks. Do not
        # count these blocks as both paid-for memory and a new allocation.
        growth = max(0, needed - max(0, self.reserved - allocated))
        return Reading(self.free - growth, self.reserved + growth)


class BatchDemand:
    """Upper envelope of one simultaneous microbatch, never the accumulation sum."""

    def __init__(self, samples, resources, stride):
        self.samples = samples
        self.stride = stride
        self.text = resources.get("max_text_tokens") or 0
        self.limit = resources.get("microbatch_token_rows", 0)
        self.activations = resources.get("activation_device_bytes", 0)
        self.rows = self.peak = self.last_check = 0

    def upcoming(self, group):
        rows = 0
        for indices in group:
            first = self.samples[indices[0]]
            if "image_tokens" in first and "budget_text" in first:
                length = max(self.samples[i]["image_tokens"] + self.samples[i]["budget_text"] for i in indices)
            else:
                w, h = first["bucket"]
                length = (w // self.stride) * (h // self.stride) + self.text
            rows = max(rows, len(indices) * length)
        self.rows = rows
        # Revisit a known large bucket if the last decision was made on a
        # smaller one. Avoid per-update driver calls for small text variations.
        larger = rows > self.peak or (self.last_check and rows * 4 >= self.last_check * 5)
        self.peak = max(self.peak, rows)
        return larger

    def required(self, retention, level):
        self.last_check = self.rows
        if not self.limit or not self.rows:
            return 0
        optional = retention.increment(0, level) if level else 0
        return (self.activations + optional) * self.rows // self.limit
