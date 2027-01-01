"""Compare the same measured patches within a sweep, without loading a device."""
from math import inf, isfinite
from statistics import median
from typing import NamedTuple

from .components.cache_speed import POLICIES

# Smaller allocator differences can be a single cached segment changing size.
MIN_SAVING_MIB = 128
_MIN_GAIN = POLICIES["speed"].min_throughput
_MIN_RATE = {"auto": POLICIES["balanced"].min_throughput, "memory": POLICIES["memory"].min_throughput}


def _positive(value):
    return type(value) in (int, float) and 0 < value < 1e12 and isfinite(value)


def _typical(row):
    return row.get("median_it_per_sec", row["it_per_sec"])


def _valid(row):
    return (isinstance(row, dict) and isinstance(row.get("id"), str)
            and not row.get("inactive") and not row.get("error")
            and _positive(row.get("it_per_sec")) and _positive(_typical(row))
            and ("peak_reserved_mib" not in row or _positive(row["peak_reserved_mib"])))


def _ratio(row, reference):
    return min(row["it_per_sec"] / reference["it_per_sec"], _typical(row) / _typical(reference))


def _saving(row, ref, threshold):
    return {
        "reference": ref["id"], "saved_mib": ref["peak_reserved_mib"] - row["peak_reserved_mib"],
        "rate_ratio": row["it_per_sec"] / ref["it_per_sec"],
        "median_ratio": _typical(row) / _typical(ref), "threshold": threshold,
    }


class _Series(NamedTuple):
    samples: dict
    peak: float
    rate: float

    @property
    def latest(self):
        return self.samples[0]

    def passes(self, other, threshold, saving=0):
        """Compare only co-measured rows. The newest and a strict majority must pass."""
        checks = []
        for index, row in self.samples.items():
            if (ref := other.samples.get(index)) is not None:
                checks.append(_ratio(row, ref) >= threshold and (
                    not saving or ref["peak_reserved_mib"] - row["peak_reserved_mib"] >= saving))
        return checks[0] and sum(checks) * 2 > len(checks)


def _series(row, older, baseline):
    # Identifiers can change between sweeps, e.g. a different midpoint cap.
    # Match the complete patch. Older rows can confirm, never create an option.
    samples = {0: row}
    for index, group in enumerate(older, 1):
        pair = [r for r in group if _valid(r) and r.get("changes") == row.get("changes")]
        if len(pair) == 1 and _valid(group[0]):
            samples[index] = pair[0]
    peak = max(s.get("peak_reserved_mib", inf) for s in samples.values())
    # Normalize speeds to their own baseline to account for device clocks.
    rate = median(s["it_per_sec"] / (older[i - 1][0] if i else baseline)["it_per_sec"]
                  for i, s in samples.items()) if baseline else row["it_per_sec"]
    return _Series(samples, peak, rate)


def best(sweeps, budget_mib, strategy="speed"):
    """Pick an actual combination. A zero limit means an unconstrained standalone probe."""
    if not sweeps:
        return None
    latest = [r for r in sweeps[0] if _valid(r)]
    current = next((r for r in latest if r["id"] == "current"), None)
    series = [_series(r, sweeps[1:], current) for r in latest]
    fit = [s for s in series if not budget_mib or s.peak <= budget_mib]
    if not fit:
        return None
    base = next((s for s in fit if s.latest is current), None)
    if base and strategy == "memory":
        # The memory-first policy cannot increase the observed worst case.
        fit = [s for s in fit if s.peak <= base.peak]
    faster = [s for s in fit if not base or s is base or s.passes(base, _MIN_GAIN)]
    fast = max(faster, key=lambda s: s.rate)
    chosen, detail = fast, {}
    threshold = _MIN_RATE.get(strategy)
    if threshold and isfinite(fast.peak):
        # Never make extra quantization or a numerical-mode switch just to
        # save memory. Optional precision comparisons retain their own rules.
        numeric = {"compute_mode", "nvfp4_backward", "nvfp4_forward", "fp8_gemm", "grouped_gemm"}
        safe = []
        for s in fit:
            if fast.peak - s.peak < MIN_SAVING_MIB or numeric.intersection(s.latest.get("changes", {})):
                continue
            # A cheaper runner-up must also have a reason to displace the
            # original. Otherwise a big high-memory winner can trick the
            # selector into a noisy change that uses more than the baseline.
            if base and s is not base and s not in faster and (
                base.peak - s.peak < MIN_SAVING_MIB or not s.passes(base, threshold, MIN_SAVING_MIB)
            ):
                continue
            if s.passes(fast, threshold, MIN_SAVING_MIB):
                safe.append(s)
        if safe:
            chosen = min(safe, key=lambda s: (s.peak, -s.rate))
            detail["saving"] = _saving(chosen.latest, fast.latest, threshold)
    result = {**chosen.latest, "repeats": len(chosen.samples), **detail}
    if isfinite(chosen.peak):
        result["peak_reserved_mib"] = chosen.peak
    return result


def batch_choices(rows, budget_mib, effective, cuda):
    """Rank a single timed workload for all goals. No GPU calls or training changes."""
    result = {"throughput": None, "balanced": None}
    if cuda:
        result["memory"] = None
    if (type(effective) is not int or not 2 <= effective <= 64
            or (budget_mib != 0 and not _positive(budget_mib))):
        return result
    usable, seen = [], set()
    for row in rows:
        if not _valid(row) or not row["id"] or "median_it_per_sec" not in row:
            continue
        batch, accumulation = row.get("batch"), row.get("accumulation")
        if (type(batch) is not int or type(accumulation) is not int or not 1 <= accumulation <= 8
                or not 1 <= batch <= 64 or batch * accumulation != effective):
            continue
        if row["id"] in seen:
            return result
        seen.add(row["id"])
        peak = row.get("peak_reserved_mib", inf)
        if cuda and (peak == inf or (budget_mib and peak > budget_mib)):
            continue
        if "peak_allocated_mib" in row and (not _positive(row["peak_allocated_mib"])
                                             or row["peak_allocated_mib"] > peak):
            continue
        if ("images_per_sec" in row and (not _positive(row["images_per_sec"])
                or abs(row["images_per_sec"] / row["it_per_sec"] - effective) > 1e-6)):
            continue
        execution = row.get("execution", {})
        if not isinstance(execution, dict) or any(v for k, v in execution.items() if k.endswith("_mismatch")):
            continue
        usable.append(row)
    if not usable:
        return result

    def rate(row):
        return min(row["it_per_sec"], row["median_it_per_sec"])

    def memory_first(row):
        return row["peak_reserved_mib"], -rate(row), row["id"] != "current"

    fast = max(usable, key=lambda row: (rate(row), row["id"] == "current"))
    result["throughput"] = result["balanced"] = {"id": fast["id"]}
    if cuda:
        result["memory"] = {"id": min(usable, key=memory_first)["id"]}
        threshold = _MIN_RATE["auto"]
        efficient = [row for row in usable if _ratio(row, fast) >= threshold
                     and fast["peak_reserved_mib"] - row["peak_reserved_mib"] >= MIN_SAVING_MIB]
        if efficient:
            row = min(efficient, key=memory_first)
            result["balanced"] = {"id": row["id"], "saving": _saving(row, fast, threshold)}
    return result
