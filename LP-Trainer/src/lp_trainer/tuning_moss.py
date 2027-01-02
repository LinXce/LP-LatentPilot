"""MOSS trials change implementation and placement only, never training recipes."""
from .components.projection_policy import first_adapted
from .kernels.registry import MOSS_OPTIONS, allows, candidates


def propose(cfg, add):
    r = cfg["runtime"]
    opts = cfg.get(cfg.get("components", {}).get("adapter", "lora"), {})
    for key in MOSS_OPTIONS:
        if key not in r:
            continue
        if key == "moss_frozen_ffn" and not first_adapted(opts):
            continue
        if key == "moss_single_attention" and cfg["training"].get("batch_size", 1) != 1:
            continue
        if key == "moss_cache_policy":
            for mode in ("cost", "qkv", "resident", "legacy"):
                if mode == "legacy" and r[key] == "legacy":
                    continue
                trial = {**cfg, "runtime": {**r, key: mode}}
                if mode == "legacy" or allows(trial, key):
                    add("moss_cache_" + mode, **{key: mode})
        elif allows({**cfg, "runtime": {**r, key: True}}, key):
            add(key, **{key: not r[key]})


def applicable(cfg, patch, transformer, capability, segments):
    requested = [k for k, v in patch.items() if k in MOSS_OPTIONS and v not in (False, "legacy")]
    if not requested:
        return True
    trial = {**cfg, "runtime": {**cfg["runtime"], **patch}}
    if "moss_single_attention" in requested and not any(s["batch"] == 1 for s in segments):
        return False
    states = candidates(trial, transformer, capability=capability)
    return all(states[k] == "candidate" for k in requested)


def issue(patch, metrics, current):
    for key, label in MOSS_OPTIONS.items():
        if key not in patch:
            continue
        hit = metrics.get(f"op_{key}_used", 0)
        if patch[key] not in (False, "legacy"):
            if not hit:
                return f"本次没有命中{label}，不推荐该组合"
        elif hit or not current.get(f"op_{key}_used"):
            return f"关闭{label}前后没有实际调用差异"
    return None


def packed_replay(results, limit):
    """An independent sweep cannot expose FA2 reuse until both options are active."""
    packed = cache = False
    for row in results[1:]:
        if (row.get("error") or row.get("inactive") or not row.get("it_per_sec")
                or row.get("peak_reserved_mib", 0) > limit):
            continue
        metrics = row.get("execution") or {}
        if any(v for k, v in metrics.items() if k.endswith("_mismatch")):
            continue
        if row["changes"] == {"moss_flash_varlen": True}:
            packed = bool(metrics.get("op_moss_flash_varlen_reusable"))
        if row["changes"] == {"moss_cache_policy": "cost"}:
            cache = bool(metrics.get("op_moss_cache_policy_used"))
    return packed and cache


def combined(results, baseline, limit):
    """Reserve one second-pass slot for compatible, individually measured wins."""
    winners = []
    for row in results[1:]:
        patch = row["changes"]
        if (row.get("error") or row.get("inactive") or not row.get("it_per_sec")
                or not patch.keys() & MOSS_OPTIONS.keys() or row.get("peak_reserved_mib", 0) > limit
                or issue(patch, row.get("execution") or {}, baseline.get("execution") or {})):
            continue
        if (row["it_per_sec"] > baseline.get("it_per_sec", 0)
                and row.get("median_it_per_sec", 0) >= baseline.get("median_it_per_sec", 0)):
            winners.append(row)
    merged = {}
    for row in sorted(winners, key=lambda w: -w["it_per_sec"]):
        if merged.keys().isdisjoint(row["changes"]):
            merged.update(row["changes"])
    return merged if len(merged) > 1 else {}
