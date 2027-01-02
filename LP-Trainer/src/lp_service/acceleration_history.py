"""Bounded local evidence for operator selection. No models, prompts or paths in the index."""

from lp_trainer import __version__
from lp_trainer.kernels.hardware import native_bf16
from lp_trainer.kernels.registry import MOSS_OPTIONS, allows
from lp_trainer.kernels.settings import validate_requests
from lp_trainer.tuning import MEASURE, MOSS_TRANSFERS, NATIVE_ALTERNATIVES, OBSERVED_KERNELS, dispatch_issue
from lp_trainer.tuning_choice import best

from . import measurement_index as index
from .acceleration import REPLAYABLE
from .forecasts import measured_key

_FILENAME = "operator-measurements.json"
# Keep the second pass even when every compatible MOSS family is included.
_MAX_ROWS = 24
_VALUES = {
    "weight_prefetch": ("off", "overlap"),
    "attention_backend": ("auto", "flash", "cudnn", "efficient"),
    "int8_gemm": ("legacy", "fused"),
    "lora_backward": ("legacy",),
    **{key: ("legacy",) for key in NATIVE_ALTERNATIVES},
}


def _row(row):
    if not isinstance(row, dict) or row.get("error") or row.get("inactive"):
        return None
    dispatch = row.get("execution", {})
    if not isinstance(dispatch, dict) or any(v for k, v in dispatch.items() if k.endswith("_mismatch")):
        return None
    if not isinstance(row.get("id"), str) or not 0 < len(row["id"]) <= 48:
        return None
    fields = ("it_per_sec", "median_it_per_sec", "peak_reserved_mib")
    if not all(index.positive(row.get(k)) for k in fields):
        return None
    changes = row.get("changes")
    if (not isinstance(changes, dict) or not changes.keys() <= REPLAYABLE
            or (not changes) != (row["id"] == "current")):
        return None
    for k, v in changes.items():
        if k == "activation_cache_mib":
            if type(v) is not int or not -1 <= v <= 131072:
                return None
        elif k == "moss_cache_policy":
            if v not in ("legacy", "cost", "qkv", "resident"):
                return None
        elif k == "ffn_gate_cache" or k in MOSS_TRANSFERS or k in MOSS_OPTIONS:
            if type(v) is not bool:
                return None
        elif v not in _VALUES[k]:
            return None
    return {k: row[k] for k in ("id", "changes", *fields)}


def remember(home, cfg, result):
    """Only the isolated worker can produce a completed probe. Never import workflow evidence."""
    machine = result.get("machine") or {}
    work = result.get("work") or {}
    if (result.get("cached") or work.get("effective_batch") or machine.get("device") != "cuda"
            or machine.get("engine") != __version__
            or work.get("measured", 0) < MEASURE or work.get("accumulation") != work.get("requested_accumulation")
            or not result.get("inputs") or cfg["resume"]["state"]):
        return
    rows = []
    for item in result["results"]:
        if not (row := _row(item)):
            continue
        # Check the baseline/alternative pair before dropping execution counters
        # from the compact index. Older measurements without hits cannot opt out.
        if row["changes"].keys() & (*OBSERVED_KERNELS, *MOSS_TRANSFERS, *MOSS_OPTIONS) and dispatch_issue(row, item, result["results"][0]):
            continue
        rows.append(row)
    if not rows or rows[0]["id"] != "current" or len({r["id"] for r in rows}) != len(rows):
        return
    record = dict(measured_at=result["measured_at"], key=measured_key(cfg), inputs=result["inputs"],
                  machine=index.device(machine),
                  multi_bucket=bool(work.get("multi_bucket")), results=rows[:_MAX_ROWS])
    index.append(home, _FILENAME, record)


def _memory_conflict(changes):
    return (changes.get("weight_prefetch") == "overlap" or changes.get("ffn_gate_cache")
            or changes.get("moss_cache_policy", "legacy") != "legacy"
            or changes.get("activation_cache_mib", 0) != 0)


def rate_probe(report, decision):
    """Rank raw local results again on cache hits. No extra device work."""
    if (not decision or decision["strategy"] not in ("auto", "memory", "speed")
            or report.get("work", {}).get("effective_batch") or not decision.get("budget_mib")):
        return report
    strategy = decision["strategy"]
    rows = report["results"]
    if strategy == "memory":
        rows = [r for r in rows if not _memory_conflict(r.get("changes", {}))]
    budget = decision["budget_mib"]
    if report.get("budget_gib"):
        budget = min(budget, report["budget_gib"] * 1024)
    result = best([rows], budget, strategy)
    return {**report, "recommended": result["id"] if result else None,
            "selection_budget_mib": budget, "selection_strategy": strategy,
            "saving": result.get("saving") if result else None}


def _usable(cfg, decision, report):
    rows = report.get("results")
    if not isinstance(rows, list):
        return []
    eligible = []
    seen = set()
    locked = set(decision["locked"])
    for item in rows[:_MAX_ROWS]:
        row = _row(item)
        if not row or row["changes"].keys() & locked:
            continue
        # Identifiers are used in recommendation details. Ambiguity could replay the
        # wrong row, bypassing both the throughput and reserved-memory checks.
        if row["id"] in seen:
            return []
        seen.add(row["id"])
        if any(k not in cfg["runtime"] or cfg["runtime"][k] == v for k, v in row["changes"].items()):
            continue
        if decision["strategy"] == "memory" and _memory_conflict(row["changes"]):
            continue
        if any(not allows(cfg, k) for k in row["changes"].keys() & OBSERVED_KERNELS):
            continue
        try:
            validate_requests({**cfg, "runtime": {**cfg["runtime"], **row["changes"]}})
        except ValueError:
            continue
        eligible.append(row)
    return eligible if eligible and eligible[0]["id"] == "current" else []


def _winner(sweeps, budget, strategy="speed"):
    """Historical replay requires a known, positive memory ceiling."""
    return best(sweeps, budget, strategy) if index.positive(budget) else None


def select(home, comp, identity):
    """Only choose a combination from the latest matching sweep. Never mix workload types."""
    decision = comp.acceleration
    if (not decision or decision["strategy"] not in ("auto", "speed", "memory") or not decision["machine"]
            or not native_bf16(decision["machine"].get("capability"))
            or comp.cfg["runtime"]["low_vram"] or comp.cfg["resume"]["state"]):
        return
    inputs = index.signature(identity)
    key = measured_key(comp.cfg)
    try:
        sweeps = []
        newest = None
        for report in index.reports(home, _FILENAME):
            if (key != report.get("key") or inputs != report.get("inputs")
                    or not index.same_card(report.get("machine"), decision["machine"])):
                continue
            if newest and newest.get("multi_bucket") != report.get("multi_bucket"):
                continue
            rows = _usable(comp.cfg, decision, report)
            if not rows:
                continue
            newest = newest or report
            sweeps.append(rows)
            if len(sweeps) == index.REPEATS:
                break
        if not newest:
            decision["reasons"].append("暂无匹配的本机测速记录，可在「训练加速」中测速。")
            return
        row = _winner(sweeps, decision["budget_mib"], decision["strategy"])
        if row is None:
            decision["reasons"].append("本机实测峰值超过当前显存余量，保留规则方案。")
            return
        decision.update(source="history", evidence={**row, "measured_at": newest["measured_at"],
                        "multi_bucket": bool(newest.get("multi_bucket")), "compared": len(sweeps[0])})
        decision["changes"].update(row["changes"])
        if row.get("saving"):
            reasons = decision["reasons"]
            allowance = round(100 * (1 - row["saving"]["threshold"]))
            reasons.append(f"最近一次和多数同组测速中，平均与单步中位速度损失都不超过 {allowance}%，优先减少峰值显存。")
        elif row["id"] == "current":
            decision["reasons"].append("没有其他方案在预算内稳定胜出，保留基准组合。")
        elif max(group[0]["peak_reserved_mib"] for group in sweeps) > decision["budget_mib"]:
            decision["reasons"].append("基准组合超出显存预算，采用预算内的实测组合。")
        else:
            decision["reasons"].append("采用预算内通过吞吐量和中位速度校验的实测组合。")
    except (OSError, ValueError, RecursionError):
        decision["reasons"].append("本机测速索引不可用，保留规则方案。")
