"""Bounded local evidence for operator selection. No models, prompts or paths in the index."""

import logging
import math
import time
from statistics import median

from lp_trainer import __version__
from lp_trainer.files import plain_path, read_json, write_json
from lp_trainer.identity import measured_inputs
from lp_trainer.kernels.hardware import native_bf16
from lp_trainer.kernels.registry import allows
from lp_trainer.kernels.settings import validate_requests
from lp_trainer.tuning import MEASURE, NATIVE_ALTERNATIVES, dispatch_issue, recommend

from .acceleration import REPLAYABLE
from .forecasts import measured_key

_FILENAME = "operator-measurements.json"
_TTL = 30 * 86400
_LIMIT = 32
_REPEATS = 5
_VALUES = {
    "weight_prefetch": ("off", "overlap"),
    "attention_backend": ("auto", "flash", "cudnn", "efficient"),
    "int8_gemm": ("legacy", "fused"),
    "lora_backward": ("legacy",),
    **{key: ("legacy",) for key in NATIVE_ALTERNATIVES},
}


def _reports(home):
    path = plain_path(home / _FILENAME)
    if path.is_file() and path.stat().st_size <= 512 * 1024:
        data = read_json(path)
        if data.get("version") == 1 and isinstance(data.get("reports"), list):
            for report in data["reports"][:_LIMIT]:
                if (isinstance(report, dict) and type(report.get("measured_at")) is int
                        and 0 <= time.time() - report["measured_at"] < _TTL):
                    yield report


def _positive(value):
    return type(value) in (int, float) and 0 < value < 1e9 and math.isfinite(value)


def _row(row):
    if not isinstance(row, dict) or row.get("error") or row.get("inactive"):
        return None
    dispatch = row.get("execution", {})
    if not isinstance(dispatch, dict) or any(v for k, v in dispatch.items() if k.endswith("_mismatch")):
        return None
    if not isinstance(row.get("id"), str) or not 0 < len(row["id"]) <= 48:
        return None
    fields = ("it_per_sec", "median_it_per_sec", "peak_reserved_mib")
    if not all(_positive(row.get(k)) for k in fields):
        return None
    changes = row.get("changes")
    if (not isinstance(changes, dict) or not changes.keys() <= REPLAYABLE
            or (not changes) != (row["id"] == "current")):
        return None
    for k, v in changes.items():
        if k == "activation_cache_mib":
            if type(v) is not int or not -1 <= v <= 131072:
                return None
        elif k == "ffn_gate_cache":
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
        if row["changes"].keys() & NATIVE_ALTERNATIVES and dispatch_issue(row, item, result["results"][0]):
            continue
        rows.append(row)
    if not rows or rows[0]["id"] != "current" or len({r["id"] for r in rows}) != len(rows):
        return
    record = dict(measured_at=result["measured_at"], key=measured_key(cfg), inputs=result["inputs"],
                  machine={k: machine.get(k) for k in ("name", "driver", "torch", "engine", "capability", "total_mib")},
                  multi_bucket=bool(work.get("multi_bucket")), results=rows[:16])
    try:
        old = list(_reports(home))
    except (OSError, ValueError, RecursionError):
        old = []
    try:
        # One service owns the home and only one speed probe can run at a time.
        write_json(plain_path(home / _FILENAME), dict(version=1, reports=[record, *old[:_LIMIT - 1]]))
    except (OSError, ValueError, RecursionError):
        logging.warning("本机测速索引不可写，已保留本次测速结果", exc_info=True)


def _same_card(saved, card):
    return (isinstance(saved, dict) and saved.get("engine") == __version__ and card.get("driver")
            and all(card.get(k) == saved.get(k) for k in ("driver", "name", "capability", "torch"))
            and _positive(saved.get("total_mib")) and abs(saved["total_mib"] - card["total_mib"]) <= 256)


def _usable(cfg, decision, report):
    rows = report.get("results")
    if not isinstance(rows, list):
        return []
    eligible = []
    seen = set()
    locked = set(decision["locked"])
    for item in rows[:16]:
        row = _row(item)
        if not row or row["changes"].keys() & locked:
            continue
        # recommend() returns an identifier. Ambiguity here could replay the
        # wrong row, bypassing both the throughput and reserved-memory checks.
        if row["id"] in seen:
            return []
        seen.add(row["id"])
        if any(k not in cfg["runtime"] or cfg["runtime"][k] == v for k, v in row["changes"].items()):
            continue
        if any(not allows(cfg, k) for k in row["changes"].keys() & NATIVE_ALTERNATIVES):
            continue
        try:
            validate_requests({**cfg, "runtime": {**cfg["runtime"], **row["changes"]}})
        except ValueError:
            continue
        eligible.append(row)
    return eligible if eligible and eligible[0]["id"] == "current" else []


def _winner(sweeps, budget):
    """Keep a tested patch intact. Compare against each sweep's own baseline."""
    ranked = []
    latest = sweeps[0]
    for row in latest:
        pairs = [(latest[0], row)]
        for group in sweeps[1:]:
            match = next((r for r in group if r["changes"] == row["changes"]), None)
            if match:
                pairs.append((group[0], match))
        peak = max(candidate["peak_reserved_mib"] for _, candidate in pairs)
        if peak > budget:
            continue
        if row is not latest[0] and latest[0]["peak_reserved_mib"] <= budget:
            # If the baseline fits, require both throughput metrics to pass in
            # the newest run and in a strict majority of paired measurements.
            wins = [recommend([base, candidate], 0) == candidate["id"] for base, candidate in pairs]
            if not wins[0] or sum(wins) * 2 <= len(wins):
                continue
        relative = median(candidate["it_per_sec"] / base["it_per_sec"] for base, candidate in pairs)
        ranked.append((relative, {**row, "peak_reserved_mib": peak, "repeats": len(pairs)}))
    return max(ranked, key=lambda item: item[0])[1] if ranked else None


def select(home, comp, identity):
    """Only choose a combination from the latest matching sweep. Never mix workload types."""
    decision = comp.acceleration
    if (not decision or decision["strategy"] not in ("auto", "speed") or not decision["machine"]
            or not native_bf16(decision["machine"].get("capability"))
            or comp.cfg["runtime"]["low_vram"] or comp.cfg["resume"]["state"]):
        return
    inputs = measured_inputs(*(identity.get(k) for k in ("data", "hashes", "adapter_sources", "resume")))
    key = measured_key(comp.cfg)
    try:
        sweeps = []
        newest = None
        for report in _reports(home):
            if (key != report.get("key") or inputs != report.get("inputs")
                    or not _same_card(report.get("machine"), decision["machine"])):
                continue
            if newest and newest.get("multi_bucket") != report.get("multi_bucket"):
                continue
            rows = _usable(comp.cfg, decision, report)
            if not rows:
                continue
            newest = newest or report
            sweeps.append(rows)
            if len(sweeps) == _REPEATS:
                break
        if not newest:
            decision["reasons"].append("暂无匹配的本机测速记录，可在「训练加速」中测速。")
            return
        row = _winner(sweeps, decision["budget_mib"])
        if row is None:
            decision["reasons"].append("本机实测峰值超过当前显存余量，保留规则方案。")
            return
        decision.update(source="history", evidence={**row, "measured_at": newest["measured_at"],
                        "multi_bucket": bool(newest.get("multi_bucket")), "compared": len(sweeps[0])})
        decision["changes"].update(row["changes"])
        if row["id"] == "current":
            decision["reasons"].append("没有其他方案在预算内稳定胜出，保留基准组合。")
        elif sweeps[0][0]["peak_reserved_mib"] > decision["budget_mib"]:
            decision["reasons"].append("基准组合超出显存预算，采用预算内的实测组合。")
        else:
            decision["reasons"].append("采用预算内通过吞吐量和中位速度校验的实测组合。")
    except (OSError, ValueError, RecursionError):
        decision["reasons"].append("本机测速索引不可用，保留规则方案。")
