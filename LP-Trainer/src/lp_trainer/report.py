"""Inspect a task without starting a worker, writing files, or resolving model paths."""

import json
import math
import re
from pathlib import Path

from PIL import Image
from safetensors import SafetensorError, safe_open

from .artifacts import Archive, inspect_only
from .control import live_record
from .files import UserError, plain_path, read_json, sha256
from .kernels.stats import dispatch_metrics, initial_metrics
from .phase_memory import FIELDS as MEMORY_FIELDS
from .phase_memory import encoding_peaks
from .plan import cursor, exports_ema, save_due

_INVALID = (OSError, ValueError, KeyError, TypeError, SafetensorError, Image.DecompressionBombError)
_STATISTICS = ("offloaded", "trained_examples", "seconds", "setup_seconds", "update_seconds", "save_seconds", "average_loss",
               "validation_loss", "validation_step", "validation_examples", "best_validation_loss",
               "best_validation_step", "validation_seconds", "preview_seconds", "sample_errors", "cache_reads", "ram_cache_hits",
               "ram_cache_peak_bytes", "ram_cache_limit_bytes", "cache_requests", "cache_evictions",
               "prefetched", "prefetch_hits", "prefetch_joined", "prefetch_limited", "peak_allocated_mib", "peak_reserved_mib", "peak_process_mib",
               "profile_updates", "profile_cuda", "profile_prepare_ms", "profile_data_ms", "profile_forward_ms",
               "profile_backward_ms", "profile_clip_ms", "profile_optimizer_ms", "profile_paged_update_ms",
               "profile_ema_ms", "profile_finish_ms", "profile_truncated", "disk_guard",
               "activation_reductions", "activation_restores", "activation_final_level",
               "checkpoint_total_blocks", "checkpoint_blocks", "checkpoint_attention_blocks",
               "adaptive_checks", "adaptive_pressure_checks", "adaptive_predicted_checks",
               "adaptive_matched_pairs", "adaptive_initial_images_per_sec", "adaptive_reduced_images_per_sec",
               "adaptive_min_throughput_pct", "adaptive_prefer_reduced",
               "adaptive_min_free_mib", "adaptive_budget_mib", "residency_moves", "residency_peak_host_blocks",
               "zero_grad_streak", "unchanged_streak", "update_checks", "update_changes")


def _journal(run, warnings, *, live):
    path = plain_path(run.directory / "events.jsonl")
    last = {"artifacts": set()}
    prefetch_host_bytes = None
    invalid = 0
    if not path.is_file():
        warnings.append("缺少事件日志，已按现有文件判断状态")
        return last
    with path.open("rb") as stream:
        if live and path.stat().st_size > 2**20:
            stream.seek(-2**20, 2)
            stream.readline()
        for line in stream:
            try:
                item = json.loads(line)
            except (ValueError, RecursionError):
                invalid += 1
                continue
            if not isinstance(item, dict) or item.get("run_id") != run.run_id:
                invalid += 1
                continue
            kind = item.get("event")
            if kind == "memory_plan":
                prefetch_host_bytes = item.get("prefetch_host_bytes")
            elif kind == "acceleration":
                last["initial"] = initial_metrics(item, prefetch_host_bytes)
            elif kind == "kernel_dispatch":
                last["dispatch"] = dispatch_metrics(item.get("operators"))
            elif kind == "stage":
                last.update(encoding_peaks(item))
            if kind in ("checkpoint", "export", "sample") and isinstance(item.get("path"), str):
                last["artifacts"].add(item["path"])
            if kind in ("progress", "stage", "training", "stopped", "completed", "error"):
                last["event"] = kind
            elif kind == "worker_exit" and item.get("exit_code"):
                last["event"] = "error"
            if kind == "progress" and type(item.get("step")) is int and 0 < item["step"] <= run.target:
                last["step"] = max(last.get("step", 0), item["step"])
    if invalid:
        warnings.append(f"已忽略 {invalid} 条不完整或归属不符的事件")
    return last


def _export(run, path, layout):
    path = plain_path(path)
    meta = read_json(plain_path(path.with_suffix(".json")))
    step = meta["step"]
    ema = meta.get("ema", False)
    if (type(step) is not int or not 0 < step <= run.target or type(ema) is not bool
            or meta["run_id"] != run.run_id or meta["path"] != path.name
            or meta["final"] is not (step == run.target) or meta["sha256"] != sha256(path)):
        raise UserError("导出记录、文件或摘要不符")
    with safe_open(path, framework="numpy") as tensors:
        head = tensors.metadata() or {}
        if (not tensors.keys() or head.get("run_id") != run.run_id or head.get("step") != str(step)
                or head.get("ema", "false") != str(ema).lower()
                or head.get("final") != str(meta["final"]).lower()
                or head.get("network_type") != run.ids["adapter"]):
            raise UserError("权重内部的记录与任务或步数不符")
        for field in ("base_model", "adapter"):
            if field in run.identity and (meta.get(field) != run.identity[field]
                                          or head.get(field) != run.identity[field]):
                raise UserError(f"导出组件不匹配 {field}")
    if layout is not None:
        adapter = run.selection.adapter
        adapter.check_source(path, run.selection.model)
        adapter.check_layout(run.config[adapter.id], layout, path)
    return {"step": step, "ema": ema, "final": step == run.target,
            "path": path.relative_to(run.directory).as_posix()}


def _picture(run, path):
    match = re.fullmatch(r"step_([0-9]+)-([0-9]+)-seed_([0-9]+)\.png", path.name)
    if not match:
        raise UserError("预览文件名无效")
    step, index, seed = map(int, match.groups())
    with Image.open(plain_path(path)) as image:
        meta = json.loads(image.info["lp_trainer"])
        if (not isinstance(meta, dict) or meta.get("run_id") != run.run_id
                or meta.get("step") != step or meta.get("seed") != seed or step > run.target
                or image.format != "PNG" or image.size != (meta.get("width", image.width),
                                                           meta.get("height", image.height))):
            raise UserError("预览图的运行编号、步数、种子或尺寸不符")
        image.verify()
    return {"step": step, "index": index - 1, "path": path.relative_to(run.directory).as_posix()}


def _retirements(run, checkpoints, report):
    """Only honor receipts backed by a chain ending at an intact, newer automatic state."""
    if not run.config["training"].get("checkpoint_keep"):
        return set()
    root = plain_path(run.directory / "checkpoints")
    retired = set()
    automatic = {c["step"] for c in report["checkpoints"] if c.get("purpose") in ("scheduled", "timer")}
    for receipt in sorted(plain_path(root / ".retired").glob("*.json"), reverse=True):
        try:
            record = read_json(plain_path(receipt))
            step, successor = record["step"], record["successor"]
            if (record["run_id"] != run.run_id or type(step) is not int or type(successor) is not int
                    or not 0 < step < successor < run.target or receipt.name != f"{step:08d}.json"):
                raise UserError("自动清理记录与任务不符")
            if step in checkpoints:
                continue
            if successor not in automatic and successor not in retired:
                raise UserError("自动清理后缺少已核验的替代检查点")
            retired.add(step)
        except _INVALID as exc:
            report["issues"].append(f"自动清理记录 {receipt.name}，{exc}")
    if any(root.glob(".retiring-*")):
        report["warnings"].append("自动清理未完成，已隔离旧检查点残留")
    return retired


def _scan(run, report):
    def problem(path, exc):
        report["issues"].append(f"{path.name}，{exc}")

    args = run.config["training"]
    with_ema = exports_ema(run.config)
    timed = set()

    def expected(step):
        epoch, offset = cursor(step, run.batches, args.get("gradient_accumulation_steps", 1), run.data_stages)
        scheduled = save_due(args, step, epoch, not offset, run.target)
        if step in timed:
            return scheduled[0], True
        # Other unscheduled saves commit a state and its matching weights.
        return scheduled if any(scheduled) else (True, True)

    outputs = set()
    checkpoints = set()
    for path in sorted(plain_path(run.directory / "checkpoints").glob("step_*")):
        if path.name.endswith(".partial"):
            report["warnings"].append(f"未提交的保存点已排除 {path.name}")
            continue
        try:
            state = run.checkpoint(path)
            step = state["step"]
            entry = {"step": step, "epoch": state["epoch"], "offset": state["offset"],
                     "inspect_only": inspect_only(state), "path": path.relative_to(run.directory).as_posix()}
            purpose = state.get("purpose")
            if purpose in ("scheduled", "timer", "manual", "validation", "stop", "disk", "final"):
                entry["purpose"] = purpose
            if purpose == "timer" and args.get("checkpoint_minutes", 0):
                timed.add(step)
            checkpoints.add(step)
            report["checkpoints"].append(entry)
        except _INVALID as exc:
            problem(path, exc)
    retired = _retirements(run, checkpoints, report)
    layout = None
    if "contract" in run.identity:
        layout = run.selection.layout(run.config, run.info["components"])
    folder = plain_path(run.directory / "exports")
    files = set(folder.glob("*.safetensors"))
    for path in sorted(files | {p.with_suffix(".safetensors") for p in folder.glob("*.json")}):
        try:
            export = _export(run, path, layout)
            key = export["step"], export["ema"]
            if key[1] and not with_ema:
                raise UserError("任务未启用 EMA 权重导出")
            if key in outputs or (expected(key[0])[1] and key[0] not in checkpoints and key[0] not in retired):
                raise UserError("权重重复或缺少对应的完整保存点")
            outputs.add(key)
            report["exports"].append(export)
        except _INVALID as exc:
            problem(path, exc)
    for step in checkpoints | {s for s, _ in outputs}:
        if not expected(step)[0] and (step, False) not in outputs and (step, True) not in outputs:
            continue
        if (step, False) not in outputs or (with_ema and (step, True) not in outputs):
            report["issues"].append(f"第 {step} 步缺少完整导出" + ("，可从该保存点用 export 在新目录恢复" if step in checkpoints else ""))
    for path in sorted(plain_path(run.directory / "samples").glob("*.png")):
        try:
            report["samples"].append(_picture(run, path))
        except _INVALID as exc:
            problem(path, exc)
    return checkpoints, retired


def _outcome(run, report, last, checkpoints):
    path = plain_path(run.directory / "result.json")
    started = plain_path(run.directory / "training.started")
    if path.is_file():
        result = read_json(path)
        status, step = result["status"], result["step"]
        final_state = status != "completed" or run.config["training"].get("checkpoint_at_end", True)
        if (result["run_id"] != run.run_id or status not in ("stopped", "completed")
                or type(result.get("saved")) is not bool
                or type(step) is not int or not 0 <= step <= run.target or not started.is_file()
                or (status == "completed" and step != run.target)
                or (result["saved"] and step not in checkpoints)):
            raise UserError("结果中的身份、状态或步数与保存点不符")
        start = read_json(started)
        initial = start["start_step"]
        if (start["run_id"] != run.run_id or start["total_steps"] != run.target
                or type(initial) is not int or not 0 <= initial <= step
                or type(result.get("updated", 0)) is not int
                or result.get("updated", step - initial) != step - initial
                or result["saved"] != (step > initial and final_state)
                or any(record.get(k, v) != v for record in (start, result) for k, v in run.ids.items())):
            raise UserError("开始记录与结果不符")
        if step > initial and not any(e["step"] == step and not e["ema"] for e in report["exports"]):
            raise UserError("任务结束时缺少已验证的微调权重")
        if "exports" in result:
            outputs = result["exports"]
            expected = {item["path"] for item in report["exports"] if item["step"] == step}
            if (not isinstance(outputs, list)
                    or not all(isinstance(p, str) for p in outputs)
                    or len(outputs) != len(expected) or set(outputs) != expected):
                raise UserError("结果中的导出清单与已验证的权重不符")
        measured = {k: result[k] for k in (*_STATISTICS, *MEMORY_FIELDS)
                    if type(result.get(k)) in (int, float) and math.isfinite(result[k])}
        measured.update({k: last[k] for k in MEMORY_FIELDS if k in last})
        measured.update(last.get("initial", {}))
        measured.update(last.get("dispatch", {}))
        report.update(status=status, step=step, metrics={**measured, "updated": step - initial})
    elif last.get("event") in ("error", "stopped"):
        report["status"] = "failed" if last["event"] == "error" else "stopped"
    elif started.exists() or checkpoints:
        report["status"] = "interrupted"
        report["warnings"].append("未写入训练结果，请以已验证的保存点为准")
    else:
        report["status"] = "prepared"


def resume_candidate(checkpoints, target):
    usable = (c for c in checkpoints if not c.get("inspect_only") and c["step"] < target)
    latest = max(usable, key=lambda c: c["step"], default=None)
    return latest["path"] if latest else None


def summarize_run(directory: Path):
    run = Archive.open(directory)
    issues, warnings = [], []
    live = live_record(run.directory, run.run_id) or live_record(run.directory, run.run_id, sequence=True)
    last = _journal(run, warnings, live=bool(live))
    report = {"run_id": run.run_id, **run.ids, "step": last.get("step", 0), "total_steps": run.target,
              "checkpoints": [], "exports": [], "samples": [], "resume_candidate": None,
              "issues": issues, "warnings": warnings, "artifacts_checked": False}
    if live:
        # Do not hash large files, or diagnose partial writes, during training.
        report.update(status="running", integrity="pending", stage=live["stage"], pid=live["pid"])
        return report
    checkpoints, retired = _scan(run, report)
    if retired:
        report["retired_count"] = len(retired)
        last["artifacts"].difference_update(f"checkpoints/step_{step:08d}" for step in retired)
    report["artifacts_checked"] = True
    found = {item["path"] for group in ("checkpoints", "exports", "samples") for item in report[group]}
    for missing in sorted(last["artifacts"] - found):
        issues.append(f"事件中的产物缺失或无效 {missing}")
    try:
        _outcome(run, report, last, checkpoints)
    except _INVALID as exc:
        issues.append(f"result.json，{exc}")
        report["status"] = "inconsistent"
    report["integrity"] = "failed" if issues else "verified"
    if issues and report["status"] == "completed":
        report.update(recorded_status="completed", status="inconsistent")
    if report["status"] != "completed":
        report["resume_candidate"] = resume_candidate(report["checkpoints"], run.target)
    return report
