"""Compare completed local training runs, with cold updates and I/O reported separately."""

import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(folder: Path, warmup=1):
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    count = result["updated"]
    elapsed = result["update_seconds"]
    if count < 1 or elapsed <= 0 or result["seconds"] <= 0 or warmup < 0:
        raise ValueError("需要已记录更新耗时的训练结果，预热步数须非负")
    start = result["step"] - count
    times, epochs = [], {}
    training = {}
    kernels, memory = {}, {}
    examples = 0
    with (folder / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["run_id"] != result["run_id"]:
                raise ValueError("混有其他任务的事件")
            if event["event"] == "training":
                training = event
            if event["event"] == "low_vram":
                memory = {k: event[k] for k in ("projections", "pinned_bytes", "pin_checkpoints", "scale_bytes",
                                                 "conditioning_host_bytes", "checkpoint_host_bytes",
                                                 "gradient_host_bytes", "optimizer_host_bytes") if k in event}
            if event["event"] in ("lora_up", "int8_kernels", "norm_rope", "moss_ffn", "nvfp4_backward", "acceleration"):
                kernels[event["event"]] = {k: event[k] for k in (
                    "projections", "ranks", "vector_decode", "vector_gradient", "convrot_projections",
                    "convrot_impl", "head_width", "cached_gates", "split_down", "retention_bytes",
                    "retained_projections", "retained_blocks", "prefetched_blocks"
                ) if k in event}
            if event["event"] in ("kernel_plan", "kernel_profile", "kernel_dispatch"):
                kernels[event["event"]] = {k: event[k] for k in (
                    "candidates", "updates", "clock", "skipped", "truncated", "mean_ms", "operators",
                    "overlapped_ema_steps"
                ) if k in event}
            if event["event"] == "ffn_summary":
                kernels["ffn_summary"] = {k: event[k] for k in ("rows", "blocks")}
            if event["event"] == "lora_up_summary":
                kernels["lora_up_summary"] = {k: event[k] for k in ("decisions", "fused_calls", "fallback_calls")}
            if event["event"] != "progress":
                continue
            if event["step"] != start + len(times) + 1:
                raise ValueError("进度记录缺步、重复或起点不一致")
            seconds = event["update_seconds"]
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("进度记录中的更新耗时无效")
            times.append(seconds)
            examples += event["examples"]
            group = epochs.setdefault(event["epoch"], [0, 0.0])
            group[0] += 1
            group[1] += seconds
    if len(times) != count or examples != result["trained_examples"]:
        raise ValueError("进度记录与结果中的更新数或样本数不一致")
    if not math.isclose(sum(times), elapsed, abs_tol=0.001 + count * 0.0000005):
        raise ValueError("进度记录与结果中的更新耗时不一致")

    batches = result.get("microbatch_counts")
    if batches is not None:
        if (not isinstance(batches, list)
                or not all(isinstance(row, dict) and all(type(row.get(k)) is int and row[k] > 0
                                                        for k in ("size", "batches")) for row in batches)
                or len({row["size"] for row in batches}) != len(batches)
                or sum(row["batches"] for row in batches) < count
                or sum(row["batches"] * row["size"] for row in batches) != examples):
            raise ValueError("微批统计与本次更新的实际样本数不一致")
    validation_seconds = result.get("validation_seconds", 0.)
    if (type(validation_seconds) not in (int, float) or not math.isfinite(validation_seconds)
            or validation_seconds < 0 or validation_seconds > result["seconds"] + .001):
        raise ValueError("验证耗时无效")

    def rate(n, seconds):
        return round(n / seconds, 5) if seconds > 0 else None

    steady = times[warmup:]
    mode = training.get("slider_mode", "off")
    unit = {"text": "noise", "paired": "pair", "off": "image"}[mode]
    return {
        "run": folder.name, "status": result["status"],
        "mode": training.get("compute_mode", "deterministic"),
        "kernel_mode": training.get("kernel_mode"), "kernels": kernels,
        "low_vram": bool(memory), "host_buffers": memory, "peak_process_mib": result.get("peak_process_mib"),
        "offloaded": training.get("offloaded"), "trainable": training.get("trainable"),
        "start_step": start, "updates": count, "examples": examples,
        "update_seconds": elapsed, "update_it_s": rate(count, elapsed),
        "example_unit": unit, "examples_s": rate(examples, elapsed),
        "images_s": None if mode == "text" else rate((2 if mode == "paired" else 1) * examples, elapsed),
        "first_seconds": times[0], "warmup_excluded": min(count, warmup),
        "steady_it_s": rate(len(steady), sum(steady)),
        "steady_median_seconds": statistics.median(steady) if steady else None,
        "epoch_it_s": {k: rate(n, s) for k, (n, s) in epochs.items()},
        "train_stage_seconds": result["seconds"], "train_stage_it_s": rate(count, result["seconds"]),
        "microbatch_counts": batches, "validation_seconds": validation_seconds,
        "setup_seconds": result["setup_seconds"], "save_seconds": result["save_seconds"],
        "preview_seconds": result["preview_seconds"], "peak_allocated_mib": result.get("peak_allocated_mib"),
        "peak_reserved_mib": result.get("peak_reserved_mib"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="directories containing result.json and events.jsonl")
    parser.add_argument("--warmup", type=int, default=1, help="only excluded from steady-state metrics")
    args = parser.parse_args()
    try:
        reports = [summarize(folder, args.warmup) for folder in args.runs]
        print(json.dumps(reports, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
