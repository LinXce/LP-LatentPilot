"""Local-only timing inside one disposable process, separate from durable training runs."""

import gc
import platform
import time
import uuid
from copy import deepcopy
from statistics import median

from . import __version__, batch_search
from .data.samples import build_manifest
from .files import UserError, fingerprint, unchanged
from .identity import actual_hashes, input_identity, measured_inputs
from .kernels.stats import dispatch_metrics, initial_metrics
from .run import Run
from .runtime import peak
from .tuning import (
    MEASURE,
    WARMUP,
    candidates,
    dispatch_issue,
    probe_batches,
    probe_config,
    recommend,
    refinement,
    workload,
)
from .validation import preflight


class ProbeRun(Run):
    """Ephemeral Runs have no journal, save or publication channel."""

    prefetched = gates = retained = 0

    @staticmethod
    def profile_warmup(completed):
        return completed % (WARMUP + MEASURE) < WARMUP

    def emit(self, kind, **values):
        if kind == "training":
            self.setup = values["setup_seconds"]
        elif kind == "memory_plan":
            self.retained = values.get("retention_bytes", 0)
            self.prefetch_host_bytes = values.get("prefetch_host_bytes")
        elif kind == "acceleration":
            self.initial = initial_metrics(values, getattr(self, "prefetch_host_bytes", None))
            self.prefetched = values.get("prefetched_blocks", 0)
            self.gates = values.get("cached_gates", 0)
            self.retained = values.get("retention_bytes", self.retained)
        elif kind == "kernel_dispatch":
            self.operators = values["operators"]
        elif kind == "kernel_profile":
            self.timeline = values


def hardware(device):
    import torch

    info = {"torch": str(torch.__version__), "engine": __version__, "device": device,
            "name": platform.processor() or "CPU", "threads": torch.get_num_threads()}
    if device == "cuda":
        if not torch.cuda.is_available():
            raise UserError("没有可用的 CUDA 设备，请检查本机驱动和 PyTorch")
        props = torch.cuda.get_device_properties(0)
        info.update(name=props.name, capability=[props.major, props.minor],
                    free_gib=torch.cuda.mem_get_info(0)[0] // 2**30,
                    total_mib=props.total_memory // 2**20, cuda=torch.version.cuda)
        from .kernels.hardware import cuda_driver_version

        if version := cuda_driver_version():
            info["driver"] = version
    return info


def release(cuda):
    gc.collect()
    if cuda:
        import torch

        # Between trials only. Finish outstanding H2D transfers and establish
        # the current CUDA context even when the trial allocated only pinned
        # host buffers. A context-free host trim can otherwise be a no-op.
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # Every candidate re-plans pinned prefetch from current free RAM. A
        # previous model may have returned GiBs to the host caching allocator,
        # which still look occupied to the OS. Trim only between trials.
        trim = getattr(getattr(torch, "accelerator", None), "empty_host_cache", None)
        if trim is None:
            trim = getattr(torch._C, "_host_emptyCache", None)
        if callable(trim):
            trim()


def summarize(work, windows):
    """Weight update times, never rates. A slower bucket consumes more wall time."""
    results = []
    for segment, times in zip(work["segments"], windows, strict=True):
        if len(times) != MEASURE or min(times) <= 0:
            raise UserError("测速未完成全部更新")
        examples = segment["batch"] * work["accumulation"]
        results.append({**segment, "it_per_sec": MEASURE / sum(times), "seconds": sum(times),
                        "median_it_per_sec": 1 / median(times), "images_per_sec": examples * MEASURE / sum(times),
                        "min_ms": min(times) * 1000, "max_ms": max(times) * 1000})
    weights = [r["batches"] / work["covered_batches"] for r in results]
    elapsed = sum(w / r["it_per_sec"] for w, r in zip(weights, results, strict=True))
    typical = sum(w / r["median_it_per_sec"] for w, r in zip(weights, results, strict=True))
    images = sum(w * r["batch"] * work["accumulation"] for w, r in zip(weights, results, strict=True))
    return {"it_per_sec": 1 / elapsed, "median_it_per_sec": 1 / typical, "images_per_sec": images / elapsed,
            "seconds": sum(r["seconds"] for r in results), "segments": results}


def _trial(run, notify, work):
    import torch

    from .core import train

    windows = [[] for _ in work["segments"]]
    previous = 0

    def tick(step, count, device):
        nonlocal previous
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        now = time.perf_counter()
        index, offset = divmod(step - 1, WARMUP + MEASURE)
        if count != work["segments"][index]["batch"] * work["accumulation"]:
            raise UserError("测速样本数与分桶计划不符")
        if offset >= WARMUP:
            windows[index].append(now - previous)
        notify(step)
        previous = time.perf_counter()

    if train(run, probe=tick, probe_batches=list(probe_batches(work))):
        raise UserError("测速未完成全部更新")
    device = torch.device(run.cfg["runtime"]["device"])
    execution = {**getattr(run, "initial", {}), **dispatch_metrics(run.operators)}
    return {**summarize(work, windows), **({"execution": execution} if execution else {}),
            **({"timeline": run.timeline} if hasattr(run, "timeline") else {}),
            "activation_mib": round(run.retained / 2**20, 2), "gates": run.gates,
            "muon_compact_calls": run.operators.get("muon_update", {}).get("compact_calls", 0),
            "nvfp4_calls": run.operators.get("nvfp4_backward", {}).get("used", 0),
            "attention": run.operators.get("attention", {}).get("observed", {}),
            "prefetch": bool(run.prefetched or run.operators.get("weight_prefetch", {}).get("used")),
            "setup_seconds": run.setup, **peak(device)}


def measure(cfg, scratch, notify, *, fast=False, four_bit=False, multi_bucket=False, optimize=False, known=(),
            effective_batch=None, goal="balanced", profile=False):
    """Verify all inputs offline, encode representative batches once, then reset each model."""
    from .components.registry import REGISTRY
    from .models.inventory import LiveVerification

    notify("checking")
    if effective_batch is not None:
        batch_search.request(effective_batch, goal, cfg["runtime"]["device"])
        if fast or four_bit or optimize:
            raise UserError("自动批次需要固定计算模式和算子，请单独测速")
    if cfg["resume"]["state"]:
        raise UserError("完整续训需沿用原设置，请在不连接续训保存点的工作流中测速")
    selected = REGISTRY.resolve(cfg)
    plan = selected.model.plan(cfg["model"])
    if plan.missing:
        raise UserError("本机测速不会下载模型，请先补齐本地文件。缺少 " + "、".join(list(plan.missing)[:4]))

    def event(kind, **data):
        if kind in ("model_reading", "model_verified"):
            notify("checking", read=data.get("bytes"), total=data.get("total"))

    checked = preflight(cfg, verify_files=True, acquire=False, token_report=True,
                        model_plan=plan, emit=LiveVerification(event))
    if effective_batch is None:
        options = candidates(cfg, fast=fast, four_bit=four_bit, optimize=optimize)
        samples, work = workload(checked, cfg, multi_bucket=multi_bucket)
    else:
        samples, work, options = batch_search.search(checked, cfg, effective_batch, goal, multi_bucket)
    work["profile"] = profile
    machine = hardware(cfg["runtime"]["device"])
    import torch

    cuda = machine["device"] == "cuda"
    if cuda and optimize:
        from .tuning_moss import applicable
        options = [o for o in options if applicable(cfg, o["changes"], checked.parts.get("transformer"),
                                                   machine.get("capability"), work["segments"])]
    if cuda and any(opt["changes"].get("moss_flash_varlen") for opt in options):
        from .kernels.flash_varlen import providers

        if not any(providers(torch.device("cuda"))) or not any(2 <= s["batch"] <= 8 for s in work["segments"]):
            options = [opt for opt in options if not opt["changes"].get("moss_flash_varlen")]
    if cuda and not torch.backends.cuda.is_flash_attention_available():
        for option in options:
            if option["changes"].get("attention_backend") == "flash":
                option["changes"]["attention_backend"] = (
                    "auto" if cfg["runtime"]["attention_backend"] == "efficient" else "efficient")
    # A change in how the results are ranked does not invalidate a timed window.
    from .kernels.hardware import flash_environment

    signature = fingerprint(["timing-v7", optimize, machine, flash_environment(cfg), cfg, checked.parts,
                             checked.manifest["digest"],
                             checked.adapter_sources, checked.resume_source, options,
                             {k: v for k, v in work.items() if k != "goal"}])
    if signature in known:
        return signature, None
    from .cache import encode

    trial = probe_config(cfg, work)
    trial["runtime"]["kernel_profile"] = profile
    trial["output"].update(parent="", directory=str(scratch))
    # Rebuild encoder slots for the measured subset. Reusing a slot from the
    # full dataset can require unselected neighbors and poison a shared cache.
    # A text slider needs both frozen teacher directions even with previews off.
    # Keep only training conditions and rebuild their encoder slots for this probe.
    conditions = {k: dict(v) for k, v in checked.manifest["conditions"].items()
                  if k == "empty" or k.startswith("slider_")}
    manifest = build_manifest(trial, checked.parts, samples, scanned_tags=checked.manifest["tag_csv"],
                              conditions=conditions)
    run_id = uuid.uuid4().hex

    def create(settings):
        return ProbeRun(scratch, run_id, settings, checked.parts, manifest, scratch / "control",
                        adapter_sources=checked.adapter_sources, resume_source=checked.resume_source)

    for kind in ("latents", "text"):
        notify(kind, machine=machine, work=work)
        unchanged(checked.parts)
        if encode(create(trial), kind):
            raise UserError("未能完成测速编码")
        release(cuda)

    results = []
    budget = cfg["runtime"]["vram_budget_gib"] if cuda and not cfg["runtime"]["low_vram"] else 0
    original_count = len(options)
    i = 0
    while i < len(options):
        choice = options[i]

        def progress(step, index=i, name=choice["id"]):
            notify("testing", index=index, count=len(options), candidate=name, step=step,
                   optimizing=optimize and index >= original_count,
                   steps=trial["training"]["max_steps"], machine=machine, work=work, results=results)

        progress(0)
        unchanged(checked.parts)
        settings = deepcopy(trial)
        settings["runtime"].update(choice["changes"])
        settings["training"].update(choice.get("training", {}))
        try:
            stats = _trial(create(settings), progress, batch_search.workload(work, choice))
            if reason := dispatch_issue(choice, stats, results[0] if results else None):
                stats["inactive"] = reason
        except torch.cuda.OutOfMemoryError:
            stats = {"error": "显存不足"}
        except (ValueError, RuntimeError, OSError) as exc:
            stats = {"error": str(exc)[:320] or "当前设备无法完成此方案"}
        results.append({**choice, **stats})
        release(cuda)
        i += 1
        if optimize and i == original_count:
            options.extend(refinement(cfg, results, budget))
    unchanged(checked.parts)
    inputs = measured_inputs(input_identity(checked.samples, checked.manifest["tag_csv"]),
                             actual_hashes(checked.parts), checked.adapter_sources, checked.resume_source)
    report = {"machine": machine, "work": work, "results": results, "budget_gib": budget,
              "inputs": inputs, "optimized": optimize, "extra_candidates": len(options) - original_count,
              "measured_at": int(time.time())}
    if effective_batch is not None:
        return signature, batch_search.rate_report(report, goal)
    return signature, {**report, "recommended": recommend(results, budget)}
