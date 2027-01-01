"""Local-only timing inside one disposable process, separate from durable training runs."""

import gc
import platform
import time
import uuid
from copy import deepcopy
from statistics import median

from . import __version__
from .data.samples import build_manifest
from .files import UserError, fingerprint, unchanged
from .run import Run
from .runtime import peak
from .tuning import MEASURE, WARMUP, candidates, dispatch_issue, probe_config, recommend, workload
from .validation import preflight


class ProbeRun(Run):
    """Ephemeral Runs have no journal, save or publication channel."""

    prefetched = 0

    def emit(self, kind, **values):
        if kind == "training":
            self.setup = values["setup_seconds"]
        elif kind == "acceleration":
            self.prefetched = values.get("prefetched_blocks", 0)
        elif kind == "kernel_dispatch":
            self.operators = values["operators"]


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
        # The CUDA driver API can be absent in CPU-only or alternate runtimes.
        try:
            import ctypes
            import sys

            lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
            version = ctypes.c_int()
            if lib.cuDriverGetVersion(ctypes.byref(version)) == 0:
                info["driver"] = version.value
        except (OSError, AttributeError):
            pass
    return info


def release(cuda):
    gc.collect()
    if cuda:
        import torch

        torch.cuda.empty_cache()


def _trial(run, notify):
    import torch

    from .core import train

    times = []
    examples = 0
    previous = 0

    def tick(step, count, device):
        nonlocal previous, examples
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        now = time.perf_counter()
        if step > WARMUP:
            times.append(now - previous)
            examples += count
        notify(step)
        previous = time.perf_counter()

    code = train(run, probe=tick)
    if code or len(times) != MEASURE or sum(times) <= 0:
        raise UserError("测速未完成全部更新")
    device = torch.device(run.cfg["runtime"]["device"])
    return {"it_per_sec": MEASURE / sum(times), "median_it_per_sec": 1 / median(times),
            "images_per_sec": examples / sum(times),
            "nvfp4_calls": run.operators.get("nvfp4_backward", {}).get("used", 0),
            "attention": run.operators.get("attention", {}).get("observed", {}),
            "prefetch": bool(run.prefetched or run.operators.get("weight_prefetch", {}).get("used")),
            "setup_seconds": run.setup, "seconds": sum(times), **peak(device)}


def measure(cfg, scratch, notify, *, fast=False, four_bit=False, known=()):
    """Verify all inputs offline, encode the same bucket once, then reset each model."""
    from .components.registry import REGISTRY
    from .models.inventory import LiveVerification

    notify("checking")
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
    options = candidates(cfg, fast=fast, four_bit=four_bit)
    samples, work = workload(checked, cfg)
    machine = hardware(cfg["runtime"]["device"])
    import torch

    cuda = machine["device"] == "cuda"
    if cuda and not torch.backends.cuda.is_flash_attention_available():
        for option in options:
            if option["changes"].get("attention_backend") == "flash":
                option["changes"]["attention_backend"] = (
                    "auto" if cfg["runtime"]["attention_backend"] == "efficient" else "efficient")
    signature = fingerprint(["timing-v1", machine, cfg, checked.parts, checked.manifest["digest"],
                             checked.adapter_sources, checked.resume_source, options, work])
    if signature in known:
        return signature, None
    from .cache import encode

    trial = probe_config(cfg, work)
    trial["output"].update(parent="", directory=str(scratch))
    # Rebuild encoder slots for the measured subset. Reusing a slot from the
    # full dataset can require unselected neighbors and poison a shared cache.
    conditions = {k: dict(v) for k, v in checked.manifest["conditions"].items() if k == "empty"}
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
    for i, choice in enumerate(options):
        def progress(step, index=i, name=choice["id"]):
            notify("testing", index=index, count=len(options), candidate=name, step=step,
                   steps=WARMUP + MEASURE, machine=machine, work=work, results=results)

        progress(0)
        unchanged(checked.parts)
        settings = deepcopy(trial)
        settings["runtime"].update(choice["changes"])
        try:
            stats = _trial(create(settings), progress)
            if reason := dispatch_issue(choice, stats, results[0] if results else None):
                stats["inactive"] = reason
        except torch.cuda.OutOfMemoryError:
            stats = {"error": "显存不足"}
        except (ValueError, RuntimeError, OSError) as exc:
            stats = {"error": str(exc)[:320] or "当前设备无法完成此方案"}
        results.append({**choice, **stats})
        release(cuda)
    unchanged(checked.parts)
    budget = cfg["runtime"]["vram_budget_gib"] if cuda and not cfg["runtime"]["low_vram"] else 0
    return signature, {"machine": machine, "work": work, "results": results, "budget_gib": budget,
                       "recommended": recommend(results, budget), "measured_at": int(time.time())}
