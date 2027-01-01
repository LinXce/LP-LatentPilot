"""Device selection and structured output. Pure configuration stays torch-free."""

import json
import os
import sys
import time
from collections import deque
from contextlib import contextmanager

from .data.encoding_plan import vae_device
from .files import UserError


def configure():
    # Must be set before CUDA initializes, including when reloading a checkpoint.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONUTF8="1",
                      PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def offline():
    """All actual model execution is local, including library internals."""
    configure()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def event_record(run_id, kind, **fields):
    line = {"v": 1, "event": kind, "run_id": run_id, **fields}
    return json.dumps(line, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def event(run_id, kind, **fields):
    record = event_record(run_id, kind, **fields)
    # A detached log reader must not interrupt a live optimizer or prevent
    # the run journal and final checkpoint from reaching disk.
    if sys.stdout is not None:
        try:
            print("[LP_EVENT] " + record, flush=True)
        except (OSError, ValueError):
            pass
    return record


def select_device(cfg, *, image_encoding=False):
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    runtime = cfg["runtime"]
    device = torch.device(vae_device(runtime) if image_encoding else runtime["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise UserError("没有可用的 CUDA 设备，请检查驱动和 PyTorch 安装")
        args = cfg["training"]
        if "bf16" in (args["precision"], args.get("adapter_precision")) and not torch.cuda.is_bf16_supported():
            raise UserError("当前 CUDA 设备不支持 BF16")
        torch.cuda.reset_peak_memory_stats(device)
    return device


@contextmanager
def training_math(accelerated, attention=None):
    """Only loosen kernel selection for one opted-in optimizer update."""
    if not accelerated:
        yield
        return
    import torch
    from torch.nn.attention import sdpa_kernel

    from .kernels.attention import Attention

    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        # Prefer fused kernels when the device and input support them. Mixed
        # caption lengths and unsupported shapes can still use native SDPA.
        with attention.select() if attention else sdpa_kernel(Attention().priority(), set_priority=True):
            yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _working_set():
    """Peak resident process memory. A missing OS counter must not abort a save."""
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes

        class Counters(ct.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak", ct.c_size_t), ("others", ct.c_size_t * 7)]

        result = Counters()
        result.size = ct.sizeof(result)
        # -1 is the pseudo-handle for this process and requires no handle cleanup.
        query = ct.WinDLL("kernel32").K32GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ct.POINTER(Counters), wintypes.DWORD)
        query.restype = wintypes.BOOL
        if query(wintypes.HANDLE(-1), ct.byref(result), result.size):
            return result.peak
    elif sys.platform.startswith(("linux", "darwin")):
        import resource

        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return raw if sys.platform == "darwin" else raw * 1024
    return None


def peak(device):
    report = {}
    try:
        rss = _working_set()
        if rss:
            report["peak_process_mib"] = round(rss / 2**20, 2)
    except (OSError, AttributeError, ImportError):
        pass
    if device is not None and device.type == "cuda":
        import torch

        report.update(peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
                      peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20, 2))
    return report


class Meter:
    """Count optimizer updates and real examples, including incomplete final batches."""

    def __init__(self):
        self.history = deque(maxlen=20)
        self.elapsed = 0.
        self.examples = 0
        self.loss_count = 0
        self.loss_sum = 0.

    @property
    def average_loss(self):
        return self.loss_sum / self.loss_count if self.loss_count else None

    def update(self, start, remaining, examples=1, *, loss=None):
        # Exclude startup, periodic export and checkpoint I/O.
        # perf_counter avoids coarse Windows monotonic ticks for short steps.
        elapsed = time.perf_counter() - start
        self.elapsed += elapsed
        self.examples += examples
        if loss is not None:
            self.loss_count += 1
            self.loss_sum += loss
        self.history.append((elapsed, examples))
        seconds = max(sum(t for t, _ in self.history), 1e-9)
        speed = len(self.history) / seconds
        result = {"it_per_sec": round(speed, 8), "eta_seconds": round(remaining / speed, 2),
                  "images_per_sec": round(sum(n for _, n in self.history) / seconds, 8),
                  "update_seconds": round(elapsed, 6), "total_update_seconds": round(self.elapsed, 6)}
        if loss is not None:
            result["average_loss"] = self.average_loss
        return result
