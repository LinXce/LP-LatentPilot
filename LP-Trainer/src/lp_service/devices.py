"""Read-only host monitoring. No CUDA context, subprocess, polling thread or worker dependency."""

import ctypes as ct
import os
import sys
import threading
import time
from pathlib import Path


class _Status(ct.Structure):
    _fields_ = [
        ("size", ct.c_uint32),
        ("load", ct.c_uint32),
        ("total", ct.c_uint64),
        ("available", ct.c_uint64),
        ("unused", ct.c_uint64 * 5),
    ]


def memory():
    try:
        if sys.platform == "win32":
            status = _Status()
            status.size = ct.sizeof(status)
            if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
                return None
            total, available = status.total, status.available
        elif sys.platform == "linux":
            values = {}
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                key, _, value = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = int(value.split()[0]) * 1024
            total, available = values["MemTotal"], values["MemAvailable"]
        else:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        if total > 0 and 0 <= available <= total:
            return {"total": total, "used": total - available}
    except (OSError, AttributeError, ValueError, IndexError, KeyError):
        pass
    return None


def load_nvml():
    try:
        if sys.platform == "win32":
            lib = ct.CDLL("nvml.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        elif sys.platform == "linux":
            lib = ct.CDLL("libnvidia-ml.so.1")
        else:
            return None
        if lib.nvmlInit_v2() == 0:
            return lib
    except (AttributeError, OSError):
        pass
    return None


def _read(lib, name, *args):
    try:
        return getattr(lib, name)(*args) == 0
    except (AttributeError, OSError):
        return False


def devices(lib):
    count = ct.c_uint()
    if not lib or not _read(lib, "nvmlDeviceGetCount_v2", ct.byref(count)):
        return
    for index in range(min(count.value, 64)):
        handle = ct.c_void_p()
        if not _read(lib, "nvmlDeviceGetHandleByIndex_v2", index, ct.byref(handle)):
            continue
        item = {"index": index}
        name = ct.create_string_buffer(256)
        if _read(lib, "nvmlDeviceGetName", handle, name, len(name)):
            item["name"] = name.value.decode("utf-8", "replace")
        # nvmlMemory_t (v1) is total/free/used bytes. Drivers may omit
        # individual counters under WDDM or on unsupported mobile GPUs.
        info = (ct.c_uint64 * 3)()
        if _read(lib, "nvmlDeviceGetMemoryInfo", handle, ct.byref(info)) and 0 < info[0] < 2**63:
            if info[2] <= info[0]:
                item["memory"] = {"total": info[0], "used": info[2]}
        util = (ct.c_uint * 2)()
        if _read(lib, "nvmlDeviceGetUtilizationRates", handle, ct.byref(util)) and util[0] <= 100:
            item["utilization"] = util[0]
        value = ct.c_uint()
        if _read(lib, "nvmlDeviceGetPowerUsage", handle, ct.byref(value)):
            item["watts"] = round(value.value / 1000, 1)
        if _read(lib, "nvmlDeviceGetTemperature", handle, 0, ct.byref(value)):
            item["temperature"] = value.value
        yield item


class Monitor:
    def __init__(self):
        self.lock = threading.Lock()
        self.last = None
        self.expires = 0
        self.loaded = False
        self.lib = None

    def sample(self):
        with self.lock:
            if self.last is None or time.monotonic() >= self.expires:
                if not self.loaded:
                    self.lib = load_nvml()
                    self.loaded = True
                self.last = {"memory": memory(), "gpus": list(devices(self.lib))}
                self.expires = time.monotonic() + 2
            return self.last

    def close(self):
        with self.lock:
            if self.lib:
                _read(self.lib, "nvmlShutdown")
            self.lib = self.last = None
            self.loaded = False
