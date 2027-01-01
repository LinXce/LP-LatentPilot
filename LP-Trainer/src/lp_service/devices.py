"""Read-only host monitoring. No CUDA context, subprocess, polling thread or worker dependency."""

import ctypes as ct
import os
import sys
import threading
import time
from importlib import metadata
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


class _PciInfo(ct.Structure):
    """nvmlPciInfo_t for nvmlDeviceGetPciInfo_v3 on Windows and Linux."""
    _fields_ = [("legacy", ct.c_char * 16), ("domain", ct.c_uint), ("bus", ct.c_uint),
                ("device", ct.c_uint), ("identifier", ct.c_uint), ("subsystem", ct.c_uint),
                ("address", ct.c_char * 32)]


def _partitioned(lib, handle):
    current, pending = ct.c_uint(), ct.c_uint()
    return _read(lib, "nvmlDeviceGetMigMode", handle, ct.byref(current), ct.byref(pending)) and current.value


def _visible_handle(lib, first, count):
    """Resolve only unambiguous masks. CUDA's default performance order is not NVML order."""
    if not 0 < count <= 64:
        return None
    uuid = first.startswith("GPU-") and len(first) > 4
    if uuid:
        selected = ct.c_void_p()
        if _read(lib, "nvmlDeviceGetHandleByUUID", first.encode(), ct.byref(selected)):
            return selected
    elif (not first.isascii() or not first.isdecimal() or len(first) > 2 or int(first) >= count
          or (count > 1 and os.getenv("CUDA_DEVICE_ORDER") != "PCI_BUS_ID")):
        return None
    cards = {}
    matches = []
    for index in range(count):
        handle = ct.c_void_p()
        if not _read(lib, "nvmlDeviceGetHandleByIndex_v2", index, ct.byref(handle)):
            return None
        if uuid:
            value = ct.create_string_buffer(96)
            if not _read(lib, "nvmlDeviceGetUUID", handle, value, len(value)):
                return None
            if value.value.startswith(first.encode()):
                matches.append(handle)
        elif count == 1:
            return handle
        else:
            pci = _PciInfo()
            if _partitioned(lib, handle) or not _read(lib, "nvmlDeviceGetPciInfo_v3", handle, ct.byref(pci)):
                return None
            address = pci.domain, pci.bus, pci.device
            if address in cards:
                return None
            cards[address] = handle
    if uuid:
        return matches[0] if len(matches) == 1 else None
    return cards[sorted(cards)[int(first)]]


def accelerator():
    """Identify CUDA:0 without creating a context. Never guess among different adapters."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    first = mask.split(",")[0].strip() if mask is not None else "0"
    if not first or first == "-1":
        return None
    lib = load_nvml()
    if not lib:
        return None
    try:
        count = ct.c_uint()
        if not _read(lib, "nvmlDeviceGetCount_v2", ct.byref(count)):
            return None
        handle = _visible_handle(lib, first, count.value)
        if not handle or _partitioned(lib, handle):
            return None
        name = ct.create_string_buffer(256)
        major, minor, driver = ct.c_int(), ct.c_int(), ct.c_int()
        mem = (ct.c_uint64 * 3)()
        if not (_read(lib, "nvmlDeviceGetName", handle, name, len(name))
                and _read(lib, "nvmlDeviceGetCudaComputeCapability", handle, ct.byref(major), ct.byref(minor))
                and _read(lib, "nvmlDeviceGetMemoryInfo", handle, ct.byref(mem))
                and name.value and 0 < major.value < 100 and 0 <= minor.value < 10
                and 2**20 <= mem[0] < 2**63 and mem[1] <= mem[0]):
            return None
        _read(lib, "nvmlSystemGetCudaDriverVersion_v2", ct.byref(driver))
        return dict(device="cuda", name=name.value.decode("utf-8", "replace"),
                    capability=[major.value, minor.value], driver=driver.value,
                    total_mib=mem[0] >> 20, free_mib=mem[1] >> 20, torch=metadata.version("torch"))
    except (OSError, ValueError, metadata.PackageNotFoundError):
        return None
    finally:
        _read(lib, "nvmlShutdown")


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
