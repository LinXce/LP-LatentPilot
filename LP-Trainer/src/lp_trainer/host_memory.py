"""Memory observable without loading torch, probing a GPU or launching a subprocess."""
import ctypes as ct
import os
import sys
from pathlib import Path, PurePosixPath
from typing import NamedTuple


class Room(NamedTuple):
    total: int
    available: int
    allocatable: int
    limit: str = ""


class _Status(ct.Structure):
    # MEMORYSTATUSEX includes per-process commit and virtual address space.
    _fields_ = [
        ("size", ct.c_uint32), ("load", ct.c_uint32),
        ("total", ct.c_uint64), ("available", ct.c_uint64),
        ("commit_limit", ct.c_uint64), ("commit_available", ct.c_uint64),
        ("address_space", ct.c_uint64), ("address_available", ct.c_uint64),
        ("extended", ct.c_uint64),
    ]


def _windows(kernel):
    status = _Status()
    status.size = ct.sizeof(status)
    if not kernel.GlobalMemoryStatusEx(ct.byref(status)):
        return None
    count, reason = min((status.available, ""), (status.commit_available, "commit"),
                        (status.address_available, "address"))
    return Room(status.total, status.available, count, reason)


def _limit(group):
    try:
        raw = group.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    if raw == "max":
        return None
    if not raw.isdecimal():
        raise ValueError("Invalid memory controller value")
    return int(raw)


def _cgroup(root, membership, available):
    """Take the tightest visible cgroup v2 headroom, including ancestor limits.

    Account conservatively for charged file cache. No dependence on a container
    name, a systemd slice name, or membership of the service's parent process.
    """
    if not (root / "cgroup.controllers").is_file():
        return available
    lines = membership.read_text(encoding="utf8").splitlines()
    entry = next((line[3:] for line in lines if line.startswith("0::/")), "/")
    path = PurePosixPath(entry)
    # A separate cgroup namespace can report paths above the mount. Check
    # only the mounted root in that case, never resolve an external path.
    node = root
    if ".." not in path.parts and len(path.parts) <= 65:
        candidate = root.joinpath(*path.parts[1:])
        if candidate.is_dir():
            node = candidate
    while True:
        limits = [_limit(node / k) for k in ("memory.max", "memory.high")]
        ceiling = min((n for n in limits if n is not None), default=None)
        if ceiling is not None:
            used = _limit(node / "memory.current")
            if used is None:
                return 0
            available = min(available, max(0, ceiling - used))
        if node == root or not available:
            return available
        node = node.parent


def _linux(meminfo, root, membership):
    values = {}
    try:
        for line in meminfo.read_text(encoding="ascii").splitlines():
            key, _, raw = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(raw.split()[0]) * 1024
        total, available = values["MemTotal"], values["MemAvailable"]
    except (OSError, KeyError, IndexError, ValueError):
        page = os.sysconf("SC_PAGE_SIZE")
        total = page * os.sysconf("SC_PHYS_PAGES")
        available = page * os.sysconf("SC_AVPHYS_PAGES")
    try:
        room = _cgroup(root, membership, available)
    except (OSError, ValueError):
        return Room(total, available, 0, "unknown")
    return Room(total, available, room, "cgroup" if room < available else "")


def memory():
    try:
        if sys.platform == "win32":
            value = _windows(ct.windll.kernel32)
        elif sys.platform == "linux":
            value = _linux(Path("/proc/meminfo"), Path("/sys/fs/cgroup"), Path("/proc/self/cgroup"))
        else:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            value = Room(total, available, available)
        if value and value.total > 0 and 0 <= value.allocatable <= value.available <= value.total:
            return value
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    return None


def available_host_bytes():
    """Zero declines optional pinned buffers, temporary replicas and migration."""
    info = memory()
    return info.allocatable if info is not None else 0
