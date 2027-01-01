"""Two-step cleanup of verified LP shared encodings, never arbitrary paths or whole folders."""

import os
import re
import secrets
import stat
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass

from safetensors import SafetensorError, safe_open

from lp_trainer.files import exclusive_lock, file_stamp, plain_path, read_json, sha256

from .errors import require
from .paths import data_root
from .processes import occupied

KINDS = ("latents", "text", "mask")
AGES = (0, 7, 30, 90)
_LIMIT = 4096
_MAX_BYTES = 8 * 2**30
_TTL = 300
_KEY = re.compile("[0-9a-f]{64}")
_DTYPES = {"F32": "torch.float32", "BF16": "torch.bfloat16", "F16": "torch.float16"}


@dataclass(frozen=True)
class Pair:
    kind: str
    key: str
    stamp: tuple
    digest: str

    @property
    def size(self):
        return sum(s["size"] for s in self.stamp)


def _stamp(files):
    result = []
    for file in files:
        info = plain_path(file).stat(follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
            raise ValueError("缓存不是普通文件")
        result.append(file_stamp(info))
    return tuple(result)


def _paths(base, kind, key):
    folder = base / kind
    return folder / (key + ".safetensors"), folder / (key + ".json")


def _candidate(base, kind, key, cutoff):
    tensor, sidecar = files = _paths(base, kind, key)
    stamp = _stamp(files)
    if any(s["mtime_ns"] > cutoff for s in stamp):
        return None
    if stamp[1]["size"] > 4096 or stamp[0]["size"] > 2**30:
        raise ValueError("缓存大小异常")
    record = read_json(sidecar)
    if (record.get("run_id") != "shared" or record.get("key") != key
            or record.get("dtype") not in _DTYPES.values()
            or not isinstance(record.get("sha256"), str)):
        raise ValueError("未识别的缓存")
    with safe_open(tensor, framework="numpy") as stream:
        if (list(stream.keys()) != [kind] or (stream.metadata() or {}).get("key") != key
                or stream.get_slice(kind).get_shape() != record.get("shape")
                or _DTYPES.get(stream.get_slice(kind).get_dtype()) != record["dtype"]):
            raise ValueError("编码记录不匹配")
    if sha256(tensor) != record["sha256"] or _stamp(files) != stamp:
        raise ValueError("缓存已变化")
    return Pair(kind, key, stamp, record["sha256"])


class Cleanup:
    def __init__(self, store):
        self.store = store
        self.base = data_root(store.home) / "cache" / "encoding"
        self.lock = threading.Lock()
        self.plans = {}

    def _idle(self):
        require(not self.store.closing and not self.store.operation
                and not self.store.active_count()
                and not any(occupied(d) for d in ("cpu", "cuda")),
                "当前有任务或测速正在使用资源，空闲后再清理", status=409)

    def preview(self, body):
        days = body.get("days")
        kinds = body.get("kinds")
        require(set(body) == {"days", "kinds"} and type(days) is int and days in AGES
                and isinstance(kinds, list) and 0 < len(kinds) <= len(KINDS)
                and all(k in KINDS for k in kinds) and len(set(kinds)) == len(kinds),
                "请选择缓存类型和保留时间")
        self._idle()
        require(self.lock.acquire(False), "正在检查缓存，请稍后重试", status=409)
        try:
            return self._preview(kinds, days)
        finally:
            self.lock.release()

    def _preview(self, kinds, days):
        cutoff = time.time_ns() - days * 86400 * 10**9
        pairs = []
        skipped = size = 0
        next_check = time.monotonic() + 0.5
        limited = False
        for kind in kinds:
            if limited:
                break
            directory = plain_path(self.base / kind)
            if not directory.is_dir():
                continue
            with os.scandir(directory) as entries:
                for entry in entries:
                    # Keep long scans responsive to new tasks without opening
                    # SQLite thousands of times for a large directory.
                    if time.monotonic() >= next_check:
                        self._idle()
                        next_check = time.monotonic() + 0.5
                    key = entry.name.removesuffix(".safetensors")
                    if not entry.name.endswith(".safetensors") or not _KEY.fullmatch(key):
                        continue
                    if len(pairs) >= _LIMIT or size >= _MAX_BYTES:
                        limited = True
                        break
                    try:
                        pair = _candidate(self.base, kind, key, cutoff)
                    except (ValueError, OSError, RecursionError, SafetensorError):
                        skipped += 1
                        continue
                    if pair:
                        if size + pair.size > _MAX_BYTES:
                            limited = True
                            break
                        pairs.append(pair)
                        size += pair.size
        self._idle()
        token = None
        if pairs:
            token = secrets.token_urlsafe(24)
            if len(self.plans) >= 4:
                self.plans.pop(next(iter(self.plans)))
            self.plans[token] = time.monotonic() + _TTL, cutoff, pairs
        return {"token": token, "items": len(pairs), "bytes": size, "skipped": skipped,
                "limited": limited, "ttl": _TTL}

    def confirm(self, body):
        token = body.get("token")
        require(set(body) == {"token", "confirm"} and body.get("confirm") is True and isinstance(token, str),
                "需要确认本次清理预览")
        with self.lock:
            plan = self.plans.pop(token, None)
        require(plan and plan[0] >= time.monotonic(), "清理预览已过期，请重新检查", status=409)
        _, cutoff, pairs = plan
        with self.store.idle_operation("清理编码缓存"), ExitStack() as stack:
            require(not any(occupied(d) for d in ("cpu", "cuda")), "设备忙，请稍后重试", status=409)
            for kind in sorted({p.kind for p in pairs}):
                stack.enter_context(exclusive_lock(self.base / kind / ".cache.lock"))
            # Validate the entire immutable list before the first unlink. New files
            # that appeared after preview never become part of the operation.
            try:
                for pair in pairs:
                    # Content can change without a timestamp change on Windows.
                    if _candidate(self.base, pair.kind, pair.key, cutoff) != pair:
                        raise ValueError("cache changed")
            except (OSError, ValueError, RecursionError, SafetensorError):
                require(False, "缓存已变化，未清理任何文件，请重新检查", status=409)
            # The digest pass can take a while on a slow disk. Another service
            # may have started training while this service held its queue idle.
            require(not self.store.closing and not any(occupied(d) for d in ("cpu", "cuda")),
                    "设备状态已变化，未清理任何文件，请重新检查", status=409)
            removed = size = files = 0
            for pair in pairs:
                paths = _paths(self.base, pair.kind, pair.key)
                try:
                    if _stamp(paths) != pair.stamp:
                        continue
                    for path, stamp in zip(paths, pair.stamp, strict=True):
                        plain_path(path).unlink()
                        size += stamp["size"]
                        files += 1
                    removed += 1
                except (OSError, ValueError):
                    continue
            return {"items": removed, "files": files, "bytes": size, "skipped": len(pairs) - removed}
