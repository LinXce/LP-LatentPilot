"""Inspect the authorized file list and preserve its order in the training identity."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import copy_context
from threading import Lock
from time import monotonic

from ..files import UserError, file_stamp, fingerprint, sha256
from .scope import verify_headers
from .transfer import matches

_LARGE = 64 * 2**20


class LiveVerification:
    """Opt-in byte updates for an interactive check, never for the training event log."""

    def __init__(self, emit, check=lambda: None):
        self.emit = emit
        self.check = check
        self.lock = Lock()
        self.total = self.read = 0
        self.next_report = 0

    def __call__(self, kind, **data):
        # In parallel, bytes read can be ahead of the last file verified in order.
        if kind == "model_verified" and data["bytes"] < self.total:
            return
        self.emit(kind, **data)

    def digest(self, path):
        def advance(size):
            self.check()
            with self.lock:
                self.read += size
                now = monotonic()
                # Only the normal verification path may report completion.
                if now >= self.next_report and self.read < self.total:
                    self.next_report = now + 0.2
                    self.emit("model_reading", file=path.name, bytes=self.read, total=self.total)

        return sha256(path, on_read=advance)


def verification_reader(emit, total):
    if not isinstance(emit, LiveVerification):
        return sha256
    emit.total = total
    emit.read = emit.next_report = 0
    return emit.digest if total >= _LARGE else sha256


def _hashes(files, full, digest):
    if not full:
        yield from (None for _ in files)
        return
    # Only opt-in byte updates can come from workers. Headers, pins, verified
    # events and identities stay in the calling thread and in manifest order.
    large = sum(stamp["size"] >= _LARGE for _, _, stamp in files)
    if large < 2 or os.getenv("LP_PARALLEL_VERIFY") == "0":
        yield from (digest(path) for _, path, _ in files)
        return
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lp-verify")
    try:
        jobs = [pool.submit(copy_context().run, digest, path) for _, path, _ in files]
        yield from (job.result() for job in jobs)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def inventory(plan, full, emit, inspect):
    """Pin file identities before inspecting headers. Validate all stamps again after reading."""
    files = []
    for name, paths in plan.sources.items():
        for path in paths:
            if not path.is_file():
                raise UserError(f"缺失本地文件 {path}")
            stamp = file_stamp(path.stat())
            pin = plan.pinned.get(path)
            if pin and stamp["size"] != pin["size"]:
                raise UserError(f"模型文件大小与固定版本不符 {path}")
            files.append((name, path, stamp))

    parts = {name: {**inspect(name, paths), "files": []} for name, paths in plan.sources.items()}
    verify_headers(parts)
    total = sum(stamp["size"] for _, _, stamp in files)
    verified = 0
    reader = verification_reader(emit, total)
    with closing(_hashes(files, full, reader)) as hashes:
        for (name, path, stamp), digest in zip(files, hashes, strict=True):
            entry = {"path": str(path), **stamp}
            if digest is not None:
                entry["sha256"] = digest
                pin = plan.pinned.get(path)
                if pin and not matches(path, pin, digest):
                    raise UserError(f"文件与固定版本校验不符，请检查本地分片或缓存 {path}")
                verified += stamp["size"]
                if stamp["size"] > _LARGE or verified == total:
                    emit("model_verified", component=name, file=path.name, bytes=verified, total=total)
            parts[name]["files"].append(entry)

    for _, path, stamp in files:
        if file_stamp(path.stat()) != stamp:
            raise UserError(f"校验期间模型文件发生变化 {path}")
    if full:
        for part in parts.values():
            part["digest"] = component_digest(part)
    return parts


def component_digest(part):
    """Invalidate only tensors previously interpreted in the wrong rotation basis."""
    hashes = [f["sha256"] for f in part["files"]]
    if any(q.get("corrected_rotation") for q in (part.get("quantization") or {}).values()):
        return fingerprint(["convrot-groups-v2", hashes])
    return fingerprint(hashes)
