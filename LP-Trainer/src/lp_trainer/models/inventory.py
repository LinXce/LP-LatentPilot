"""Inspect the authorized file list and preserve its order in the training identity."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import copy_context

from ..files import UserError, file_stamp, fingerprint, sha256
from .transfer import matches

_LARGE = 64 * 2**20


def _hashes(files, full):
    if not full:
        yield from (None for _ in files)
        return
    # Read at most two model streams at once. Headers, pins, emission and
    # identity assembly stay in the calling thread and in manifest order.
    large = sum(stamp["size"] >= _LARGE for _, _, stamp in files)
    if large < 2 or os.getenv("LP_PARALLEL_VERIFY") == "0":
        yield from (sha256(path) for _, path, _ in files)
        return
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lp-verify")
    try:
        jobs = [pool.submit(copy_context().run, sha256, path) for _, path, _ in files]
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
    total = sum(stamp["size"] for _, _, stamp in files)
    verified = 0
    with closing(_hashes(files, full)) as hashes:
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
            part["digest"] = fingerprint([f["sha256"] for f in part["files"]])
    return parts
