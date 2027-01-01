"""One CPU reduction ahead of NVFP4 conversion. The caller owns all file and CUDA operations."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import torch

from ..files import UserError, file_stamp
from ..host_memory import available_host_bytes
from .nvfp4_load import factor_for

_GIB = 2**30


def _room(expected):
    # FP32 is the largest supported input. A fused QKV record can share one
    # mapping between three logical projections. Allow for both active views.
    largest = max((size.numel() for size in expected.values()), default=0)
    return available_host_bytes() >= 2 * _GIB + max(_GIB, 2 * 3 * 4 * largest)


def _prepared(items, pool, eligible, encoder):
    ready = True

    def enqueue():
        nonlocal ready
        row = next(items, None)
        if row is None:
            return None
        key, value, rotation, extra = row
        task = None
        # Never rescale a split of a fused QKV or a previously packed matrix.
        if (ready and encoder.page_scratch and not extra and not rotation and eligible(key)
                and isinstance(value, torch.Tensor) and value.device.type == "cpu"):
            try:
                task = pool.submit(factor_for, key, value)
            except (MemoryError, RuntimeError, OSError):
                # E.g. no spare OS threads. The usual path computes it inline.
                ready = False
        return row, task

    pending = enqueue()
    while pending:
        row, task = pending
        if task is not None:
            # Propagate invalid weights and worker failures on the caller.
            factor = task.result()
            row = (*row[:3], {"shared_factor": factor})
            encoder.prepared += 1
        pending = enqueue()
        yield row
        del row


@contextmanager
def preparing(items, part, expected, eligible, encoder):
    """Consume in file order. Close on stop, failed validation and GPU exceptions."""
    shards = part.get("shards")
    if (not encoder.prepare or not encoder.fused or encoder.device.type != "cuda"
            or part.get("quantization") or not shards or not _room(expected)):
        yield items
        return
    # Reading one item ahead may close the last shard before the caller has
    # copied its final view. Keep the original path identity check across it.
    before = {Path(p): file_stamp(Path(p).stat()) for p in shards}
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="lp-nv4") as pool:
            rows = _prepared(iter(items), pool, eligible, encoder)
            try:
                yield rows
            finally:
                rows.close()
    finally:
        if close := getattr(items, "close", None):
            close()
    for path, stamp in before.items():
        if not path.is_file() or file_stamp(path.stat()) != stamp:
            raise UserError(f"读取期间底模文件已变化，请重新预检 {path}")
