"""On-demand disk accounting. Only the service's default shared encoding cache is mutable."""

import os
import shutil
import stat
import threading
from pathlib import Path

from lp_trainer.files import plain_path, read_json

from .cache_cleanup import KINDS, Cleanup
from .errors import require

_GROUPS = (*KINDS, "models", "private", "checkpoints", "exports", "samples", "other")
_RUN_GROUPS = {"cache": "private", "checkpoints": "checkpoints", "exports": "exports", "samples": "samples"}
_ENTRY_LIMIT = 300_000
_RUN_LIMIT = 1000


def _totals():
    return {name: {"bytes": 0, "files": 0} for name in _GROUPS}


def _measure(directory, group, counts, budget):
    """Never traverse redirects. Count logical bytes, not freeable physical blocks."""
    pending = [(directory, group)]
    while pending and budget["left"]:
        parent, name = pending.pop()
        try:
            with os.scandir(plain_path(parent)) as children:
                for child in children:
                    if not budget["left"]:
                        break
                    budget["left"] -= 1
                    if child.name.endswith(".lock"):
                        continue
                    try:
                        if child.is_symlink() or child.is_junction():
                            budget["skipped"] += 1
                            continue
                        if child.is_dir(follow_symlinks=False):
                            target = name if name else _RUN_GROUPS.get(child.name, "other")
                            pending.append((Path(child.path), target))
                        elif child.is_file(follow_symlinks=False):
                            info = child.stat(follow_symlinks=False)
                            if not stat.S_ISREG(info.st_mode):
                                continue
                            bucket = counts[name or "other"]
                            bucket["files"] += 1
                            bucket["bytes"] += info.st_size
                    except OSError:
                        budget["skipped"] += 1
        except (OSError, ValueError):
            budget["skipped"] += 1


def overview(roots, store):
    volume = shutil.disk_usage(roots.home)
    counts = _totals()
    budget = {"left": _ENTRY_LIMIT, "skipped": 0}
    for name in (*KINDS, "models"):
        folder = roots.data / "cache" / ("models" if name == "models" else "encoding/" + name)
        try:
            if plain_path(folder).is_dir():
                _measure(folder, name, counts, budget)
        except (OSError, ValueError):
            budget["skipped"] += 1
    with store.connection() as db:
        history = db.execute(
            "SELECT id,name,directory FROM runs WHERE directory != '' ORDER BY rowid DESC LIMIT ?",
            (_RUN_LIMIT + 1,),
        ).fetchall()
    rows = []
    for row in history[:_RUN_LIMIT]:
        if not budget["left"]:
            break
        try:
            folder = plain_path(Path(row["directory"]))
            roots.reference(folder, ("output",))
            # Don't walk an unrelated directory if a historical folder was replaced.
            record = plain_path(folder / "resolved.json")
            if record.stat().st_size > 4 * 2**20 or read_json(record).get("run_id") != row["id"]:
                budget["skipped"] += 1
                continue
        except (OSError, ValueError, RecursionError):
            budget["skipped"] += 1
            continue
        sizes = _totals()
        _measure(folder, None, sizes, budget)
        for name, item in sizes.items():
            counts[name]["bytes"] += item["bytes"]
            counts[name]["files"] += item["files"]
        rows.append({**dict(row), "bytes": sum(v["bytes"] for v in sizes.values()),
                     "private_bytes": sizes["private"]["bytes"]})
    rows.sort(key=lambda row: row["bytes"], reverse=True)
    return {"groups": counts, "volume": {"total": volume.total, "free": volume.free},
            "limited": not budget["left"] or len(history) > _RUN_LIMIT, "skipped": budget["skipped"],
            "runs": rows, "active": store.active_count()}


def register(app, roots, store):
    cleanup = Cleanup(store)
    scanning = threading.Lock()

    @app.get("/api/v1/storage")
    def usage():
        require(scanning.acquire(False), "正在统计存储空间，请稍后刷新", status=409)
        try:
            return overview(roots, store)
        finally:
            scanning.release()

    @app.post("/api/v1/storage/preview")
    def preview(body: dict):
        return cleanup.preview(body)

    @app.post("/api/v1/storage/clean")
    def clean(body: dict):
        return cleanup.confirm(body)
