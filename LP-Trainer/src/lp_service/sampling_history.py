"""Bounded availability checks for optional training-history shortcuts."""

import os
import re
from pathlib import Path

from lp_trainer.files import plain_path

from . import assets
from .output_location import matches_run


def recent_reports(parent, limit=50):
    # On Windows scandir already includes creation times. Order the inexpensive
    # directory entries first, then check only as many report paths as needed.
    candidates = []
    try:
        with os.scandir(parent) as entries:
            for entry in entries:
                if not re.fullmatch("[a-f0-9]{32}", entry.name):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        candidates.append((entry.stat(follow_symlinks=False).st_ctime, entry.name))
                except OSError:
                    continue
    except FileNotFoundError:
        return {}
    rows = {}
    for created, name in sorted(candidates, reverse=True):
        try:
            if plain_path(parent / name / "report.json").is_file():
                rows[name] = created
                if len(rows) >= limit:
                    break
        except (OSError, ValueError):
            # A moved folder or a redirected entry should not hide other reports.
            continue
    return rows


def available(row):
    # Only the explicitly opened, paginated picker probes the filesystem.
    try:
        directory = row.get("directory")
        return bool(isinstance(directory, str) and Path(directory).is_absolute()
                    and row.get("id") and matches_run(Path(directory), row["id"]))
    except (ValueError, OSError):
        return False


def _present(folder, item):
    try:
        path = assets.item_path(folder, "exports", item["path"])
        return path.is_file() and path.stat().st_size == item["bytes"]
    except (OSError, KeyError, TypeError, ValueError):
        return False


def outputs(store, row, key):
    # Size and task identity for display only. The worker still verifies the full
    # digest of every selected export immediately before loading it.
    files = {item["id"]: item for item in (row.get("result") or {}).get("exports", [])
             if item.get("id") and item.get("sha256") and not item.get("inspect_only")}
    try:
        folder = assets.root(store, row, confirm=True)
        usable = row["id"] == key
    except (OSError, KeyError, ValueError, AttributeError, TypeError):
        usable = False
    ready = {k: v for k, v in files.items() if _present(folder, v)} if usable else {}
    missing = [item for k, item in files.items() if k not in ready]
    return usable, ready, missing
