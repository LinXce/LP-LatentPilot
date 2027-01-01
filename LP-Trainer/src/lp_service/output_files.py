"""On-demand file presence for one finished task. The sealed report stays immutable."""

import os

from lp_trainer.checkpoint import state_header
from lp_trainer.files import plain_path, sha256

from .errors import require


def item_path(directory, group, rel):
    parts = rel.split("/") if isinstance(rel, str) else []
    require(
        len(parts) == 2
        and parts[0] == group
        and parts[1] not in ("", ".", "..")
        and not any(c in parts[1] for c in "\\:\0"),
        "产物位置无效",
    )
    file = plain_path(directory.joinpath(*parts))
    require(file.parent == directory / group, "产物位置不属于该任务")
    return file


def _present_files(folder, group, recorded):
    """Index just the recorded names. Never open a tensor or decode a sample here."""
    if not recorded or folder is None:
        return set()
    wanted = {item["path"]: item.get("bytes") for item in recorded}
    found = set()
    try:
        with os.scandir(plain_path(folder / group)) as entries:
            for entry in entries:
                name = f"{group}/{entry.name}"
                if name not in wanted:
                    continue
                try:
                    if (entry.is_file(follow_symlinks=False)
                            and entry.stat(follow_symlinks=False).st_size == wanted[name]):
                        found.add(name)
                        if len(found) == len(wanted):
                            break
                except OSError:
                    continue
    except (OSError, ValueError):
        pass
    return found


def _checkpoint(folder, key, item):
    # Only sealed manifests, state metadata and payload sizes. The selected
    # checkpoint still gets full verification on recovery and at preflight.
    try:
        directory = item_path(folder, "checkpoints", item["path"])
        manifest = plain_path(directory / "manifest.json")
        if (not manifest.is_file() or manifest.stat().st_size != item["bytes"]
                or sha256(manifest) != item["sha256"]):
            return False
        state = state_header(directory)
        return state["run_id"] == key and state["step"] == item["step"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return False


def _document(folder, name):
    try:
        return name in ("workflow.lpflow.json", "config.toml") and plain_path(folder / name).is_file()
    except (OSError, ValueError):
        return False


def current_files(report, folder, key, directory):
    """Respond with the usable subset, leaving history, measurements and warnings intact."""
    check = {"directory": directory}
    result = {**report, "file_check": check}
    for group in ("exports", "samples", "checkpoints"):
        recorded = report[group]
        if group == "checkpoints":
            present = {a["path"] for a in recorded if folder and _checkpoint(folder, key, a)}
        else:
            present = _present_files(folder, group, recorded)
        result[group] = [a for a in recorded if a["path"] in present]
        if group == "samples":
            check[group] = len(recorded) - len(result[group])
        else:
            check[group] = [a["path"] for a in recorded if a["path"] not in present]
    result["documents"] = [name for name in report["documents"] if folder and _document(folder, name)]
    check["documents"] = [name for name in report["documents"] if name not in result["documents"]]
    return result
