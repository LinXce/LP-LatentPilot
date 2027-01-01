"""Keep the binding of an already saved start node after its history is deleted.

Only origin verification may open these rows. No workflow, prompts, model or
dataset paths, logs, runtime metrics, annotations or sample list are retained.
"""

import json
from pathlib import Path

from lp_trainer.files import fingerprint

from .errors import require
from .output_location import output_parent, project_output

_FIELDS = ("id", "path", "step", "sha256", "bytes", "inspect_only", "ema")


def binding(row):
    """Reduce an immutable submission to exactly what assets.source needs."""
    if not row["directory"] or not row["result"] or not row["data"]:
        return None, None
    try:
        report = json.loads(row["result"])
        assets = {
            group: [{k: item[k] for k in _FIELDS if k in item} for item in report.get(group, [])
                    if item.get("id") and item.get("sha256")]
            for group in ("exports", "checkpoints")
        }
        if not any(assets.values()):
            return None, None
        record = json.loads(row["data"])
        if fingerprint(record) != row["digest"]:
            return None, None
        cfg = record["config"]
        parent = Path(cfg["output"]["parent"])
        owner = record.get("sources", {}).get("output.parent")
        node = next((n for n in record["flow"].get("nodes", []) if n.get("id") == owner), {})
        ref = node.get("params", {}).get("output.parent")
        folder = Path(row["directory"])
        if not (folder.is_absolute() and parent.is_absolute() and folder.name not in ("", ".", "..")):
            return None, None
        value = dict(
            id=row["id"], directory=str(folder), parent=str(parent),
            ref=ref if isinstance(ref, str) else None, documents=bool(record.get("documents")),
            device=row["device"], status=row["status"], assets=assets,
            total=json.loads(row["plan"])["total_steps"], extra=cfg.get("training", {}).get("extra_steps", 0),
        )
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")), fingerprint(value)
    except (ValueError, KeyError, AttributeError, TypeError, RecursionError, OverflowError):
        # Already unreadable history must be removable, never a new source of trust.
        return None, None


class RetainedSource:
    """A single read-only source. Reuse the original path, grant and content checks."""

    def __init__(self, store, key):
        self.home = store.home
        with store.connection() as db:
            row = db.execute("SELECT binding,digest FROM retired_runs WHERE run=?", (key,)).fetchone()
        require(row and row["binding"], "没有找到原始训练来源，请重新选择文件", status=404)
        value = json.loads(row["binding"])
        require(fingerprint(value) == row["digest"] and value["id"] == key, "原始恢复来源已改变，请重新选择")
        # Reconstruct only the output reference. This lets the normal portable
        # output policy distinguish a project move from an external grant.
        self.record = dict(
            config=dict(output=dict(parent=value["parent"]), training=dict(extra_steps=value["extra"])),
            documents=value["documents"], sources={"output.parent": "owner"},
            flow=dict(nodes=[dict(id="owner", params={"output.parent": value["ref"]})]),
        )
        folder = Path(value["directory"])
        parent = output_parent(self.record, project_output(self.home))
        if parent != Path(value["parent"]):
            folder = parent / folder.name
        self.row = dict(id=key, directory=str(folder), device=value["device"], status=value["status"],
                        plan=dict(total_steps=value["total"]), result=value["assets"])

    def get(self, key):
        require(key == self.row["id"], "训练来源不匹配", status=409)
        return self.row

    def snapshot(self, key):
        self.get(key)
        return self.record
