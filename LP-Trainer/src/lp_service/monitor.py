"""Bounded queue counts and an optional status sample for the lightweight viewer."""

import json

from .store import LIVE
from .run_management import ORDER, completions, latest

_FIELDS = "name,base_model,adapter,status,stage,updated,start_step,progress,activity,plan"
_RUNNING = ",".join("?" for _ in LIVE)
_PROGRESS = ("epoch", "step", "loss", "it_per_sec", "eta_seconds")
_ACTIVITY = ("event", "completed", "total", "items", "step", "iteration", "iterations")


def _some(raw, fields):
    if not raw:
        return None
    record = json.loads(raw)
    return {name: record[name] for name in fields if name in record}


def _current(db, running, queued):
    # Follow the dispatcher's queue order without hiding the live job.
    if running:
        row = db.execute(
            f"SELECT {_FIELDS},(SELECT info FROM live_controls WHERE run=runs.id) AS live "
            f"FROM runs WHERE status IN ({_RUNNING}) ORDER BY rowid LIMIT 1", LIVE
        ).fetchone()
    elif queued:
        row = db.execute(
            f"SELECT {_FIELDS} FROM runs WHERE status='queued' ORDER BY {ORDER} LIMIT 1"
        ).fetchone()
    elif key := latest(db):
        row = db.execute(f"SELECT {_FIELDS} FROM runs WHERE id=?", (key,)).fetchone()
    else:
        row = db.execute(f"SELECT {_FIELDS} FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()
    if not row:
        return None
    item = dict(row)
    item["plan"] = _some(row["plan"], ("total_epochs", "total_steps"))
    item["progress"] = _some(row["progress"], _PROGRESS)
    item["activity"] = _some(row["activity"], _ACTIVITY)
    info = item.pop("live", None)
    control = json.loads(info) if info else {}
    if row["status"] == "running" and control.get("paused"):
        item["activity"] = {"event": "training_paused"}
        # Acknowledgements can overtake the worker's batched progress log.
        # Never pair an older loss or an ETA with a newer, paused update.
        progress = item["progress"] or {}
        if control.get("step", 0) > progress.get("step", 0):
            progress = {"step": control["step"]}
        item["progress"] = {k: v for k, v in progress.items() if k not in ("it_per_sec", "eta_seconds")} or None
    return item


def summary(store, counts=False, workflow=None, notices=None):
    with store.connection() as db:
        db.execute("BEGIN")
        running = db.execute(f"SELECT count(*) FROM runs WHERE status IN ({_RUNNING})", LIVE).fetchone()[0]
        queued = db.execute("SELECT count(*) FROM runs WHERE status='queued'").fetchone()[0]
        state = {
            "active": running + queued,
            "queued": queued,
            "paused": store.paused(db),
            "closing": store.closing,
        }
        if operation := store.exit_operation:
            state["operation"] = operation
        # One bounded list for the inspector, shared by all targets in this
        # workflow. No per-branch lookups or deserialization of progress blobs.
        if workflow is not None:
            state["recent"] = [
                dict(row)
                for row in db.execute(
                    "SELECT id,workflow,target,name,status FROM runs "
                    "WHERE workflow=? ORDER BY rowid DESC LIMIT 25",
                    (workflow,),
                )
            ]
        if notices is not None:
            state["notices"] = completions(db, notices)
        if not counts:
            state["run"] = _current(db, running, queued)
        return state
