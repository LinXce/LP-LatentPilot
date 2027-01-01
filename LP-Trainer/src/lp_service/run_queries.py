"""Read training details and paginated lists from the caller's SQLite snapshot."""

import json

from . import measurements
from . import run_management as management
from .errors import require

_INFO = "id, created, updated, name, target, device, base_model, adapter, status, stage, directory, seq, error"
_PLAN = "plan, workflow, engine, start_step"
PUBLIC = f"{_INFO}, progress, activity, {_PLAN}"
_COMPACT = f"{_INFO}, {measurements.COMPACT_RUN}, {_PLAN}"
_SAMPLING = "id, name, base_model, adapter, created, directory, status"


def decode(row, *, compact=False):
    require(row is not None, "找不到该任务", status=404, code="missing")
    info = dict(row)
    for key in ("progress", "activity", "plan", "result"):
        if info.get(key):
            value = json.loads(info[key])
            # Preserve the compact API for older reports without a layers array.
            if compact and key in ("progress", "activity") and value:
                measurements.compact(value)
            info[key] = value
    return info


def detail(db, key):
    row = decode(db.execute(f"SELECT {PUBLIC},result FROM runs WHERE id=?", (key,)).fetchone())
    management.annotations(db, [row])
    if row["status"] == "running" and row["stage"] == "train":
        info = db.execute("SELECT info FROM live_controls WHERE run=?", (key,)).fetchone()
        if info:
            row["live"] = json.loads(info[0])
    return row


def _scope(active, workflow, target, sampling, starred, history, search):
    filters = [management.BUSY] if active else []
    params = []
    if starred:
        filters.append(management.MARKED)
    if history:
        filters.append(f"NOT ({management.BUSY})")
    if search:
        filters.append(management.SEARCH)
        params.extend([search] * 4)
    if sampling:
        filters.append("status IN ('succeeded','stopped','interrupted','failed')")
    if workflow is not None:
        filters.append("workflow=?")
        params.append(workflow)
    if target is not None:
        filters.append("target=?")
        params.append(target)
    return ("WHERE " + " AND ".join(filters) if filters else ""), params


def _counts(db, where, params, starred, history, sampling):
    if starred and not sampling:
        # A favorite can still be training or waiting in the queue.
        variables = ",".join("?" for _ in management.FINAL)
        total, removable = db.execute(
            f"SELECT count(*),count(*) FILTER (WHERE status IN ({variables})) FROM runs {where}",
            (*management.FINAL, *params),
        ).fetchone()
        return {"total": total, "deletable_count": removable}
    total = db.execute("SELECT count(*) FROM runs " + where, params).fetchone()[0]
    result = {"total": total}
    if history and not sampling:
        result["deletable_count"] = total
    return result


def head(db):
    return db.execute(
        f"SELECT id,status FROM runs WHERE {management.BUSY} ORDER BY {management.CURRENT} LIMIT 1"
    ).fetchone()


def page(db, limit, offset, *, active, workflow, target, sampling, starred, history, search,
         notices, managed, compact):
    where, params = _scope(active, workflow, target, sampling, starred, history, search)
    fields = _SAMPLING if sampling else _COMPACT if compact else PUBLIC
    source = f"FROM runs {where} ORDER BY rowid DESC LIMIT ? OFFSET ?"
    if sampling:
        # Several terminal states share this view. Let the status index sort
        # just their row IDs, then read names and directories for one page.
        source = f"FROM runs WHERE rowid IN (SELECT rowid {source}) ORDER BY rowid DESC"
    rows = db.execute(f"SELECT {fields} {source}", (*params, limit, offset))
    items = [decode(r, compact=compact) for r in rows]
    result = {"runs": items, **_counts(db, where, params, starred, history, sampling)}
    if not sampling and (managed or starred or history or search):
        management.annotations(db, items)
    if managed:
        result["history_revision"] = db.execute("SELECT coalesce(max(rowid),0) FROM retired_runs").fetchone()[0]
        first = head(db)
        result["head"] = dict(first) if first else None
        if not first:
            result["last_finished"] = management.latest(db)
    if notices is not None:
        result["notices"] = management.completions(db, notices)
    return result
