"""Bounded, independent metric windows for the current UI. Raw events stay intact."""

import json
import math
from functools import lru_cache

# The data column always comes from store.dump with no space before the colon.
# Index only measured steps, so an old validation is cheap to find on a long run.
_MARKS = {"gradients": "gradients", "validation": "validation_loss"}
_CONDITIONS = {
    name: f"""kind='progress' AND instr(data, '"{key}":') > 0""" for name, key in _MARKS.items()
}
INDEXES = "\n".join(
    f"CREATE INDEX IF NOT EXISTS measured_{name} ON events(run,seq) WHERE {condition};"
    for name, condition in _CONDITIONS.items()
)
# The chart needs no layer details. Compact logs and metric windows still
# expose the layer count, so a user can open a single report by sequence.
CURVE_DATA = f"""CASE WHEN {_CONDITIONS["gradients"]}
                 THEN json_remove(data,'$.gradients') ELSE data END"""


def _compact_column(column, condition):
    # Only fixed schema identifiers are used here. A large layer report should
    # never cross into Python when a reader only needs the layer count.
    return f"""CASE WHEN {condition} AND json_type({column},'$.gradients.layers')='array'
               THEN json_set(json_remove({column},'$.gradients'), '$.gradient_layers',
                             json_array_length({column},'$.gradients.layers'))
               ELSE {column} END"""


COMPACT_DATA = _compact_column("data", _CONDITIONS["gradients"])


def _run_column(column):
    # Progress omits the event key. Activity may instead describe a save,
    # sample or future event whose payload must be passed through unchanged.
    condition = f"""instr({column}, '"gradients"') > 0 AND
                    (json_type({column},'$.event') IS NULL OR json_extract({column},'$.event')='progress')"""
    return f"{_compact_column(column, condition)} AS {column}"


COMPACT_PROGRESS = _run_column("progress")
COMPACT_RUN = COMPACT_PROGRESS + ", " + _run_column("activity")


def compact(row):
    # Use a fresh decoded dict. The full table can always be retrieved by its seq.
    if row.get("event", "progress") != "progress":
        return row
    values = row.pop("gradients", None)
    if values and isinstance(values, dict):
        row["gradient_layers"] = len(values.get("layers", []))
    return row


def curve(rows):
    """Project historical pages to plotted values, without per-layer data or side queries."""
    keys = ("seq", "step", "loss", "validation_loss", "grad_norm", "lr", "it_per_sec", "images_per_sec",
            "allocated_mib", "reserved_mib", "moss_loss_q1", "moss_loss_q2", "moss_loss_q3", "moss_loss_q4",
            "moss_count_q1", "moss_count_q2", "moss_count_q3", "moss_count_q4",
            "moss_clean_share", "moss_residual_peak", "moss_residual_ratio", "moss_residual_top8",
            "moss_residual_layer", "moss_residual_channel")
    return [{k: row[k] for k in keys if k in row} for row in rows]


# Merge sparse index ranges in sequence order. Do not scan every update or
# deserialize per-layer gradients to find a few events on a long run.
_MARKER_KINDS = ("export", "checkpoint", "sample", "sample_error", "activation_policy", "residency", "live")
_MARKER_SELECT = (f"SELECT seq,kind,{CURVE_DATA} FROM events INDEXED BY "
                  "{} WHERE run=:key AND seq>:low AND seq<:high AND {}")
_MARKER_QUERY = " UNION ALL ".join([
    *(_MARKER_SELECT.format("by_kind", f"kind='{kind}'") for kind in _MARKER_KINDS),
    _MARKER_SELECT.format("measured_validation", _CONDITIONS["validation"]),
])


def markers(db, key, after, before, limit):
    """The same sparse records as the live stream, without paths, prompts or gradients."""
    query = _MARKER_QUERY + (" ORDER BY seq DESC" if before else " ORDER BY seq ASC") + " LIMIT :count"
    args = dict(key=key, low=after, high=before or 2**53, count=limit)
    rows = []
    for seq, kind, raw in db.execute(query, args):
        data = json.loads(raw)
        row = {"seq": seq, "event": kind}
        for k in ("step", "validation_loss", "ema", "purpose", "index"):
            if k in data:
                row[k] = data[k]
        if kind in ("activation_policy", "residency", "live"):
            row["message"] = str(data.get("message", ""))[:240]
        if kind == "live":
            info = data.get("live") or {}
            row["live"] = {k: info[k] for k in ("step", "pending") if k in info}
        # Retain the cursor even for setup messages without a measured step.
        rows.append(row)
    if before:
        rows.reverse()
    return rows


def legacy_totals(store):
    """Read old runs on demand, once per completed snapshot. Never rewrite their journals."""
    @lru_cache(maxsize=64)
    def read(key, through, start, last):
        if last <= start:
            return {}
        # Progress is strictly increasing on ingest. Reject a truncated journal
        # instead of silently averaging the most recent chart page.
        with store.connection() as db:
            count, first, end, losses, mean, times, seconds = db.execute(
                """SELECT count(*), min(step), max(step), count(loss), avg(loss),
                          count(duration), sum(duration)
                   FROM (SELECT json_extract(data,'$.step') AS step,
                            CASE WHEN json_type(data,'$.loss') IN ('integer','real')
                                 THEN json_extract(data,'$.loss') END AS loss,
                            CASE WHEN json_type(data,'$.update_seconds') IN ('integer','real')
                                      AND json_extract(data,'$.update_seconds') > 0
                                 THEN json_extract(data,'$.update_seconds') END AS duration
                         FROM events WHERE run=? AND kind='progress' AND seq<=? AND json_valid(data))""",
                (key, through),
            ).fetchone()
        if (count, first, end) != (last - start, start + 1, last):
            return {}
        values = {}
        if count == losses and math.isfinite(mean):
            values["average_loss"] = mean
        if count == times and math.isfinite(seconds):
            values["total_update_seconds"] = seconds
        return values
    return read


def performance(store, key, through):
    """A bounded snapshot for reconnecting clients, independent of the log window."""
    rows = []
    with store.connection() as db:
        for kind, limit in (("training", 1), ("kernel_profile", 1),
                            ("activation_policy", 8), ("residency", 8)):
            for seq, raw, created in db.execute(
                "SELECT seq,data,created FROM events WHERE run=? AND kind=? AND seq<=? ORDER BY seq DESC LIMIT ?",
                (key, kind, through, limit),
            ):
                data = json.loads(raw)
                if kind == "training":
                    data = {k: data[k] for k in ("setup_seconds", "kernel_profile") if k in data}
                    data["time"] = created
                rows.append({"seq": seq, "event": kind, **data})
    return sorted(rows, key=lambda row: row["seq"])


def earlier(db, key, rows, limit):
    if not rows or len(rows) < limit:
        return {}
    boundary = rows[0]["seq"]
    extra = {}
    for name, condition in _CONDITIONS.items():
        tag = "gradient_layers" if name == "gradients" else "validation_loss"
        count = limit - sum(tag in row for row in rows)
        if count <= 0:
            continue
        # Store compact metadata only for the preceding steps. No gradients
        # need to cross the local API until someone expands a layer table.
        found = []
        for seq, raw in db.execute(
            f"SELECT seq,{COMPACT_DATA} FROM events INDEXED BY measured_{name} "
            f"WHERE run=? AND seq<? AND {condition} ORDER BY seq DESC LIMIT ?",
            (key, boundary, count),
        ):
            point = compact(json.loads(raw))
            if tag not in point:
                continue
            if name == "gradients":
                point = {k: point[k] for k in ("step", tag)}
            found.append({"seq": seq, **point})
        if found:
            extra[name] = found[::-1]
    return extra
