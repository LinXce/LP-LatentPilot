"""Bounded history and live reads from the same committed SQLite snapshot."""

import json
from typing import NamedTuple

from . import measurements
from .errors import require


class Page(NamedTuple):
    status: str
    seq: int
    events: list[dict]
    previous: dict | None = None

    @property
    def body(self):
        result = {"seq": self.seq, "events": self.events}
        if self.previous is not None:
            result["previous"] = self.previous
        return result


def cursor(db, key):
    row = db.execute("SELECT seq,status FROM runs WHERE id=?", (key,)).fetchone()
    require(row, "没有此任务", status=404)
    return row["seq"], row["status"]


def rows(db, key, after, limit, *, before=0, metrics=False, compact=False, curve=False):
    where = " AND kind='progress'" if metrics else ""
    op, order, boundary = ("<", "DESC", before) if before else (">", "ASC", after)
    plotted = metrics and curve
    data = "data"
    if plotted:
        data = measurements.CURVE_DATA
    elif compact:
        data = measurements.COMPACT_DATA
    records = db.execute(
        f"SELECT seq,created,kind,{data} FROM events WHERE run=? AND seq{op}?{where} "
        f"ORDER BY seq {order} LIMIT ?",
        (key, boundary, limit),
    )
    events = []
    for seq, created, kind, raw in records:
        row = {"seq": seq, "time": created, "event": kind, **json.loads(raw)}
        events.append(measurements.compact(row) if compact and not plotted else row)
    if before:
        events.reverse()
    return measurements.curve(events) if plotted else events


def read_page(store, key, after=0, limit=100, *, before=0, metrics=False, compact=False,
              curve=False, markers=False):
    # The connection uses autocommit. BEGIN pins a read snapshot across the
    # cursor, rows and sparse lookups without reserving the WAL writer.
    with store.connection() as db:
        db.execute("BEGIN")
        seq, status = cursor(db, key)
        if markers:
            require(not (metrics or curve), "曲线事件和指标需要分别查询")
            events = measurements.markers(db, key, after, before, limit)
        elif not before and after >= seq:
            events = []
        else:
            events = rows(db, key, after, limit, before=before, metrics=metrics, compact=compact, curve=curve)
        previous = None
        if compact and metrics and before and not curve:
            previous = measurements.earlier(db, key, events, limit)
        return Page(status, seq, events, previous)
