"""User-owned queue order, annotations and terminal notices, separate from training snapshots."""

import json
import math
import time

from .errors import require
from .measurements import COMPACT_PROGRESS

LIVE = ("starting", "running", "stopping", "verifying")
FINAL = ("succeeded", "failed", "stopped", "canceled", "interrupted")
# Shared by the queue, current job lookup and read-only snapshots.
RUNNING = f"status IN {LIVE}"
BUSY = f"status IN {('queued', *LIVE)}"

SCHEMA = """
CREATE TABLE IF NOT EXISTS queue_order (
 run TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE, position INTEGER, estimate REAL
);
CREATE TABLE IF NOT EXISTS run_annotations (
 run TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
 starred INTEGER NOT NULL, note TEXT NOT NULL, revision INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS by_star ON run_annotations(starred,run);
CREATE TABLE IF NOT EXISTS run_completions (
 cursor INTEGER PRIMARY KEY AUTOINCREMENT, run TEXT UNIQUE REFERENCES runs(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS retired_runs (
 run TEXT PRIMARY KEY, request TEXT UNIQUE NOT NULL, binding TEXT, digest TEXT
);
"""
# Unranked jobs (including jobs created before this version) retain FIFO order.
# A new rowid is larger than the number of ranked pending rows.
ORDER = "coalesce((SELECT position FROM queue_order WHERE run=runs.id), runs.rowid), runs.rowid"
CURRENT = "CASE WHEN status='queued' THEN 1 ELSE 0 END, " + ORDER
MARKED = "id IN (SELECT run FROM run_annotations WHERE starred=1)"
SEARCH = """(instr(lower(name),lower(?)) OR instr(lower(base_model),lower(?))
    OR instr(lower(id),lower(?)) OR id IN
    (SELECT run FROM run_annotations WHERE instr(lower(note),lower(?))))"""


def estimate_seconds(forecast):
    if not forecast or not (rate := forecast.get("rate")) or rate <= 0:
        return None
    extra = sum(forecast["timing"].get(k) or 0 for k in ("setup", "save", "sample", "validation"))
    seconds = forecast["counts"]["remaining"] / rate + extra
    return seconds if 0 < seconds < 1e10 and math.isfinite(seconds) else None


def queue(store, db):
    paused = store.paused(db)
    now = time.time()
    start = None if paused else now
    active = db.execute(f"""SELECT id,name,status,{COMPACT_PROGRESS},created,adapter,
       (SELECT info FROM live_controls WHERE run=runs.id) AS live,
       (SELECT estimate FROM queue_order WHERE run=runs.id) AS estimate
       FROM runs WHERE {RUNNING} ORDER BY rowid LIMIT 1""").fetchone()
    held = False
    current = None
    if active:
        current = {k: active[k] for k in ("id", "name", "status", "created", "adapter")}
        held = bool(json.loads(active["live"] or "{}").get("paused"))
        progress = json.loads(active["progress"] or "{}")
        remaining = progress.get("eta_seconds") if progress else active["estimate"]
        if (paused or held or active["status"] in ("stopping", "verifying")
                or type(remaining) not in (float, int) or not 0 < remaining < 1e10):
            start = None
        else:
            start = now + remaining
    waiting = []
    for row in db.execute(f"""SELECT id,name,created,adapter,status,
           (SELECT estimate FROM queue_order WHERE run=runs.id) AS estimate
           FROM runs WHERE status='queued' ORDER BY {ORDER}"""):
        waiting.append(dict(row, starts_at=start))
        start = start + row["estimate"] if start is not None and row["estimate"] else None
    return dict(paused=paused, held=held, current=current, waiting=waiting, timestamp=now)


def reorder(store, body):
    before, after = body.get("expected"), body.get("order")
    require(set(body) == {"expected", "order"} and isinstance(before, list) and isinstance(after, list)
            and len(before) == len(after) and all(isinstance(k, str) for k in before + after)
            and len(set(after)) == len(after) and set(before) == set(after), "请提供完整且不重复的排队顺序")
    with store.connection(True) as db:
        require(not store.closing, "本地服务正在退出", status=409)
        actual = [r[0] for r in db.execute(f"SELECT id FROM runs WHERE status='queued' ORDER BY {ORDER}")]
        require(actual == before, "排队任务或顺序已变化，请刷新后重试", status=409, code="queue_changed")
        db.executemany("""INSERT INTO queue_order(run,position) VALUES(?,?)
            ON CONFLICT(run) DO UPDATE SET position=excluded.position""",
                       ((key, rank) for rank, key in enumerate(after, 1)))
        return queue(store, db)


def annotations(db, runs):
    if not runs:
        return
    items = {r["id"]: r for r in runs}
    keys = ",".join("?" for _ in items)
    for row in db.execute(f"SELECT * FROM run_annotations WHERE run IN ({keys})", list(items)):
        items[row["run"]]["annotation"] = dict(starred=bool(row["starred"]), note=row["note"],
                                               revision=row["revision"])


def annotate(store, key, body):
    version = body.get("revision")
    require(type(version) is int and version >= 0 and set(body) <= {"revision", "starred", "note"} and
            ("note" in body or "starred" in body), "请指定备注或收藏状态及原版本")
    if "starred" in body:
        require(type(body["starred"]) is bool, "收藏状态无效")
    if "note" in body:
        note = body["note"]
        require(isinstance(note, str) and len(note) <= 2000 and "\0" not in note, "备注最多 2000 个字符")
    with store.connection(True) as db:
        require(not store.closing, "本地服务正在退出", status=409)
        require(db.execute("SELECT 1 FROM runs WHERE id=?", (key,)).fetchone(), "没有此任务", status=404)
        old = db.execute("SELECT * FROM run_annotations WHERE run=?", (key,)).fetchone()
        require((old["revision"] if old else 0) == version, "收藏或备注已在别处修改，请核对后重新保存",
                status=409, code="annotation_changed")
        starred = body.get("starred", bool(old and old["starred"]))
        note = body.get("note", old["note"] if old else "")
        db.execute("INSERT OR REPLACE INTO run_annotations VALUES(?,?,?,?)", (key, starred, note, version + 1))
        return dict(starred=starred, note=note, revision=version + 1)


def latest(db):
    row = db.execute("SELECT run FROM run_completions ORDER BY cursor DESC LIMIT 1").fetchone()
    return row[0] if row else None


def completions(db, after):
    # Initial subscription only records the cursor. Never replay pre-existing history.
    # Removing the newest record must not move another window's cursor back.
    current = db.execute("SELECT coalesce((SELECT seq FROM sqlite_sequence WHERE name='run_completions'),0)").fetchone()[0]
    rows = []
    if 0 <= after < current:
        rows = [dict(r) for r in db.execute("""SELECT c.cursor,r.id,r.name,r.status FROM run_completions c
          JOIN runs r ON c.run=r.id WHERE c.cursor>? AND c.cursor<=? ORDER BY c.cursor LIMIT 25""", (after, current))]
    return {"cursor": rows[-1]["cursor"] if rows else current, "items": rows}
