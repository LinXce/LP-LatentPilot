"""Persistent jobs with an immutable submission and ordered, bounded reads."""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

from lp_trainer.files import fingerprint, plain_path

from .errors import require
from .measurements import INDEXES
from .measurements import compact as compact_event

LIVE = ("starting", "running", "stopping", "verifying")
_BUSY = "status IN ('queued','starting','running','stopping','verifying')"
FINAL = ("succeeded", "failed", "stopped", "canceled", "interrupted")
PUBLIC = """id, created, updated, name, target, device, base_model, adapter, status, stage,
            directory, seq, error, progress, activity, plan, workflow, engine, start_step"""
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, request TEXT NOT NULL UNIQUE, digest TEXT NOT NULL,
 created REAL NOT NULL, updated REAL NOT NULL, name TEXT NOT NULL, target TEXT NOT NULL,
 device TEXT NOT NULL, base_model TEXT NOT NULL, adapter TEXT NOT NULL,
 status TEXT NOT NULL, stage TEXT NOT NULL DEFAULT '', actor TEXT NOT NULL DEFAULT '',
 directory TEXT NOT NULL DEFAULT '', seq INTEGER NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '',
 progress TEXT, activity TEXT, plan TEXT NOT NULL, workflow TEXT NOT NULL, engine TEXT NOT NULL,
 start_step INTEGER NOT NULL, result TEXT
);
CREATE INDEX IF NOT EXISTS by_state ON runs(status,created);
CREATE INDEX IF NOT EXISTS by_time ON runs(created DESC);
CREATE INDEX IF NOT EXISTS by_branch ON runs(workflow,target);
CREATE TABLE IF NOT EXISTS submissions (
 id TEXT PRIMARY KEY REFERENCES runs(id), data TEXT NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
 run TEXT NOT NULL REFERENCES runs(id), seq INTEGER NOT NULL, created REAL NOT NULL,
 kind TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY (run, seq)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS by_kind ON events(run,kind,seq);
CREATE TABLE IF NOT EXISTS positions (
 run TEXT NOT NULL REFERENCES runs(id), stage TEXT NOT NULL, position INTEGER NOT NULL,
 PRIMARY KEY(run,stage)
);
CREATE TABLE IF NOT EXISTS options (key TEXT PRIMARY KEY, value TEXT NOT NULL);
PRAGMA user_version=1;
"""


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def decode(row):
    require(row is not None, "找不到该任务", status=404, code="missing")
    info = dict(row)
    for k in ("progress", "activity", "plan", "result"):
        if info.get(k):
            info[k] = json.loads(info[k])
    return info


def append(db, key, kind, data):
    seq = db.execute("SELECT seq FROM runs WHERE id=?", (key,)).fetchone()[0] + 1
    now = time.time()
    db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (key, seq, now, kind, dump(data)))
    db.execute("UPDATE runs SET updated=?,seq=? WHERE id=?", (now, seq, key))


def status(db, key, state, **values):
    assert values.keys() <= {"stage", "directory", "error", "result", "actor", "activity"}
    if "result" in values:
        values["result"] = dump(values["result"])
    fields = {"status": state, **values}
    db.execute(
        "UPDATE runs SET " + ",".join(k + "=?" for k in fields) + " WHERE id=?", (*fields.values(), key)
    )
    append(db, key, "status", {k: v for k, v in fields.items() if k not in ("actor", "result")})


def owned(db, key, actor):
    row = db.execute("SELECT status,stage,seq FROM runs WHERE id=? AND actor=?", (key, actor)).fetchone()
    require(row and row["status"] in LIVE and actor, "监管记录已过期", status=409)
    return row


class Store:
    def __init__(self, home, *, initialize=True):
        self.home = plain_path(home)
        self.path = plain_path(home / "runs.sqlite3")
        self.closing = False
        self.operation = ""
        if initialize:
            with self.connection() as db:
                require(db.execute("PRAGMA user_version").fetchone()[0] in (0, 1), "任务库来自更高版本")
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(_SCHEMA + INDEXES)
            plain_path(home / "jobs").mkdir(exist_ok=True)

    @contextmanager
    def connection(self, write=False):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        finally:
            db.close()

    def submitted(self, request, digest, db=None):
        if db is None:
            with self.connection() as conn:
                return self.submitted(request, digest, conn)
        row = db.execute("SELECT id,digest FROM runs WHERE request=?", (request,)).fetchone()
        if row:
            require(row["digest"] == digest, "同一提交编号不能更改内容", code="conflict", status=409)
            return row["id"]
        return None

    def active_count(self, db=None):
        """Count queued and running work without loading any task's plan or events."""
        if db is None:
            with self.connection() as conn:
                return self.active_count(conn)
        return db.execute("SELECT count(*) FROM runs WHERE " + _BUSY).fetchone()[0]

    @contextmanager
    def idle_operation(self, name):
        """Serialize admission with enqueue without keeping SQLite locked during I/O."""
        admitted = False
        try:
            with self.connection(True) as db:
                active = self.active_count(db)
                require(not active and not self.closing, "有训练或排队任务，或服务正在退出，请在空闲时重试", status=409)
                require(not self.operation, f"正在{self.operation}，请稍后重试", status=409)
                self.operation = name
                admitted = True
            yield
        finally:
            # A failed SQLite commit must not leave admissions blocked forever.
            if admitted:
                self.operation = ""

    def enqueue(self, request, digest, record):
        cfg = record["config"]
        identity = record["identity"]
        with self.connection(True) as db:
            if existing := self.submitted(request, digest, db):
                return existing
            require(not self.closing, "本地服务正在停止，不再接收任务", status=409)
            require(not self.operation, f"正在{self.operation}，请结束后再提交训练", status=409)
            key = uuid.uuid4().hex
            now = time.time()
            db.execute(
                """INSERT INTO runs(id,request,digest,created,updated,name,target,device,base_model,
              adapter,status,plan,workflow,engine,start_step) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    key,
                    request,
                    digest,
                    now,
                    now,
                    cfg["output"]["name"],
                    record["target"],
                    cfg["runtime"]["device"],
                    cfg["components"]["base_model"],
                    cfg["components"]["adapter"],
                    "queued",
                    dump(record["plan"]),
                    record["flow"]["id"],
                    identity["engine"],
                    record.get("start_step", 0),
                ),
            )
            db.execute("INSERT INTO submissions VALUES(?,?,?)", (key, dump(record), fingerprint(record)))
            append(db, key, "status", {"status": "queued"})
            return key

    def snapshot(self, key):
        with self.connection() as db:
            row = db.execute("SELECT * FROM submissions WHERE id=?", (key,)).fetchone()
        require(row, "找不到快照", status=404)
        record = json.loads(row["data"])
        require(row["digest"] == fingerprint(record), "任务快照损坏")
        return record

    def get(self, key):
        with self.connection() as db:
            return decode(db.execute(f"SELECT {PUBLIC},result FROM runs WHERE id=?", (key,)).fetchone())

    def page(self, limit=30, offset=0, *, active=False, workflow=None, target=None):
        filters = [_BUSY] if active else []
        params = []
        if workflow is not None:
            filters.append("workflow=?")
            params.append(workflow)
        if target is not None:
            filters.append("target=?")
            params.append(target)
        where = ("WHERE " + " AND ".join(filters)) if filters else ""
        with self.connection() as db:
            rows = db.execute(
                f"SELECT {PUBLIC} FROM runs {where} ORDER BY rowid DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            return {
                "runs": [decode(r) for r in rows],
                "paused": self.paused(db),
                "total": db.execute("SELECT count(*) FROM runs " + where, params).fetchone()[0],
                "active": self.active_count(db),
            }

    def events(self, key, after=0, limit=100, *, before=0, metrics=False, compact=False):
        where = " AND kind='progress'" if metrics else ""
        op, order, cursor = ("<", "DESC", before) if before else (">", "ASC", after)
        with self.connection() as db:
            records = db.execute(
                f"SELECT seq,created,kind,data FROM events WHERE run=? AND seq{op}? {where} "
                f"ORDER BY seq {order} LIMIT ?",
                (key, cursor, limit),
            )
            rows = []
            for seq, created, kind, raw in records:
                row = {"seq": seq, "time": created, "event": kind, **json.loads(raw)}
                rows.append(compact_event(row) if compact else row)
        if before:
            rows.reverse()
        return rows

    def paused(self, db):
        return bool(db.execute("SELECT 1 FROM options WHERE key='paused' AND value='1'").fetchone())

    def pause(self, flag):
        with self.connection(True) as db:
            require(not self.closing, "本地服务正在停止", status=409)
            db.execute("INSERT OR REPLACE INTO options VALUES('paused',?)", ("1" if flag else "0",))

    def shutdown(self, expected):
        """Close admission and stop only runs the user actually confirmed."""
        with self.connection(True) as db:
            rows = db.execute(
                "SELECT id,status FROM runs WHERE status IN ('starting','running','stopping','verifying','queued')"
            ).fetchall()
            require(
                isinstance(expected, list)
                and all(isinstance(key, str) for key in expected)
                and set(expected) == {r["id"] for r in rows},
                "活动任务已变化，请检查清单后重新确认",
                status=409,
            )
            if rows:
                db.execute("INSERT OR REPLACE INTO options VALUES('paused','1')")
            for row in rows:
                if row["status"] in ("starting", "running"):
                    status(db, row["id"], "stopping")
            self.closing = True

    def control(self, key, op):
        with self.connection(True) as db:
            row = db.execute("SELECT status FROM runs WHERE id=?", (key,)).fetchone()
            require(row, "找不到任务", status=404)
            state = row[0]
            if op == "cancel":
                require(
                    state in ("queued", "canceled"), "任务已被领取，请查看最新状态并选择正常停止", status=409
                )
                if state == "queued":
                    status(db, key, "canceled")
            else:
                require(
                    op == "stop" and state in ("starting", "running", "stopping", "stopped"),
                    "此任务不可停止，请刷新状态",
                    status=409,
                )
                if state in ("starting", "running"):
                    status(db, key, "stopping")

    def schedule(self):
        with self.connection() as db:
            row = db.execute("""SELECT id,device,updated,actor,status FROM runs WHERE status IN
             ('starting','running','stopping','verifying') ORDER BY rowid LIMIT 1""").fetchone()
            if not row and not self.paused(db):
                row = db.execute(
                    "SELECT id,device,status FROM runs WHERE status='queued' ORDER BY rowid LIMIT 1"
                ).fetchone()
            return dict(row) if row else None

    def claim(self, key):
        with self.connection(True) as db:
            row = db.execute(
                f"SELECT id,status FROM runs WHERE {_BUSY} ORDER BY rowid LIMIT 1"
            ).fetchone()
            if self.paused(db) or not row or row["id"] != key or row["status"] != "queued":
                return None
            actor = uuid.uuid4().hex
            status(db, key, "starting", actor=actor, stage="prepare")
            return actor

    def cursor(self, key):
        with self.connection() as db:
            row = db.execute("SELECT seq,status FROM runs WHERE id=?", (key,)).fetchone()
            require(row, "没有此任务", status=404)
            return row["seq"], row["status"]

    def state(self, key):
        with self.connection() as db:
            return db.execute("SELECT status FROM runs WHERE id=?", (key,)).fetchone()[0]

    def begin_stage(self, key, actor, stage, **extra):
        with self.connection(True) as db:
            if owned(db, key, actor)["status"] == "stopping":
                return False
            status(db, key, "running", stage=stage, activity=None, **extra)
            return True

    def verifying(self, key, actor):
        with self.connection(True) as db:
            owned(db, key, actor)
            status(db, key, "verifying", stage="verify")

    def finish(self, key, actor, state, message="", report=None):
        assert state in FINAL
        with self.connection(True) as db:
            owned(db, key, actor)
            status(db, key, state, error=message[:3000], result=report, actor="")
