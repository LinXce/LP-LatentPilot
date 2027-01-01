"""Persistent jobs with an immutable submission and ordered, bounded reads."""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

from lp_trainer.files import fingerprint, plain_path

from .errors import require
from . import run_management as management
from .measurements import INDEXES
from .measurements import compact as compact_event
from .output_location import project_output, rebase_history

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
CREATE INDEX IF NOT EXISTS by_forecast ON runs(base_model,adapter,device,created DESC)
 WHERE status IN ('succeeded','stopped');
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
CREATE TABLE IF NOT EXISTS live_controls (
 run TEXT PRIMARY KEY REFERENCES runs(id), info TEXT NOT NULL, command TEXT
);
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
    if state in FINAL:
        db.execute("DELETE FROM live_controls WHERE run=?", (key,))
        db.execute("DELETE FROM queue_order WHERE run=?", (key,))
        db.execute("INSERT OR IGNORE INTO run_completions(run) VALUES(?)", (key,))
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
        self._operation = ("", "")
        if initialize:
            with self.connection() as db:
                require(db.execute("PRAGMA user_version").fetchone()[0] in (0, 1), "任务库来自更高版本")
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(_SCHEMA + INDEXES + management.SCHEMA)
            binding = project_output(self.home)
            if binding:
                with self.connection(True) as db:
                    rebase_history(db, binding)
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
        require(not db.execute("SELECT 1 FROM retired_runs WHERE request=?", (request,)).fetchone(),
                "本次提交已被处理，相关历史记录已删除。不会重新入队。", code="removed", status=410)
        return None

    def active_count(self, db=None):
        """Count queued and running work without loading any task's plan or events."""
        if db is None:
            with self.connection() as conn:
                return self.active_count(conn)
        return db.execute("SELECT count(*) FROM runs WHERE " + _BUSY).fetchone()[0]

    @property
    def operation(self):
        return self._operation[0]

    @property
    def exit_operation(self):
        # Publish a label and its review ID as one immutable snapshot. This
        # is independent of queue counts, ordering and resume semantics.
        name, key = self._operation
        return {"name": name, "id": key} if key else None

    @contextmanager
    def idle_operation(self, name, *, confirm_exit=False):
        """Serialize admission with enqueue without keeping SQLite locked during I/O."""
        admitted = False
        try:
            with self.connection(True) as db:
                active = self.active_count(db)
                require(not active and not self.closing, "有训练或排队任务，或服务正在退出，请在空闲时重试", status=409)
                require(not self.operation, f"正在{self.operation}，请稍后重试", status=409)
                self._operation = (name, uuid.uuid4().hex if confirm_exit else "")
                admitted = True
            yield
        finally:
            # A failed SQLite commit must not leave admissions blocked forever.
            if admitted:
                self._operation = ("", "")

    def enqueue(self, request, digest, record, *, estimate=None):
        return self.enqueue_many(request, digest, [record], estimates=[estimate])[0]

    def submitted_batch(self, request, digest, size, db=None):
        if db is None:
            with self.connection() as conn:
                conn.execute("BEGIN")
                return self.submitted_batch(request, digest, size, conn)
        first = self.submitted(request, digest, db)
        if not first:
            return None
        # ':' cannot occur in a client request_id. The first run reserves the
        # external ID against both single and batch submissions.
        keys = [first] + [self.submitted(f"{request}:{i}", digest, db) for i in range(1, size)]
        require(all(keys), "批量任务记录不完整，请核对本地队列", status=409)
        return keys

    def enqueue_many(self, request, digest, records, *, estimates=None):
        with self.connection(True) as db:
            if existing := self.submitted_batch(request, digest, len(records), db):
                return existing
            require(not self.closing, "本地服务正在停止，不再接收任务", status=409)
            require(not self.operation, f"正在{self.operation}，请结束后再提交训练", status=409)
            return [self._insert(db, request if i == 0 else f"{request}:{i}", digest, record,
                                 estimates[i] if estimates else None)
                    for i, record in enumerate(records)]

    @staticmethod
    def _insert(db, request, digest, record, estimate):
        cfg = record["config"]
        identity = record["identity"]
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
        if estimate:
            db.execute("INSERT INTO queue_order(run,estimate) VALUES(?,?)", (key, estimate))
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
            db.execute("BEGIN")
            row = decode(db.execute(f"SELECT {PUBLIC},result FROM runs WHERE id=?", (key,)).fetchone())
            management.annotations(db, [row])
            if row["status"] == "running" and row["stage"] == "train":
                info = db.execute("SELECT info FROM live_controls WHERE run=?", (key,)).fetchone()
                if info:
                    row["live"] = json.loads(info[0])
            return row

    def page(self, limit=30, offset=0, *, active=False, workflow=None, target=None, sampling=False,
             starred=False, history=False, search="", notices=None, managed=False):
        fields = PUBLIC
        filters = [_BUSY] if active else []
        params = []
        if starred:
            filters.append(management.MARKED)
        if history:
            filters.append("NOT (" + _BUSY + ")")
        if search:
            filters.append(management.SEARCH)
            params.extend([search] * 4)
        if sampling:
            # The picker needs no training plans, detailed progress or artifact reports.
            fields = "id, name, base_model, adapter, created, directory, status"
            filters.append("status IN ('succeeded','stopped','interrupted','failed')")
        if workflow is not None:
            filters.append("workflow=?")
            params.append(workflow)
        if target is not None:
            filters.append("target=?")
            params.append(target)
        where = ("WHERE " + " AND ".join(filters)) if filters else ""
        with self.connection() as db:
            # Rows, queue counts and pause state must describe one point in time.
            db.execute("BEGIN")
            rows = db.execute(
                f"SELECT {fields} FROM runs {where} ORDER BY rowid DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            items = [decode(r) for r in rows]
            extra = {}
            if active and (operation := self.exit_operation):
                extra["operation"] = operation
            if not sampling and (managed or starred or history or search):
                management.annotations(db, items)
            if managed:
                extra["history_revision"] = db.execute("SELECT coalesce(max(rowid),0) FROM retired_runs").fetchone()[0]
                head = db.execute(f"SELECT id,status FROM runs WHERE {_BUSY} ORDER BY {management.CURRENT} LIMIT 1").fetchone()
                extra["head"] = dict(head) if head else None
                if not head:
                    extra["last_finished"] = management.latest(db)
            if notices is not None:
                extra["notices"] = management.completions(db, notices)
            if starred and not sampling:
                # A favorite can still be training or waiting in the queue.
                # Compute both counts in the same filtered scan and snapshot.
                variables = ",".join("?" for _ in FINAL)
                total, removable = db.execute(
                    f"SELECT count(*),count(*) FILTER (WHERE status IN ({variables})) FROM runs {where}",
                    (*FINAL, *params),
                ).fetchone()
                extra["deletable_count"] = removable
            else:
                total = db.execute("SELECT count(*) FROM runs " + where, params).fetchone()[0]
                if history and not sampling:
                    extra["deletable_count"] = total
            return {
                **extra, "runs": items,
                "paused": self.paused(db),
                "total": total,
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

    def shutdown(self, expected, *, queued=None, operation_id=None):
        """Close admission and stop only runs the user actually confirmed."""
        admitted = False
        try:
            with self.connection(True) as db:
                require(not self.closing, "本地服务正在停止", status=409)
                # A completed operation is safe to leave. A replacement, even
                # of the same type, always requires a new confirmation.
                if operation := self.exit_operation:
                    require(operation_id == operation["id"],
                            f"正在{operation['name']}，请重新确认是否停止并退出", status=409)
                rows = db.execute(f"SELECT id,status FROM runs WHERE {_BUSY}").fetchall()
                require(
                    isinstance(expected, list)
                    and all(isinstance(key, str) for key in expected)
                    and len(expected) == len(rows)
                    and set(expected) == {r["id"] for r in rows},
                    "活动任务已变化，请检查清单后重新确认",
                    status=409,
                )
                # A dispatcher may claim a queued job without changing its ID.
                # Older v1 clients only provided the ID list.
                if queued is not None:
                    require(type(queued) is int and queued == sum(row["status"] == "queued" for row in rows),
                            "排队状态已变化，请检查清单后重新确认", status=409)
                if rows:
                    db.execute("INSERT OR REPLACE INTO options VALUES('paused','1')")
                for row in rows:
                    if row["status"] in ("starting", "running"):
                        status(db, row["id"], "stopping")
                # Block enqueues before the write lock is released. Only this
                # request can reopen admission if its commit rolls back.
                self.closing = admitted = True
        except BaseException:
            if admitted:
                self.closing = False
            raise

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
            db.execute("BEGIN")
            row = db.execute("""SELECT id,device,updated,actor,status FROM runs WHERE status IN
             ('starting','running','stopping','verifying') ORDER BY rowid LIMIT 1""").fetchone()
            if not row and not self.paused(db):
                row = db.execute(
                    f"SELECT id,device,status FROM runs WHERE status='queued' ORDER BY {management.ORDER} LIMIT 1"
                ).fetchone()
            return dict(row) if row else None

    def claim(self, key):
        with self.connection(True) as db:
            row = db.execute(
                f"SELECT id,status FROM runs WHERE {_BUSY} ORDER BY {management.CURRENT} LIMIT 1"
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

    def confirm_plan(self, key, actor, plan, start_step):
        """Publish the checked execution plan without rewriting the submission."""
        with self.connection(True) as db:
            row = owned(db, key, actor)
            require(row["status"] in ("running", "stopping") and row["stage"] in ("prepare", "cache-latents"),
                    "只能在准备阶段确认训练计划", status=409)
            old = json.loads(db.execute("SELECT plan FROM runs WHERE id=?", (key,)).fetchone()[0])
            for field in ("total_steps", "total_epochs", "steps_per_epoch"):
                require(plan[field] > 0 and (old[field] == plan[field] or (old.get("pending") and not old[field])),
                        "模型补齐后训练计划与预检不一致，请重新预检", status=409)
            require(0 <= start_step < plan["total_steps"], "续训步数超出训练计划")
            db.execute("UPDATE runs SET plan=?,start_step=? WHERE id=?", (dump(plan), start_step, key))
            append(db, key, "plan", {"plan": plan, "start_step": start_step})

    def finish(self, key, actor, state, message="", report=None):
        assert state in FINAL
        with self.connection(True) as db:
            owned(db, key, actor)
            status(db, key, state, error=message[:3000], result=report, actor="")
