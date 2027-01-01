"""Persistent jobs with an immutable submission and ordered, bounded reads."""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

from lp_trainer.files import fingerprint, plain_path

from . import event_history, run_queries
from . import run_management as management
from .errors import require
from .measurements import INDEXES
from .output_location import project_output, rebase_history

# Keep the established imports for the service, local scripts and service tests.
LIVE = management.LIVE
FINAL = management.FINAL
_BUSY = management.BUSY
PUBLIC = run_queries.PUBLIC
decode = run_queries.decode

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


def append_batch(db, key, seq, records, *, stage=None, progress=None, activity=None):
    """Publish encoded events and the last visible state inside the caller's write transaction."""
    if not records:
        return
    rows = [(key, index, time.time(), kind, data) for index, (kind, data) in enumerate(records, seq + 1)]
    db.executemany("INSERT INTO events VALUES(?,?,?,?,?)", rows)
    _, last_seq, updated, _, _ = rows[-1]
    db.execute(
        """UPDATE runs SET updated=?,seq=?,stage=coalesce(?,stage),
           progress=coalesce(?,progress),activity=coalesce(?,activity) WHERE id=?""",
        (updated, last_seq, stage, progress, activity, key),
    )


def append(db, key, kind, data):
    seq = db.execute("SELECT seq FROM runs WHERE id=?", (key,)).fetchone()[0]
    append_batch(db, key, seq, [(kind, dump(data))])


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
            return run_queries.detail(db, key)

    def page(self, limit=30, offset=0, *, active=False, workflow=None, target=None, sampling=False,
             starred=False, history=False, search="", notices=None, managed=False, compact=False):
        with self.connection() as db:
            # Rows, counts, notices and pause state describe one committed snapshot.
            db.execute("BEGIN")
            result = run_queries.page(
                db, limit, offset, active=active, workflow=workflow, target=target,
                sampling=sampling, starred=starred, history=history, search=search,
                notices=notices, managed=managed, compact=compact,
            )
            if active and (operation := self.exit_operation):
                result["operation"] = operation
            result["paused"] = self.paused(db)
            if active and workflow is None and target is None and not (sampling or starred or history or search):
                result["active"] = result["total"]
            else:
                result["active"] = self.active_count(db)
            return result

    def events(self, key, after=0, limit=100, *, before=0, metrics=False, compact=False):
        with self.connection() as db:
            return event_history.rows(db, key, after, limit, before=before, metrics=metrics, compact=compact)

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
            row = db.execute(
                f"SELECT id,device,updated,actor,status FROM runs WHERE {management.RUNNING} ORDER BY rowid LIMIT 1"
            ).fetchone()
            if not row and not self.paused(db):
                row = db.execute(
                    f"SELECT id,device,status FROM runs WHERE status='queued' ORDER BY {management.ORDER} LIMIT 1"
                ).fetchone()
            return dict(row) if row else None

    def claim(self, key):
        with self.connection(True) as db:
            row = run_queries.head(db)
            if self.paused(db) or not row or row["id"] != key or row["status"] != "queued":
                return None
            actor = uuid.uuid4().hex
            status(db, key, "starting", actor=actor, stage="prepare")
            return actor

    def cursor(self, key):
        with self.connection() as db:
            return event_history.cursor(db, key)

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
