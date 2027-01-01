"""Named, explicitly saved Canvas records. No changes to job or resource ownership."""

import json
import sqlite3
import threading
import time
import uuid

from fastapi import Query

from . import library_content as content
from .errors import Problem, require
from .library_order import normalized, prepare, projection, selection
from .library_sets import pack, path_issues
from .store import dump

_SCHEMA = """
CREATE TABLE IF NOT EXISTS library (
 id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, normalized TEXT NOT NULL,
 revision INTEGER NOT NULL, updated INTEGER NOT NULL, info TEXT NOT NULL, payload TEXT NOT NULL,
 UNIQUE (kind,normalized)
);
CREATE INDEX IF NOT EXISTS by_library_kind ON library(kind,updated DESC);
"""
_TYPES = ("model", "dataset", "workflow")
_COLUMNS = "id,kind,name,revision,updated,accessed,info,substr(name_key,1,1) AS initial"
_PAGE = 50


def _record(row):
    require(row is not None, "未找到资源库条目，请刷新", status=404, code="missing")
    item = dict(row)
    item["info"] = json.loads(item["info"])
    item["info"].pop("_keywords", None)
    if "payload" in item:
        item["payload"] = json.loads(item["payload"])
    return item


def _version(body):
    key, revision = body.get("id"), body.get("revision")
    require(isinstance(key, str) and len(key) == 32 and type(revision) is int and 0 < revision < 2**53,
            "请指定有效的条目和版本")
    return key, revision


def _changed(cursor):
    require(cursor.rowcount == 1, "条目已在其他窗口修改或移除，请刷新后再操作", status=409, code="conflict")


class Library:
    def __init__(self, store, roots, *, initialize=True):
        self.store = store
        self.roots = roots
        self.checking = threading.Lock()
        if not initialize:
            # An Agent attaches to a Canvas workspace without creating or migrating it.
            require(store.path.is_file(), "请先启动一次桌面端以初始化资源库", code="workspace")
            with store.connection() as db:
                require(db.execute("PRAGMA user_version").fetchone()[0] == 1
                        and "index_revision" in {r["name"] for r in db.execute("PRAGMA table_info(library)")},
                        "资源库版本不兼容，请先用匹配的桌面端打开", code="version")
            return
        with store.connection() as db:
            db.executescript(_SCHEMA)
        with store.connection(True) as db:
            prepare(db)

    def listing(self, kind, q="", offset=0, *, sort="updated", direction="", focus=""):
        require(kind in _TYPES, "不支持的资源类型")
        where, args, order = selection(kind, q, sort, direction)
        with self.store.connection() as db:
            db.execute("BEGIN")
            count = db.execute(f"SELECT count(*) FROM library WHERE {where}", args).fetchone()[0]
            # A renamed or newly saved item can land anywhere in alphabetical order.
            # Find its page within this same read transaction, without fetching payloads.
            if focus and count > _PAGE:
                rank = db.execute(
                    f"SELECT pos FROM (SELECT id,row_number() OVER (ORDER BY {order})-1 AS pos "
                    f"FROM library WHERE {where}) WHERE id=?", (*args, focus),
                ).fetchone()
                if rank:
                    offset = rank["pos"] // _PAGE * _PAGE
            rows = db.execute(f"SELECT {_COLUMNS} FROM library WHERE {where} "
                              f"ORDER BY {order} LIMIT ? OFFSET ?", (*args, _PAGE, offset)).fetchall()
        return {"items": [_record(row) for row in rows], "total": count, "limit": _PAGE, "offset": offset}

    def visit(self, body):
        # An explicit user action only. Auto-preview and preflight GETs remain read-only.
        key, revision = _version(body)
        with self.store.connection(True) as db:
            stamp = time.time_ns() // 1_000_000
            _changed(db.execute("UPDATE library SET accessed=? WHERE id=? AND revision=?",
                                (stamp, key, revision)))
        return {"accessed": stamp}

    def read(self, key):
        with self.store.connection() as db:
            item = _record(db.execute(f"SELECT {_COLUMNS},payload FROM library WHERE id=?", (key,)).fetchone())
        # Missing paths must not trap a user in a broken record. Leave it editable.
        issues = path_issues(self.roots, item)
        return {**item, "issues": issues}

    def check_name(self, kind, name, exclude=""):
        """Early feedback for previews. The unique index still decides any save race."""
        with self.store.connection() as db:
            found = db.execute("SELECT id FROM library WHERE kind=? AND normalized=? AND id<>?",
                               (kind, normalized(name), exclude)).fetchone()
        require(found is None, "已有同名条目，请换一个名称或在原条目中编辑", code="duplicate", status=409)

    def save(self, body, *, restoring=False):
        kind, name, payload = body.get("kind"), body.get("name"), body.get("payload")
        require(kind in _TYPES and isinstance(name, str), "请选择类型并输入名称")
        name = name.strip()
        require(0 < len(name) <= 120 and name.isprintable() and normalized(name), "名称需要 1 到 120 个可见字符")
        updating = "id" in body or "revision" in body
        key, revision = _version(body) if updating else (uuid.uuid4().hex, 0)
        if kind == "workflow" and isinstance(payload, dict):
            payload = {**payload, "name": name}
        try:
            # Validate outside the write transaction, especially on a slow disk.
            if "collection" in body:
                envelope, info = pack(self.roots, kind, body["collection"])
                if "payload" in body:
                    group = envelope["collection"]
                    require(group["entries"][group["primary"]]["params"] == payload, "默认参数与路径组不匹配")
                encoded = dump(envelope)
            else:
                info = content.validate(self.roots, kind, payload)
                encoded = dump(payload)
            require(len(encoded.encode()) <= 2**21, "条目内容超过 2 MiB")
        except (Problem, OSError):
            raise
        except (ValueError, OverflowError, TypeError, RecursionError) as exc:
            raise Problem(f"资源内容无效 {exc}") from exc
        order, terms = projection(name, info)
        try:
            with self.store.connection(True) as db:
                values = (name, normalized(name), revision + 1, time.time_ns() // 1_000_000, dump(info),
                          encoded, order, terms, revision + 1, key, kind)
                if updating:
                    if not restoring and kind != "workflow" and "collection" not in body:
                        previous = db.execute("SELECT info FROM library WHERE id=? AND kind=? AND revision=?",
                                              (key, kind, revision)).fetchone()
                        require(not previous or "groups" not in json.loads(previous["info"]),
                                "请用支持路径组的新版画布编辑此条目", status=409, code="conflict")
                    _changed(db.execute(
                        "UPDATE library SET name=?,normalized=?,revision=?,updated=?,info=?,payload=?,"
                        "name_key=?,search_terms=?,index_revision=? "
                        "WHERE id=? AND kind=? AND revision=?", (*values, revision)))
                else:
                    db.execute("INSERT INTO library(name,normalized,revision,updated,info,payload,"
                               "name_key,search_terms,index_revision,id,kind) VALUES(?,?,?,?,?,?,?,?,?,?,?)", values)
                row = db.execute(f"SELECT {_COLUMNS} FROM library WHERE id=?", (key,)).fetchone()
        except sqlite3.IntegrityError as exc:
            raise Problem("已有同名条目，请换一个名称或在原条目中编辑", status=409, code="duplicate") from exc
        return _record(row)

    def remove(self, body):
        with self.store.connection(True) as db:
            _changed(db.execute("DELETE FROM library WHERE id=? AND revision=?", _version(body)))
        return {"removed": True}

    def inspect(self, body):
        require(self.checking.acquire(blocking=False), "正在检查其他资源，请稍后重试", status=409)
        try:
            return content.inspect(self.roots, body.get("kind"), body.get("payload"))
        except Problem:
            raise
        except (ValueError, TypeError, OverflowError) as exc:
            raise Problem(str(exc)) from exc
        finally:
            self.checking.release()


def register(app, store, roots):
    library = Library(store, roots)

    @app.get("/api/v1/library")
    def listing(kind: str, q: str = Query(default="", max_length=120),
                offset: int = Query(default=0, ge=0, le=2**31 - 1),
                sort: str = "updated", direction: str = "", focus: str = Query(default="", max_length=32)):
        return library.listing(kind, q, offset, sort=sort, direction=direction, focus=focus)

    @app.post("/api/v1/library/visit")
    def visit(body: dict):
        return library.visit(body)

    @app.get("/api/v1/library/{key}")
    def entry(key: str):
        return library.read(key)

    @app.post("/api/v1/library/reference")
    def reference(body: dict):
        return {"ref": content.reference(roots, body.get("field"), body.get("path"))}

    @app.post("/api/v1/library/save")
    def save(body: dict):
        return library.save(body)

    @app.post("/api/v1/library/remove")
    def remove(body: dict):
        return library.remove(body)

    @app.post("/api/v1/library/inspect")
    def inspect(body: dict):
        return library.inspect(body)
