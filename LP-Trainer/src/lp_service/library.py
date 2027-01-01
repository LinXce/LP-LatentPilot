"""Named, explicitly saved Canvas records. No changes to job or resource ownership."""

import json
import sqlite3
import threading
import time
import uuid

from fastapi import Query

from . import library_content as content
from .errors import Problem, require
from .library_sets import normalized, pack, path_issues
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
_COLUMNS = "id,kind,name,revision,updated,info"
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
    def __init__(self, store, roots):
        self.store = store
        self.roots = roots
        self.checking = threading.Lock()
        with store.connection() as db:
            db.executescript(_SCHEMA)

    def listing(self, kind, q="", offset=0):
        require(kind in _TYPES, "不支持的资源类型")
        where = "kind=?"
        args = [kind]
        if term := normalized(q):
            where += (" AND (instr(normalized,?)>0 OR instr(json_extract(info,'$._keywords'),?)>0 "
                      "OR instr(json_extract(info,'$.base_model'),?)>0)")
            args.extend([term] * 3)
        with self.store.connection() as db:
            db.execute("BEGIN")
            rows = db.execute(f"SELECT {_COLUMNS} FROM library WHERE {where} "
                              "ORDER BY updated DESC,rowid DESC LIMIT ? OFFSET ?", (*args, _PAGE, offset)).fetchall()
            count = db.execute(f"SELECT count(*) FROM library WHERE {where}", args).fetchone()[0]
        return {"items": [_record(row) for row in rows], "total": count, "limit": _PAGE}

    def read(self, key):
        with self.store.connection() as db:
            item = _record(db.execute(f"SELECT {_COLUMNS},payload FROM library WHERE id=?", (key,)).fetchone())
        # Missing paths must not trap a user in a broken record. Leave it editable.
        issues = path_issues(self.roots, item)
        return {**item, "issues": issues}

    def save(self, body):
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
        try:
            with self.store.connection(True) as db:
                values = (name, normalized(name), revision + 1, time.time_ns() // 1_000_000, dump(info), encoded, key, kind)
                if updating:
                    if kind != "workflow" and "collection" not in body:
                        previous = db.execute("SELECT info FROM library WHERE id=? AND kind=? AND revision=?",
                                              (key, kind, revision)).fetchone()
                        require(not previous or "groups" not in json.loads(previous["info"]),
                                "请用支持路径组的新版画布编辑此条目", status=409, code="conflict")
                    _changed(db.execute(
                        "UPDATE library SET name=?,normalized=?,revision=?,updated=?,info=?,payload=? "
                        "WHERE id=? AND kind=? AND revision=?", (*values, revision)))
                else:
                    db.execute("INSERT INTO library(name,normalized,revision,updated,info,payload,id,kind) "
                               "VALUES(?,?,?,?,?,?,?,?)", values)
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
                offset: int = Query(default=0, ge=0, le=2**31 - 1)):
        return library.listing(kind, q, offset)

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
