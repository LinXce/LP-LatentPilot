"""Named, explicitly saved Canvas records. No changes to job or resource ownership."""

import json
import re
import sqlite3
import threading
import time
import uuid

from fastapi import Query, Request

from . import dataset_history, workflow_shell, workflow_versions
from . import library_content as content
from .errors import Problem, require
from .library_order import COLUMNS, PAGE_SIZE, normalized, page, prepare, projection, selection
from .library_sets import pack, path_issues
from .presets import prompt_filter
from .store import dump
from .workflow_index import WorkflowIndex

_SCHEMA = """
CREATE TABLE IF NOT EXISTS library (
 id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, normalized TEXT NOT NULL,
 revision INTEGER NOT NULL, updated INTEGER NOT NULL, info TEXT NOT NULL, payload TEXT NOT NULL,
 UNIQUE (kind,normalized)
);
CREATE INDEX IF NOT EXISTS by_library_kind ON library(kind,updated DESC);
"""
_TYPES = ("model", "dataset", "workflow", "preset")


def can_open_folder():
    return workflow_shell.available()


def _record(row):
    require(row is not None, "未找到资源库条目，请刷新", status=404, code="missing")
    item = dict(row)
    item["info"] = json.loads(item["info"])
    item["info"].pop("_keywords", None)
    if "payload" in item and item["kind"] != "workflow":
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
    def __init__(self, store, roots, *, initialize=True, canvas=None):
        self.store = store
        self.roots = roots
        self.checking = threading.Lock()
        if not initialize:
            require(store.path.is_file(), "请先启动一次桌面端以初始化资源库", code="workspace")
        self.workflows = WorkflowIndex(store, canvas)
        if not initialize:
            # An Agent attaches to a Canvas workspace without creating or migrating it.
            with store.connection() as db:
                require(db.execute("PRAGMA user_version").fetchone()[0] == 1
                        and {"index_revision", "file_path", "file_title"} <= {
                            r["name"] for r in db.execute("PRAGMA table_info(library)")},
                        "资源库版本不兼容，请先用匹配的桌面端打开", code="version")
            return
        with store.connection() as db:
            db.executescript(_SCHEMA)
            dataset_history.initialize(db)
            workflow_versions.initialize(db)
        with store.connection(True) as db:
            prepare(db)
            self.workflows.prepare(db)
        self.workflows.start()

    def listing(self, kind, q="", offset=0, *, sort="updated", direction="", focus="", node_kind="", paired=False):
        require(kind in _TYPES, "不支持的资源类型")
        query = selection(kind, q, sort, direction, paired=paired, node_kind=node_kind)
        if kind == "workflow":
            self.workflows.refresh_listing(q, offset)
        with self.store.connection() as db:
            db.execute("BEGIN")
            match = prompt_filter(q) if node_kind == "prompts" and q.strip() else None
            rows, count, offset = page(db, query, offset, focus, prompt_match=match)
        return {"items": [_record(row) for row in rows], "total": count, "limit": PAGE_SIZE, "offset": offset}

    def dataset_choices(self):
        """Lightweight names and references only. Recheck the chosen item on use."""
        with self.store.connection() as db:
            records = db.execute(
                "SELECT id,revision,name,payload FROM library WHERE kind='dataset' "
                "ORDER BY coalesce(accessed,updated) DESC,id")
            choices = []
            for row in records:
                try:
                    payload = json.loads(row["payload"])
                    group = payload.get("collection") if payload.get("format") == 2 else None
                    if group and group.get("paired"):
                        continue
                    entries = group["entries"] if group else [{"params": payload}]
                    for index, entry in enumerate(entries):
                        ref = entry["params"]["data.directory"]
                        if isinstance(ref, str) and ref:
                            choices.append(dict(id=row["id"], revision=row["revision"], name=row["name"],
                                                index=index, ref=ref,
                                                entry=entry["name"] if len(entries) > 1 else ""))
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
            return choices

    def visit(self, body):
        # An explicit user action only. Auto-preview and preflight GETs remain read-only.
        key, revision = _version(body)
        with self.store.connection(True) as db:
            stamp = time.time_ns() // 1_000_000
            _changed(db.execute("UPDATE library SET accessed=? WHERE id=? AND revision=?",
                                (stamp, key, revision)))
        return {"accessed": stamp}

    def read(self, key):
        for refresh in (False, True):
            if refresh:
                self.workflows.sync(force=key)
            with self.store.connection() as db:
                row = db.execute(f"SELECT {COLUMNS},payload,file_path,file_hash FROM library WHERE id=?",
                                 (key,)).fetchone()
            item = _record(row)
            del item["file_path"], item["file_hash"]
            if item["kind"] != "workflow":
                break
            try:
                item["payload"] = self.workflows.read(row)
                break
            except Problem:
                if refresh:
                    raise
        # Missing paths must not trap a user in a broken record. Leave it editable.
        issues = path_issues(self.roots, item)
        return {**item, "issues": issues}

    def check_name(self, kind, name, exclude=""):
        """Early feedback for previews. The unique index still decides any save race."""
        if kind == "workflow":
            self.workflows.sync()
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
        if kind in ("workflow", "preset") and isinstance(payload, dict):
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
        if kind == "workflow":
            self.workflows.sync()
        try:
            with self.store.connection(True) as db:
                values = (name, normalized(name), revision + 1, time.time_ns() // 1_000_000, dump(info),
                          encoded, order, terms, revision + 1, key, kind)
                if kind == "workflow":
                    self.workflows.save(db, key, revision, name, payload, info)
                elif updating:
                    if kind == "dataset":
                        dataset_history.archive(db, key, revision)
                    if not restoring and "collection" not in body:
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
                row = db.execute(f"SELECT {COLUMNS} FROM library WHERE id=?", (key,)).fetchone()
        except sqlite3.IntegrityError as exc:
            raise Problem("已有同名条目，请换一个名称或在原条目中编辑", status=409, code="duplicate") from exc
        return _record(row)

    def remove(self, body):
        key, revision = _version(body)
        with self.store.connection(True) as db:
            row = db.execute("SELECT id,file_path,file_hash FROM library WHERE id=? AND revision=? "
                             "AND kind='workflow'", (key, revision)).fetchone()
            _changed(db.execute("DELETE FROM library WHERE id=? AND revision=?", (key, revision)))
            dataset_history.remove(db, key)
            if row:
                workflow_versions.remove(db, key)
                self.workflows.remove(db, row)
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


def register(app, store, roots, *, canvas=None):
    library = Library(store, roots, canvas=canvas)

    @app.post("/api/v1/library/open-folder")
    def open_folder(body: dict, request: Request):
        # Never accept a path, filename or shell operation from the client.
        key = body.get("id")
        require(set(body) == {"id"} and isinstance(key, str) and re.fullmatch("[0-9a-f]{32}", key)
                and not request.query_params, "请指定已保存的工作流编号")
        require(can_open_folder(), "当前系统无法打开本地文件夹", status=403)
        require(not store.closing, "服务正在退出", status=409)
        path = library.workflows.locate(key)
        try:
            workflow_shell.reveal(path)
        except OSError as exc:
            raise Problem("无法在资源管理器中选中工作流文件，请确认文件存在后重试", status=409) from exc
        return {"opened": True}

    @app.get("/api/v1/library")
    def listing(kind: str, q: str = Query(default="", max_length=120),
                offset: int = Query(default=0, ge=0, le=2**31 - 1),
                sort: str = "updated", direction: str = "", focus: str = Query(default="", max_length=32),
                node_kind: str = Query(default="", max_length=96), paired: bool = False):
        return library.listing(kind, q, offset, sort=sort, direction=direction, focus=focus,
                               node_kind=node_kind, paired=paired)

    @app.post("/api/v1/library/visit")
    def visit(body: dict):
        return library.visit(body)

    @app.post("/api/v1/library/workflow-links")
    def workflow_links(body: dict):
        from .workflow_links import links

        return links(store, roots, body)

    @app.get("/api/v1/library/dataset-choices")
    def dataset_choices():
        return {"items": library.dataset_choices()}

    @app.get("/api/v1/library/{key}")
    def entry(key: str):
        return library.read(key)

    @app.get("/api/v1/library/{key}/dataset-versions")
    def versions(key: str, revision: int = Query(default=0, ge=0, le=2**53 - 1)):
        return dataset_history.versions(store, key, revision)

    @app.get("/api/v1/library/{key}/workflow-versions")
    def list_versions(key: str, number: int = Query(default=0, ge=0, le=2**53 - 1),
                      before: int = Query(default=0, ge=0, le=2**53 - 1)):
        return workflow_versions.versions(store, key, number, before)

    @app.post("/api/v1/library/workflow-versions")
    def save_version(body: dict):
        return workflow_versions.save(library, *_version(body), body)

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

    return library
