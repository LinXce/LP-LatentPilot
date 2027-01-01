"""Rebuildable SQLite projections for JSON files. The row UUID is distinct from the graph id."""

import re
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass

from lp_trainer.files import UserError, atomic_file, plain_path

from . import workflow_files as files
from . import workflow_location as location
from .errors import Problem, require
from .library_order import normalized, projection
from .store import dump

_FIELDS = ("file_path", "file_hash", "file_stamp", "graph_id", "file_title")
_INDEX = "id,name,revision,updated," + ",".join(_FIELDS)
_FILES = f"SELECT {_INDEX} FROM library WHERE kind='workflow' AND file_path IS NOT NULL"
_CONFLICT = "工作流已在其他窗口修改或移除，请刷新后再操作"


def _backup(store):
    # A separate read connection captures committed data including the WAL. The caller
    # holds BEGIN IMMEDIATE, so no other service or Agent can publish during migration.
    folder = plain_path(store.home / "backups")
    dest = folder / f"before-workflow-files-{time.time_ns()}.sqlite3"
    with atomic_file(dest, replace=False) as tmp:
        copy = sqlite3.connect(tmp)
        try:
            with store.connection() as source:
                source.backup(copy)
            require(copy.execute("PRAGMA quick_check").fetchone()[0] == "ok", "迁移前数据库备份校验失败")
        finally:
            copy.close()


@dataclass(frozen=True, slots=True)
class _Document:
    # Keep only a small projection during rebuilds, regardless of the graph size.
    graph_id: str
    title: str
    digest: str
    stamp: str
    info: dict
    updated: int


def _project(db, key, revision, name, relative, doc):
    parent = relative.rpartition("/")[0]
    summary = {**doc.info, "file": relative, "_keywords": normalized(parent)}
    order, terms = projection(name, summary)
    # The NOT NULL column is shared with model and dataset records. Never keep a second graph here.
    db.execute("""
        INSERT INTO library(id,kind,name,normalized,revision,updated,info,payload,
                            name_key,search_terms,index_revision,file_path,file_hash,file_stamp,graph_id,file_title)
        VALUES(?, 'workflow', ?, ?, ?, ?, ?, '{}', ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            name=excluded.name, normalized=excluded.normalized, revision=excluded.revision,
            updated=excluded.updated, info=excluded.info, payload='{}', name_key=excluded.name_key,
            search_terms=excluded.search_terms, index_revision=excluded.revision,
            file_path=excluded.file_path, file_hash=excluded.file_hash, file_stamp=excluded.file_stamp,
            graph_id=excluded.graph_id, file_title=excluded.file_title
        WHERE library.kind='workflow'
    """, (key, name, normalized(name), revision, doc.updated, dump(summary), order, terms, revision,
          relative, doc.digest, doc.stamp, doc.graph_id, doc.title))


def _label(relative, title, old):
    leaf = relative.rsplit("/", 1)[-1]
    if old and old["file_path"].rsplit("/", 1)[-1] == leaf:
        # After Explorer renames a file the embedded title may still be the old one.
        # Preserve its new display name on subsequent unrelated edits to the JSON.
        return title if title and title != old["file_title"] else old["name"]
    if title and leaf == files.filename(title):
        return title
    stem = leaf[:-len(files.SUFFIX)].strip()[:120]
    return stem if stem.isprintable() and normalized(stem) else (title or "工作流")


def _moves(missing, incoming):
    # Imports may share a graph id. First match byte-identical moves, then a unique
    # graph on both sides. Never bind an arbitrary copy based on directory order.
    moved = {}
    for attr, column in (("digest", "file_hash"), ("graph_id", "graph_id")):
        old, new = defaultdict(list), defaultdict(list)
        for path, row in missing.items():
            old[row[column]].append(path)
        for path, doc in incoming.items():
            if path not in moved:
                new[getattr(doc, attr)].append(path)
        for token, paths in new.items():
            if len(paths) == 1 and len(old[token]) == 1:
                moved[paths[0]] = missing.pop(old[token][0])
    return moved


def _distinct(db, name, key):
    candidate, n = name, 1
    while db.execute("SELECT 1 FROM library WHERE kind='workflow' AND normalized=? AND id<>?",
                     (normalized(candidate), key)).fetchone():
        n += 1
        tag = f" ({n})"
        candidate = name[:120 - len(tag)] + tag
    return candidate


class WorkflowIndex:
    def __init__(self, store, canvas=None):
        self.store = store
        self.canvas = canvas
        self.default = location.default_folder(store.home, canvas)
        with store.connection() as db:
            self.root, self.generation = location.load(db, store.home / "workflows")
        self._lock = threading.Lock()
        self.observed = False
        self.rewatch = None
        self.warning = ""

    def refresh_listing(self, query, offset):
        # Reconcile on opening/refresh and for stand-alone Agents. During an interactive
        # search the service observer maintains the index without rescanning per keypress.
        if not self.observed or (not query.strip() and not offset):
            self.sync()

    def prepare(self, db):
        columns = {r["name"] for r in db.execute("PRAGMA table_info(library)")}
        for field in _FIELDS:
            if field not in columns:
                db.execute(f"ALTER TABLE library ADD COLUMN {field} TEXT")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS workflow_paths ON library(file_path) "
                   "WHERE file_path IS NOT NULL")
        self.root, self.generation, self.upgrade = location.prepare(db, self.store.home, self.default)
        legacy = "kind='workflow' AND file_path IS NULL"
        if not db.execute(f"SELECT 1 FROM library WHERE {legacy} LIMIT 1").fetchone():
            return
        location.verify(db, self)
        _backup(self.store)
        # Keep ids, access times, revisions, and even inactive node values. An interrupted
        # migration reuses byte-identical files on the next run and never replaces other files.
        for (key,) in db.execute(f"SELECT id FROM library WHERE {legacy}").fetchall():
            row = db.execute("SELECT id,name,payload,revision,updated FROM library WHERE id=?", (key,)).fetchone()
            require(re.fullmatch("[a-f0-9]{32}", row["id"]), "旧工作流编号无效，已保留原始库")
            flow, info = files.decode(row["payload"].encode())
            flow["name"] = row["name"]
            data = files.encode(flow)
            parent = self.root / files.family(flow)
            target = plain_path(parent / files.filename(row["name"]))
            if target.exists() and (not target.is_file() or target.stat().st_size != len(data)
                                    or files.read_bytes(target) != data or db.execute(
                                        "SELECT 1 FROM library WHERE file_path=?",
                                        (target.relative_to(self.root).as_posix(),)).fetchone()):
                target = plain_path(parent / (row["id"] + files.SUFFIX))
            if not target.exists():
                files.write(target, data)
            require(files.read_bytes(target) == data, "迁移时目标已存在其他内容，原记录已保留")
            doc = _Document(flow["id"], row["name"], files.checksum(data), files.stamp(target.stat()),
                            info, row["updated"])
            _project(db, key, row["revision"], row["name"], target.relative_to(self.root).as_posix(), doc)

    def start(self):
        if self.upgrade:
            try:
                location.change(self, self.default, self.generation)
                return
            except (OSError, ValueError) as exc:
                self.warning = f"工作流未能迁入默认目录，原文件已保留。{exc}"
        if location.available(self.root):
            self.sync()

    def sync(self, *, force=""):
        """Stat files first. Parse only new or changed documents, outside the DB write lock."""
        with self._lock:
            with self.store.connection() as db:
                location.verify(db, self)
                rows = {r["file_path"]: dict(r) for r in db.execute(_FILES)}
            seen = dict(files.directory(self.root))
            missing = {k: r for k, r in rows.items() if k not in seen}
            changed = {}
            for relative, stamp in seen.items():
                old = rows.get(relative)
                if old and old["file_stamp"] == stamp and old["id"] != force:
                    continue
                try:
                    path = files.resolve(self.root, relative)
                    data = files.read_bytes(path)
                    flow, info = files.decode(data)
                    title = flow["name"].strip()
                    if len(title) > 120 or not title.isprintable() or not normalized(title):
                        title = ""
                    changed[relative] = _Document(flow["id"], title, files.checksum(data), stamp, info,
                                                  path.stat().st_mtime_ns // 1_000_000)
                except (Problem, OSError, UserError):
                    # A half-written or invalid file must never be rewritten, or break its neighbours.
                    continue
            if not missing and not changed:
                return
            with self.store.connection(True) as db:
                location.verify(db, self)
                # An independent Agent can commit while we scan. Only publish a consistent pass.
                current = {r["file_path"]: dict(r) for r in db.execute(_FILES)}
                if current != rows:
                    return
                moved = _moves(missing, {k: doc for k, doc in changed.items() if k not in rows})
                db.executemany("DELETE FROM library WHERE kind='workflow' AND file_path IS NOT NULL AND id=?",
                               [(r["id"],) for r in missing.values()])
                for relative, doc in changed.items():
                    old = rows.get(relative) or moved.get(relative)
                    if old and old["file_path"] == relative and old["file_hash"] == doc.digest:
                        db.execute("UPDATE library SET file_stamp=? WHERE id=?", (doc.stamp, old["id"]))
                        continue
                    key = old["id"] if old else uuid.uuid4().hex
                    name = _distinct(db, _label(relative, doc.title, old), key)
                    revised = old and (name != old["name"] or old["file_hash"] != doc.digest)
                    _project(db, key, old["revision"] + int(revised) if old else 1, name, relative, doc)

    def read(self, row):
        require(row["file_path"], "旧版条目仍在数据库中，请重启新版服务完成迁移", status=409, code="version")
        data = files.checked(files.resolve(self.root, row["file_path"]), row["file_hash"])
        flow, _ = files.decode(data)
        flow["name"] = row["name"]
        return flow

    def locate(self, key):
        self.sync()
        with self.store.connection() as db:
            row = db.execute("SELECT file_path FROM library WHERE kind='workflow' AND id=?", (key,)).fetchone()
        require(row and row["file_path"], "未找到对应的工作流文件，请刷新或先保存工作流",
                status=404, code="missing")
        path = files.resolve(self.root, row["file_path"])
        require(path.is_file(), "工作流文件不存在", status=404, code="missing")
        return path

    def save(self, db, key, revision, name, flow, info):
        location.verify(db, self)
        old = db.execute(_FILES + " AND id=?", (key,)).fetchone()
        require((old["revision"] if old else 0) == revision, _CONFLICT, status=409, code="conflict")
        previous = files.resolve(self.root, old["file_path"]) if old else None
        parent = previous.parent if previous else self.root / files.family(flow)
        target = previous if old and name == old["name"] else plain_path(parent / files.filename(name))
        if target != previous and target.exists():
            raise Problem(f"已有同名文件，文件名「{target.name}」已被占用，请换一个名称。原文件已保留",
                          status=409, code="duplicate")
        relative = target.relative_to(self.root).as_posix()
        data = files.encode(flow)
        # Reserve the unique display name and destination before touching any existing file.
        doc = _Document(flow["id"], name, files.checksum(data), "", info, time.time_ns() // 1_000_000)
        _project(db, key, revision + 1, name, relative, doc)
        files.publish(self.store.home, target, data, previous, old)
        db.execute("UPDATE library SET file_stamp=? WHERE id=?", (files.stamp(target.stat()), key))

    def remove(self, db, row):
        location.verify(db, self)
        require(row["file_path"], "旧版条目仍在数据库中，请重启新版服务完成迁移", status=409, code="version")
        previous = files.resolve(self.root, row["file_path"])
        files.publish(self.store.home, None, None, previous, row)
