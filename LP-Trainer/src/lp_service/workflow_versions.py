"""Manual workflow history. Only the file is authoritative for the current workflow."""

import json
import time

from . import library_content
from .errors import Problem, require
from .store import dump

_FIELDS = "number,name,revision,created,note"
_PAGE = 50


def initialize(db):
    # Index sync can temporarily unlink a library row while processing a move.
    # Only an explicit remove should discard the user's versions.
    db.execute("""
        CREATE TABLE IF NOT EXISTS workflow_versions (
          item TEXT NOT NULL, number INTEGER NOT NULL, name TEXT NOT NULL, revision INTEGER NOT NULL,
          created INTEGER NOT NULL, note TEXT NOT NULL, payload TEXT NOT NULL,
          PRIMARY KEY(item,number)
        ) WITHOUT ROWID
    """)


def remove(db, key):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='workflow_versions'").fetchone():
        db.execute("DELETE FROM workflow_versions WHERE item=?", (key,))


def save(library, key, revision, body):
    note, flow = body.get("note", ""), body.get("payload")
    require(isinstance(note, str) and len(note) <= 240 and (not note or note.isprintable()),
            "版本备注最多 240 个可见字符")
    note = note.strip()
    item = library.read(key)
    require(item["kind"] == "workflow", "请选择已保存的工作流")
    try:
        library_content.validate(library.roots, "workflow", flow)
        require(flow["id"] == item["payload"]["id"], "工作流标识不匹配，请另存为独立工作流后再创建版本")
        encoded = dump({**flow, "name": item["name"]})
        require(len(encoded.encode()) <= 2**21, "版本内容超过 2 MiB")
    except Problem:
        raise
    except (ValueError, OverflowError, TypeError, RecursionError) as exc:
        raise Problem("版本内容无效") from exc

    with library.store.connection(True) as db:
        require(item["revision"] == revision and db.execute(
            "SELECT 1 FROM library WHERE kind='workflow' AND id=? AND revision=? AND graph_id=?",
            (key, revision, flow["id"])).fetchone(),
            "本地工作流已更新，请重新打开后再创建版本", status=409, code="conflict")
        last = db.execute(f"SELECT {_FIELDS},payload FROM workflow_versions WHERE item=? "
                          "ORDER BY number DESC LIMIT 1", (key,)).fetchone()
        if last and last["note"] == note and last["payload"] == encoded:
            return {k: last[k] for k in _FIELDS.split(",")} | {"unchanged": True}
        number = last["number"] + 1 if last else 1
        created = time.time_ns() // 1_000_000
        db.execute("INSERT INTO workflow_versions(item,number,name,revision,created,note,payload) "
                   "VALUES(?,?,?,?,?,?,?)", (key, number, item["name"], revision, created, note, encoded))
        return dict(number=number, name=item["name"], revision=revision, created=created, note=note)


def versions(store, key, number=0, before=0):
    with store.connection() as db:
        db.execute("BEGIN")
        require(db.execute("SELECT 1 FROM library WHERE kind='workflow' AND id=?", (key,)).fetchone(),
                "未找到本地工作流", status=404, code="missing")
        if number:
            row = db.execute(f"SELECT {_FIELDS},payload FROM workflow_versions WHERE item=? AND number=?",
                             (key, number)).fetchone()
            require(row is not None, "未找到该版本", status=404, code="missing")
            return dict(row) | {"payload": json.loads(row["payload"])}
        rows = db.execute(f"SELECT {_FIELDS} FROM workflow_versions WHERE item=? AND number<? "
                          "ORDER BY number DESC LIMIT ?", (key, before or 2**53, _PAGE + 1)).fetchall()
        return {"items": [dict(r) for r in rows[:_PAGE]], "more": len(rows) > _PAGE}
