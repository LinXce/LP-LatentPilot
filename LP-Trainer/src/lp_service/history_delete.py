"""Two-phase deletion of finished training history. Never remove files on disk."""

import re

from lp_trainer.files import fingerprint

from .errors import require
from .retained_source import binding
from .run_management import MARKED, SEARCH
from .store import FINAL

_CHANGED = "历史记录、收藏或备注已变化，请刷新后重新选择"
_FIELDS = """SELECT id,name,created,status,coalesce(a.revision,0) AS revision,
  coalesce(a.starred,0) AS starred FROM runs LEFT JOIN run_annotations a ON a.run=runs.id
  WHERE status IN (""" + ",".join("?" for _ in FINAL) + ")"


def _keys(keys):
    require(isinstance(keys, list) and all(isinstance(k, str) and re.fullmatch("[0-9a-f]{32}", k)
                                           for k in keys) and len(set(keys)) == len(keys), "请提供不重复的任务编号")
    return keys


def _chunks(keys):
    # Stay below the variable limit on older SQLite builds, including Windows.
    for offset in range(0, len(keys), 400):
        group = keys[offset:offset + 400]
        yield group, ",".join("?" for _ in group)


def _rows(db, selection):
    require(isinstance(selection, dict), "请指定要删除的历史记录")
    if set(selection) == {"ids"}:
        keys = _keys(selection["ids"])
        require(keys, "请至少选择一项历史记录")
        found = []
        for group, variables in _chunks(keys):
            found.extend(db.execute(_FIELDS + f" AND id IN ({variables}) ORDER BY runs.rowid DESC", (*FINAL, *group)))
        require(len(found) == len(keys), "仅可删除仍存在且已结束的任务，请刷新后重新选择",
                code="history_changed", status=409)
        return found

    require(set(selection) == {"all", "search", "starred", "exclude"} and selection["all"] is True
            and type(selection["starred"]) is bool, "请明确全选范围")
    search = selection["search"]
    require(isinstance(search, str) and len(search) <= 120 and "\0" not in search, "搜索内容无效")
    excluded = set(_keys(selection["exclude"]))
    sql = _FIELDS + (" AND " + MARKED if selection["starred"] else "")
    params = list(FINAL)
    if search := search.strip():
        sql += " AND " + SEARCH
        params.extend([search] * 4)
    rows = []
    for row in db.execute(sql + " ORDER BY runs.rowid DESC", params):
        if row["id"] in excluded:
            excluded.remove(row["id"])
        else:
            rows.append(row)
    require(not excluded, _CHANGED, code="history_changed", status=409)
    require(rows, "当前范围内没有可删除的已结束任务", code="history_changed", status=409)
    return rows


def _review(db, selection, expected=None):
    rows = _rows(db, selection)
    digest = fingerprint([selection, [(r["id"], r["status"], r["revision"]) for r in rows]])
    require(expected is None or digest == expected, _CHANGED, code="history_changed", status=409)
    return {
        "ids": [r["id"] for r in rows], "digest": digest,
        "starred": sum(r["starred"] for r in rows),
        "examples": [{k: r[k] for k in ("id", "name", "created", "status")} for r in rows[:3]],
    }


def preview(store, selection):
    with store.connection() as db:
        db.execute("BEGIN")
        return _review(db, selection)


def remove(store, body):
    require(set(body) == {"selection", "confirm"} and isinstance(body["confirm"], str)
            and re.fullmatch("[0-9a-f]{64}", body["confirm"]), "删除前需要核对所选历史记录")
    selection, expected = body["selection"], body["confirm"]
    # Compile minimal origin bindings under a read snapshot, before taking the
    # SQLite writer slot. Terminal submissions and their sealed reports are fixed.
    with store.connection() as db:
        db.execute("BEGIN")
        keys = _review(db, selection, expected)["ids"]
        retained = []
        for group, variables in _chunks(keys):
            query = f"""SELECT r.id,request,directory,status,plan,result,device,s.data,s.digest
                FROM runs r LEFT JOIN submissions s ON s.id=r.id WHERE r.id IN ({variables})"""
            retained.extend((row["id"], row["request"], *binding(row)) for row in db.execute(query, group))
    with store.connection(True) as db:
        require(not store.closing, "本地服务正在退出", status=409)
        _review(db, selection, expected)
        db.executemany("INSERT INTO retired_runs(run,request,binding,digest) VALUES(?,?,?,?)", retained)
        # Immutable request reservations prevent a late retry from starting a
        # second training, even when only one member of a batch was removed.
        for group, variables in _chunks(keys):
            for table, column in (("events", "run"), ("positions", "run"), ("live_controls", "run"),
                                  ("submissions", "id"), ("runs", "id")):
                db.execute(f"DELETE FROM {table} WHERE {column} IN ({variables})", group)
        # run_annotations, run_completions and queue_order use ON DELETE CASCADE.
        revision = db.execute("SELECT max(rowid) FROM retired_runs").fetchone()[0]
        return {"deleted": len(keys), "revision": revision}


def register(app, store):
    @app.post("/api/v1/runs/history/preview-delete")
    def preview_delete(body: dict):
        return preview(store, body)

    @app.post("/api/v1/runs/history/delete")
    def delete_confirmed(body: dict):
        return remove(store, body)
