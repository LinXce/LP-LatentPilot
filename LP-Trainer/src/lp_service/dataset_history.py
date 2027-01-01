"""Immutable resource recipes. Workflows and tasks keep their own detached copies."""

import json

from .errors import require
from .library_sets import unpack

_SCHEMA = """
CREATE TABLE IF NOT EXISTS dataset_history (
 item TEXT NOT NULL, revision INTEGER NOT NULL, name TEXT NOT NULL, updated INTEGER NOT NULL,
 payload TEXT NOT NULL, PRIMARY KEY(item, revision)
) WITHOUT ROWID;
"""


def initialize(db):
    db.executescript(_SCHEMA)


def archive(db, key, revision):
    db.execute("""INSERT OR IGNORE INTO dataset_history(item,revision,name,updated,payload)
               SELECT id,revision,name,updated,payload FROM library
               WHERE id=? AND kind='dataset' AND revision=?""", (key, revision))


def remove(db, key):
    db.execute("DELETE FROM dataset_history WHERE item=?", (key,))


def versions(store, key, revision=0):
    with store.connection() as db:
        if revision:
            row = db.execute("SELECT name,revision,updated,payload FROM dataset_history WHERE item=? AND revision=?",
                             (key, revision)).fetchone()
            require(row is not None, "未找到此数据集版本，请刷新后重试", status=404)
            result = {**dict(row), "id": key, "kind": "dataset", "payload": json.loads(row["payload"])}
            unpack(result)
            return result
        rows = db.execute("SELECT name,revision,updated FROM dataset_history WHERE item=? "
                          "ORDER BY revision DESC LIMIT 100", (key,)).fetchall()
        return {"items": [dict(row) for row in rows]}
