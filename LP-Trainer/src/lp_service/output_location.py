"""Project-relative history locations. Never rewrite a submitted snapshot or an external grant."""

import json
from pathlib import Path

from lp_trainer.files import fingerprint, plain_path, read_json

from .errors import require
from .paths import data_root


def matches_run(folder, key):
    """A folder name alone is not proof that a copied run is the original job."""
    try:
        manifest = plain_path(folder / "resolved.json")
        return (manifest.is_file() and manifest.stat().st_size <= 4 * 2**20
                and read_json(manifest).get("run_id") == key)
    except (OSError, ValueError, RecursionError):
        return False


def project_output(home, items=None):
    project = data_root(home)
    if project == home:
        return None
    if items is None:
        registry = plain_path(home / "resources.json")
        if not registry.is_file():
            return None
        items = read_json(registry)
    base = project / "output"
    for key, grant in items.items():
        if (grant.get("project") is True and grant["role"] == "output" and grant["id"] == key
                and Path(grant["path"]) == base):
            return "@" + key, base
    return None


def output_parent(record, binding):
    original = Path(record["config"]["output"]["parent"])
    if binding is None:
        return original
    # Resolve only the submitted output node, not an unused branch, a same-named
    # directory or a separately authorized folder under the old output tree.
    owner = record.get("sources", {}).get("output.parent")
    node = next((n for n in record["flow"].get("nodes", ()) if n["id"] == owner), None)
    ref = node and node.get("params", {}).get("output.parent")
    if not isinstance(ref, str):
        return original
    grant, _, suffix = ref.partition("/")
    if grant != binding[0]:
        return original
    parts = suffix.split("/") if suffix else []
    require(all(p not in ("", ".", "..") and "\\" not in p and ":" not in p for p in parts)
            and original.is_absolute() and original.parts[-len(parts)-1:] == ("output", *parts),
            "任务快照中的项目输出位置不匹配", status=409)
    return binding[1].joinpath(*parts)


def rebase_history(db, binding):
    """Rebuild only the mutable directory column, once per project location."""
    if not binding:
        return
    location = str(binding[1])
    last = db.execute("SELECT value FROM options WHERE key='project_output'").fetchone()
    if last and last[0] == location:
        return
    rows = db.execute("""SELECT id,directory FROM runs WHERE directory!='' AND
                         status IN ('succeeded','failed','stopped','canceled','interrupted')""").fetchall()
    for key, raw in rows:
        folder = Path(raw)
        if folder.is_relative_to(binding[1]):
            continue
        row = db.execute("SELECT data,digest FROM submissions WHERE id=?", (key,)).fetchone()
        if not row:
            continue
        try:
            record = json.loads(row[0])
            if fingerprint(record) != row[1]:
                continue
            parent = output_parent(record, binding)
        except (KeyError, TypeError, ValueError, RecursionError):
            # A damaged job must not prevent access to unrelated jobs.
            continue
        if parent.is_relative_to(binding[1]) and folder.name not in ("", ".", ".."):
            db.execute("UPDATE runs SET directory=? WHERE id=?", (str(parent / folder.name), key))
    db.execute("INSERT OR REPLACE INTO options VALUES('project_output',?)", (location,))
