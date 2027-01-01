"""Bounded, independent metric windows for the current UI. Raw events stay intact."""

import json

# The data column always comes from store.dump with no space before the colon.
# Index only measured steps, so an old validation is cheap to find on a long run.
_MARKS = {"gradients": "gradients", "validation": "validation_loss"}
_CONDITIONS = {
    name: f"""kind='progress' AND instr(data, '"{key}":') > 0""" for name, key in _MARKS.items()
}
INDEXES = "\n".join(
    f"CREATE INDEX IF NOT EXISTS measured_{name} ON events(run,seq) WHERE {condition};"
    for name, condition in _CONDITIONS.items()
)


def compact(row):
    # Use a fresh decoded dict. The full table can always be retrieved by its seq.
    if row.get("event", "progress") != "progress":
        return row
    values = row.pop("gradients", None)
    if values and isinstance(values, dict):
        row["gradient_layers"] = len(values.get("layers", []))
    return row


def curve(rows):
    """Project historical pages to plotted values, without per-layer data or side queries."""
    keys = ("seq", "step", "loss", "validation_loss", "grad_norm", "lr", "it_per_sec", "images_per_sec")
    return [{k: row[k] for k in keys if k in row} for row in rows]


def earlier(store, key, rows, limit):
    if not rows or len(rows) < limit:
        return {}
    boundary = rows[0]["seq"]
    extra = {}
    with store.connection() as db:
        for name, condition in _CONDITIONS.items():
            tag = "gradient_layers" if name == "gradients" else "validation_loss"
            count = limit - sum(tag in row for row in rows)
            if count <= 0:
                continue
            # Store compact metadata only for the preceding steps. No gradients
            # need to cross the local API until someone expands a layer table.
            found = []
            for seq, raw in db.execute(
                f"SELECT seq, data FROM events INDEXED BY measured_{name} "
                f"WHERE run=? AND seq<? AND {condition} ORDER BY seq DESC LIMIT ?",
                (key, boundary, count),
            ):
                point = compact(json.loads(raw))
                if tag not in point:
                    continue
                if name == "gradients":
                    point = {k: point[k] for k in ("step", tag)}
                found.append({"seq": seq, **point})
            if found:
                extra[name] = found[::-1]
    return extra
