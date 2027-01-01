"""Bounded, read-only training precedents for the current workflow branch."""

import json
import math
import os
from pathlib import Path

from lp_trainer.optimizer_spec import BNB_VERSION, EIGHT_BIT, OPTIMIZERS, bnb_version

from .bindings import assemble

# Bound the two pools independently before reading their frozen submissions.
# Keep the predicate for the existing by_forecast partial index.
_HISTORY = """
    WITH recent AS MATERIALIZED (
        SELECT id FROM runs WHERE base_model=:model AND adapter=:adapter AND device=:device
          AND status IN ('succeeded','stopped') AND status='succeeded' AND start_step=0
        ORDER BY created DESC, id DESC LIMIT 16
    ), starred AS MATERIALIZED (
        SELECT r.id FROM run_annotations a JOIN runs r ON r.id=a.run
        WHERE a.starred=1 AND r.base_model=:model AND r.adapter=:adapter AND r.device=:device
          AND r.status='succeeded' AND r.start_step=0
        ORDER BY r.created DESC, r.id DESC LIMIT 16
    ), pool AS MATERIALIZED (
        SELECT id FROM recent UNION SELECT id FROM starred
    )
    SELECT r.id, r.name, r.created, coalesce(a.starred,0) AS starred, s.digest AS snapshot_digest,
           json_extract(s.data, '$.config.data.directory') AS folder,
           json_extract(s.data, '$.config.data.resolution') AS resolution,
           json_extract(s.data, '$.config.data.megapixels') AS mp,
           json_extract(s.data, '$.config.data.resolutions') AS resolutions,
           coalesce(json_extract(s.data, '$.config.data.buckets'), 1) AS buckets,
           coalesce(json_extract(s.data, '$.config.data.bucket_step'), 0) AS bucket_step,
           json_extract(s.data, '$.config.data.validation_only') AS validation_only,
           json_extract(s.data, '$.config.data.recursive') AS recursive,
           (SELECT json_group_array(json_object(
               'directory', json_extract(sub.value, '$.directory'),
               'validation_only', coalesce(json_extract(sub.value, '$.validation_only'),
                                           json_extract(s.data, '$.config.data.validation_only')),
               'recursive', coalesce(json_extract(sub.value, '$.recursive'),
                                     json_extract(s.data, '$.config.data.recursive'))))
            FROM json_each(s.data, '$.config.data.subsets') sub WHERE sub.type='object') AS subsets,
           json_extract(s.data, '$.config.lora.dora') AS dora,
           json_extract(s.data, '$.config.training.optimizer') AS optimizer,
           json_extract(s.data, '$.config.training.learning_rate') AS lr,
           json_extract(s.data, '$.config.'||:adapter||'.rank') AS rank,
           json_extract(s.data, '$.config.'||:adapter||'.alpha') AS alpha,
           json_extract(r.result, '$.metrics.updated') AS steps
    FROM pool h JOIN submissions s ON s.id=h.id JOIN runs r ON r.id=h.id
    LEFT JOIN run_annotations a ON a.run=h.id
    WHERE json_valid(s.data) AND json_valid(r.result)
      AND coalesce(json_extract(s.data, '$.config.data.slider_mode'), 'off')='off'
      AND coalesce(json_array_length(s.data,'$.config.training.stages'),0)=0
      AND coalesce(json_array_length(s.data,'$.config.lora.groups'),0)=0
      AND coalesce(json_extract(s.data,'$.config.resume.weights'),'')=''
      AND coalesce(json_extract(s.data,'$.config.resume.state'),'')=''
      AND NOT EXISTS(SELECT 1 FROM events WHERE run=h.id AND kind='live')
    ORDER BY r.created DESC, r.id DESC
"""


def _directories(data):
    rows = data.get("subsets") or [data]
    if not isinstance(rows, list):
        return ()
    groups = []
    for row in rows:
        folder = row.get("directory") if isinstance(row, dict) else None
        if not isinstance(folder, str) or not os.path.isabs(folder):
            return ()
        groups.append((os.path.normcase(os.path.normpath(folder)),
                       bool(row.get("validation_only", data.get("validation_only", False))),
                       bool(row.get("recursive", data.get("recursive", False)))))
    return tuple(groups)


def matches(store, roots, branch, device):
    """Identify a local precedent by location, not by image contents or loss."""
    if (not branch.groups["subset"] or branch.groups["slider"] or branch.groups["train_stage"]
            or branch.groups["weights"] or branch.groups["layer_group"]):
        return []
    try:
        datasets = [assemble(branch, node, roots, {}) for node in branch.groups["subset"]]
        if any(not x.get("data.directory") or not Path(x["data.directory"]).is_dir() for x in datasets):
            return []
        folders = _directories({"subsets": [
            {"directory": x["data.directory"], "validation_only": x.get("data.validation_only"),
             "recursive": x.get("data.recursive", branch.fields["data.recursive"]["default"])}
            for x in datasets]})
        adapters = branch.groups["adapter"] or branch.groups["new_lora"]
        adapter = assemble(branch, adapters[0], roots, {}) if adapters else {}
        dora = bool(adapter.get("lora.dora"))
        data = assemble(branch, branch.groups["dataset"][0], roots, {})
    except (OSError, ValueError, IndexError):
        return []
    if not folders:
        return []
    resolution = data.get("data.resolution", branch.fields["data.resolution"]["default"])
    mp = data.get("data.megapixels", 0)
    sides = data.get("data.resolutions")
    reference_sizes = json.dumps(sides, separators=(",", ":")) if sides else None
    buckets = data.get("data.buckets", True)
    step = data.get("data.bucket_step", 0) if buckets else 0
    args = dict(model=branch.model, adapter=branch.method, device=device)
    with store.connection() as db:
        rows = db.execute(_HISTORY, args).fetchall()
    result = []
    eight_bit = None
    for row in rows:
        if (type(row["steps"]) is not int or row["steps"] < 1 or dora != bool(row["dora"])
                or row["optimizer"] not in OPTIMIZERS):
            continue
        if row["optimizer"] in EIGHT_BIT:
            if eight_bit is None:
                eight_bit = device == "cuda" and bnb_version() == BNB_VERSION
            if not eight_bit:
                continue
        old = dict(subsets=json.loads(row["subsets"]), directory=row["folder"],
                   validation_only=row["validation_only"], recursive=row["recursive"])
        if _directories(old) != folders:
            continue
        if row["buckets"] != buckets or row["bucket_step"] != step:
            continue
        if row["resolutions"] != reference_sizes:
            continue
        if (row["mp"] or 0) != mp or (not mp and not sides and row["resolution"] != resolution):
            continue
        item = dict(id=row["id"], name=row["name"], steps=row["steps"], optimizer=row["optimizer"],
                    created=row["created"], starred=bool(row["starred"]), snapshot_digest=row["snapshot_digest"])
        for field in ("rank", "alpha", "lr"):
            value = row[field]
            if type(value) in (int, float) and math.isfinite(value):
                item[field] = value
        result.append(item)
    return result
