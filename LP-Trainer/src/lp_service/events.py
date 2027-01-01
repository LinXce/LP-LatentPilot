"""Consume stage stdout once. Never use overlapping output journals to count steps."""

import json
import math

from .assets import sample_record
from .store import append, dump, owned

MAX_LINE = 262144
TRAIN = {
    "progress",
    "model_loading",
    "validating",
    "calibrating",
    "initializing",
    "training",
    "saving",
    "checkpoint",
    "checkpoint_retired",
    "export",
    "sample_progress",
    "sample_error",
    "sample",
    "completed",
}
ACTIVITY = {
    "cache",
    "model_loading",
    "cache_scan",
    "sample_progress",
    "sample",
    "saving",
    "checkpoint",
    "download",
    "model_verified",
    "training",
    "progress",
    "validating",
    "calibrating",
    "initializing",
    "export",
    "sample_error",
}


def _numbers(item, keys):
    return (isinstance(item, dict)
            and all(type(item.get(k)) in (int, float) and math.isfinite(item[k]) for k in keys))


def _metrics(data):
    if not _numbers(data, (k for k in ("grad_norm", "average_loss", "total_update_seconds", "elapsed_seconds")
                           if k in data)):
        return False
    if data.get("total_update_seconds", 0) < 0 or data.get("elapsed_seconds", 0) < 0:
        return False
    if "validation_loss" in data:
        if (not _numbers(data, ("validation_loss", "best_validation_loss", "validation_seconds"))
                or type(data.get("validation_examples")) is not int or data["validation_examples"] <= 0
                or type(data.get("best_validation_step")) is not int
                or not 0 < data["best_validation_step"] <= data["step"]
                or not isinstance(data.get("validation_id"), str) or len(data["validation_id"]) != 64
                or data.get("validation_step") != data["step"]):
            return False
    if "gradients" not in data:
        return True
    report = data["gradients"]
    if not isinstance(report, dict):
        return False
    layers, channels = report.get("layers"), report.get("channels")
    return (isinstance(layers, list) and 0 < len(layers) <= 1024
            and all(_numbers(row, ("grad", "weight", "change")) and type(row.get("layer")) is int
                    and row["layer"] >= -1 for row in layers)
            and isinstance(channels, list) and len(channels) <= 16
            and all(_numbers(row, ("norm", "ratio")) and type(row.get("channel")) is int
                    and row["channel"] >= 0 and isinstance(row.get("projection"), str)
                    and 0 < len(row["projection"]) <= 256 for row in channels))


def parse(line, key, stage, plan):
    if not line.startswith(b"[LP_EVENT] ") or len(line) > MAX_LINE:
        return None
    try:
        msg = json.loads(line[11:])
        if (
            not isinstance(msg, dict)
            or type(msg.get("v")) is not int
            or msg["v"] != 1
            or msg.get("run_id") != key
        ):
            return None
        kind = msg.get("event")
        if not isinstance(kind, str) or len(kind) > 64 or kind in ("status", "plan", "live"):
            return None
        allowed = (stage, "prepare") if stage == "cache-latents" else (stage,)
        if msg.get("stage", stage) not in allowed or (kind in TRAIN and stage != "train"):
            return None
        if kind == "model_loading":
            done, total = msg.get("completed"), msg.get("total")
            if type(done) is not int or type(total) is not int or not 0 <= done <= total or total < 1:
                return None
        if kind == "progress":
            if plan.get("pending"):
                return None
            if not all(
                type(msg.get(k)) is int and msg[k] > 0
                for k in ("step", "epoch", "total_steps", "total_epochs")
            ):
                return None
            if (
                msg["total_steps"] != plan["total_steps"]
                or msg["total_epochs"] != plan["total_epochs"]
                or msg["step"] > plan["total_steps"]
                or msg["epoch"] != (msg["step"] - 1) // plan["steps_per_epoch"] + 1
            ):
                return None
            if not _numbers(msg, ("loss", "lr", "it_per_sec", "eta_seconds")) or not _metrics(msg):
                return None
        data = {
            k: v
            for k, v in msg.items()
            if k not in {"run_id", "event", "v", "seq", "time", "stage_id", "token"}
        }
        data["stage"] = msg.get("stage", stage)
        dump(data).encode()
        return kind, data
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None


def collect(store, key, actor, stage, plan, stream, *, finished=False):
    last_error = ""
    while True:
        start = stream.tell()
        batch = []
        for _ in range(1000):
            cursor = stream.tell()
            line = stream.readline(MAX_LINE + 1)
            if not line:
                break
            if len(line) <= MAX_LINE and not line.endswith(b"\n") and not finished:
                stream.seek(cursor)
                break
            found = parse(line, key, stage, plan)
            if found:
                kind, data = found
                if kind == "sample":
                    data["artifact"] = sample_record(store, key, data)
                batch.append(found)
        if not batch and start == stream.tell():
            return last_error
        with store.connection(True) as db:
            current = owned(db, key, actor)
            db.execute("INSERT OR REPLACE INTO positions VALUES(?,?,?)", (key, stage, stream.tell()))
            active = current["stage"]
            latest = db.execute("SELECT progress FROM runs WHERE id=?", (key,)).fetchone()[0]
            step = json.loads(latest)["step"] if latest else 0
            for kind, data in batch:
                if stage == "train" and kind == "warning" and data.get("code") == "disk_guard":
                    # Do not start the next job on a nearly full volume, even if this save fails.
                    db.execute("INSERT OR REPLACE INTO options VALUES('paused','1')")
                if kind == "error":
                    last_error = str(data.get("message", ""))
                if kind == "stage" and data["stage"] != active:
                    active = data["stage"]
                    db.execute("UPDATE runs SET stage=? WHERE id=?", (active, key))
                if kind == "progress":
                    if data["step"] <= step:
                        continue
                    step = data["step"]
                    db.execute("UPDATE runs SET progress=? WHERE id=?", (dump(data), key))
                if kind in ACTIVITY:
                    db.execute("UPDATE runs SET activity=? WHERE id=?", (dump({"event": kind, **data}), key))
                append(db, key, kind, data)
        if not finished:
            return last_error


def recover_events(store, key, actor, directory):
    from lp_trainer.control import STAGES
    from lp_trainer.files import plain_path

    plan = store.get(key)["plan"]
    for stage in STAGES:
        path = plain_path(directory / (stage + ".log"))
        if not path.is_file():
            continue
        with store.connection() as db:
            row = db.execute(
                "SELECT position FROM positions WHERE run=? AND stage=?", (key, stage)
            ).fetchone()
        with path.open("rb") as log:
            if row:
                log.seek(row[0])
            collect(store, key, actor, stage, plan, log, finished=True)
