"""Artifacts are selected by run-scoped opaque IDs, never by client-supplied paths."""

import hashlib
import io
import json
import re
from pathlib import Path

from fastapi.responses import FileResponse, Response
from PIL import Image

from lp_trainer.files import fingerprint, plain_path, read_json, sha256

from .errors import Problem, require
from .output_location import matches_run, output_parent, project_output
from .store import FINAL

FOLDERS = ("checkpoints", "exports", "samples")
_PNG = re.compile(r"step_([0-9]+)-([0-9]+)-seed_([0-9]+)\.png")


def item_path(directory, group, rel):
    parts = rel.split("/") if isinstance(rel, str) else []
    require(
        len(parts) == 2
        and parts[0] == group
        and parts[1] not in ("", ".", "..")
        and not any(c in parts[1] for c in "\\:\0"),
        "产物位置无效",
    )
    file = plain_path(directory.joinpath(*parts))
    require(file.parent == directory / group, "产物位置不属于该任务")
    return file


def picture(key, path, step, index):
    name = _PNG.fullmatch(path.name)
    require(name and step == int(name[1]) and index == int(name[2]) - 1, "样图名称或编号不符")
    require(path.stat().st_size <= 96 * 2**20, "样图文件过大")
    payload = path.read_bytes()
    with Image.open(io.BytesIO(payload)) as image:
        meta = json.loads(image.info.get("lp_trainer", "{}"))
        require(
            isinstance(meta, dict)
            and meta.get("run_id") == key
            and meta.get("step") == step
            and meta.get("seed") == int(name[3])
            and image.format == "PNG"
            and image.size == (meta.get("width"), meta.get("height")),
            "样图元数据不匹配",
        )
        image.verify()
    result = {
        k: meta.get(k) for k in ("width", "height", "seed", "ema", "epoch", "iterations", "sampler")
    }
    if meta.get("manual") and isinstance(meta.get("prompt"), str):
        result.update(manual=True, prompt=meta["prompt"][:16384])
    return result, payload


def identify(key, group, record, digest):
    return fingerprint([key, group, record["path"], digest])[:32]


def seal(key, directory, report):
    """Seal only entries the engine verified. Never promote a partial export."""
    for group in FOLDERS:
        for item in report[group]:
            path = item_path(directory, group, item["path"])
            if group == "samples":
                meta, payload = picture(key, path, item["step"], item["index"])
                item.update(meta)
                digest = hashlib.sha256(payload).hexdigest()
            elif group == "exports":
                digest = read_json(plain_path(path.with_suffix(".json")))["sha256"]
            else:
                path = plain_path(path / "manifest.json")
                digest = sha256(path)
            item.update(id=identify(key, group, item, digest), sha256=digest, bytes=path.stat().st_size)
    return report


def root(store, row):
    require(row["directory"], "尚未分配输出目录", status=404)
    folder = plain_path(Path(row["directory"]))
    record = store.snapshot(row["id"])
    expected = Path(record["config"]["output"]["parent"])
    if folder.parent != expected:
        expected = output_parent(record, project_output(store.home))
        require(folder.parent == expected and matches_run(folder, row["id"]),
                "迁移后的输出目录缺失或与原任务不匹配", status=409)
    require(folder.parent == expected and folder.is_dir(), "任务输出目录不再可用", status=409)
    return folder


def sample_record(store, key, data):
    """Verify once per committed image. Requests never rescan earlier PNGs."""
    try:
        row = store.get(key)
        directory = root(store, row)
        item = {k: data[k] for k in ("step", "index", "path")}
        seal(key, directory, {"samples": [item], "checkpoints": [], "exports": []})
        return item
    except (OSError, ValueError, KeyError, TypeError, SyntaxError):
        return None


def catalog(store, key):
    row = store.get(key)
    report = row.get("result") or {}
    result = {group: report.get(group, []) for group in FOLDERS}
    result.update(
        integrity=report.get("integrity", "pending"),
        issues=report.get("issues", []),
        warnings=report.get("warnings", []),
        metrics=report.get("metrics", {}),
        documents=report.get("documents", []),
    )
    if row["status"] in FINAL or not row["directory"]:
        return result
    with store.connection() as db:
        events = db.execute(
            "SELECT data FROM events WHERE run=? AND kind='sample' ORDER BY seq DESC LIMIT 128", (key,)
        ).fetchall()
    samples = []
    for row in reversed(events):
        data = json.loads(row[0])
        if data.get("artifact"):
            samples.append(data["artifact"])
        else:
            result["warnings"].append("有样图尚未通过核验")
    result["samples"] = samples
    return result


def source(store, key, artifact, groups=FOLDERS):
    listing = catalog(store, key)
    for group in groups:
        for item in listing[group]:
            if item.get("id") != artifact:
                continue
            path = item_path(root(store, store.get(key)), group, item["path"])
            file = plain_path(path / "manifest.json") if group == "checkpoints" else path
            require(
                file.is_file()
                and file.stat().st_size == item["bytes"]
                and (group == "samples" or sha256(file) == item["sha256"]),
                "产物丢失或内容发生变化，请重新核验",
                status=409,
            )
            return group, item, path
    raise Problem("没有找到此任务的已核验产物", status=404)


def register(app, store):
    @app.get("/api/v1/runs/{key}/artifacts")
    def listing(key: str):
        return catalog(store, key)

    @app.get("/api/v1/runs/{key}/artifacts/{artifact}")
    def content(key: str, artifact: str):
        group, item, path = source(store, key, artifact, ("samples", "exports"))
        if group == "samples":
            _, data = picture(key, path, item["step"], item["index"])
            require(hashlib.sha256(data).hexdigest() == item["sha256"], "样图内容不匹配", status=409)
            return Response(data, media_type="image/png")
        return FileResponse(path, media_type="application/octet-stream", filename=path.name)
