"""Artifacts are selected by run-scoped opaque IDs, never by client-supplied paths."""

import hashlib
import io
import json
import re
from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, Response
from PIL import Image

from lp_trainer.artifacts import Archive, inspect_only
from lp_trainer.checkpoint import state_header
from lp_trainer.components.flow import FAST_MODES
from lp_trainer.files import fingerprint, plain_path, read_json, sha256
from lp_trainer.report import resume_candidate

from . import workflow_shell
from .errors import Problem, require
from .output_files import current_files, item_path
from .output_location import matches_run, output_parent, project_output
from .store import FINAL

FOLDERS = ("checkpoints", "exports", "samples")
_PNG = re.compile(r"step_([0-9]+)-([0-9]+)-seed_([0-9]+)\.png")


def picture(key, path, step, index, *, expected=None):
    name = _PNG.fullmatch(path.name)
    require(name and step == int(name[1]) and index == int(name[2]) - 1, "样图名称或编号不符")
    require(path.stat().st_size <= 96 * 2**20, "样图文件过大")
    payload = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(payload).hexdigest() == expected, "样图内容不匹配，请刷新后重试", status=409)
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


def root(store, row, *, confirm=False):
    require(row["directory"], "尚未分配输出目录", status=404)
    folder = plain_path(Path(row["directory"]))
    record = store.snapshot(row["id"])
    expected = Path(record["config"]["output"]["parent"])
    relocated = folder.parent != expected
    if relocated:
        expected = output_parent(record, project_output(store.home))
    require(folder.parent == expected and folder.is_dir(), "任务输出目录不再可用", status=409)
    # A path may be reused even without moving the project. Keep legacy
    # directory actions for older records without a marker or managed files.
    if (relocated or confirm or (row.get("status") in FINAL
            and (record.get("documents") or (folder / "resolved.json").exists()))):
        require(matches_run(folder, row["id"]), "输出目录与原任务不匹配，请检查目录和 resolved.json",
                code="output_unconfirmed", status=409)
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


def _accelerated_archive(store, row):
    try:
        archive = Archive.open(root(store, row))
        if (archive.run_id == row["id"] and archive.target == row["plan"]["total_steps"]
                and archive.config["runtime"].get("compute_mode") in FAST_MODES):
            return archive
    except (ValueError, OSError, TypeError, KeyError, AttributeError):
        pass
    return None


def _current_checkpoint(archive, item):
    """Recheck a header only if it belongs to a previously verified artifact."""
    try:
        folder = item_path(archive.directory, "checkpoints", item["path"])
        manifest = plain_path(folder / "manifest.json")
        if (manifest.stat().st_size != item["bytes"] or sha256(manifest) != item["sha256"]
                or identify(archive.run_id, "checkpoints", item, item["sha256"]) != item["id"]):
            return item
        state = state_header(folder)
        archive.check_binding(folder, state)
        if state["step"] == item["step"] and not inspect_only(state):
            return {**item, "inspect_only": False}
    except (ValueError, OSError, TypeError, KeyError, AttributeError):
        pass
    return item


def checkpoint_records(store, row, items):
    """Older engines marked all accelerated states inspect-only. Never rewrite the report.

    Only read metadata for a selected, finished CUDA run. Full tensor verification
    still occurs during recovery and preflight. Stop early for a single selection.
    """
    eligible = row.get("device") == "cuda" and row.get("status") in FINAL
    archive = None
    for item in items:
        if eligible and item.get("inspect_only") and item.get("sha256") and item.get("id"):
            if archive is None:
                archive = _accelerated_archive(store, row)
                eligible = archive is not None
            if archive is not None:
                item = _current_checkpoint(archive, item)
        yield item


def task_detail(store, key):
    row = store.get(key)
    report = row.get("result")
    if not report or row["status"] not in FINAL or row.get("device") != "cuda":
        return row
    points = report.get("checkpoints", [])
    if not any(item.get("inspect_only") for item in points):
        return row
    current = list(checkpoint_records(store, row, points))
    result = {**report, "checkpoints": current}
    if report.get("status") != "completed":
        result["resume_candidate"] = resume_candidate(current, row["plan"]["total_steps"])
    return {**row, "result": result}


def catalog(store, key, *, refresh_states=True, check_files=False):
    row = task_detail(store, key) if refresh_states else store.get(key)
    report = row.get("result") or {}
    result = {group: report.get(group, []) for group in FOLDERS}
    result.update(
        retired_count=report.get("retired_count", 0),
        integrity=report.get("integrity", "pending"),
        issues=report.get("issues", []),
        warnings=report.get("warnings", []),
        metrics=report.get("metrics", {}),
        documents=report.get("documents", []),
    )
    if check_files and row["status"] in FINAL and row["directory"]:
        try:
            folder = root(store, row, confirm=True)
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            mismatched = isinstance(exc, Problem) and exc.info["code"] == "output_unconfirmed"
            return current_files(result, None, key, "unconfirmed" if mismatched else "unavailable")
        return current_files(result, folder, key, "ok")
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
    listing = catalog(store, key, refresh_states=False)
    for group in groups:
        for item in listing[group]:
            if item.get("id") != artifact:
                continue
            row = store.get(key)
            if group == "checkpoints" and item.get("inspect_only"):
                item = next(checkpoint_records(store, row, [item]))
            path = item_path(root(store, row), group, item["path"])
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
    @app.post("/api/v1/runs/{key}/open-folder")
    def open_folder(key: str, body: dict, request: Request):
        require(not request.query_params and (not body or
                (set(body) == {"artifact"} and isinstance(body["artifact"], str)
                 and 0 < len(body["artifact"]) <= 128)), "只能指定本任务的产物编号")
        require(workflow_shell.available(), "当前系统无法打开本地文件夹", status=403)
        require(not store.closing, "服务正在退出", status=409)
        try:
            if body:
                _, _, path = source(store, key, body["artifact"], ("exports", "checkpoints"))
                workflow_shell.reveal(path)
            else:
                workflow_shell.open_directory(root(store, store.get(key)))
        except Problem:
            raise
        except (ValueError, OSError) as exc:
            raise Problem("无法打开任务产物，请检查目录和文件是否仍然存在", status=409) from exc
        return {"opened": True}

    @app.get("/api/v1/runs/{key}/artifacts")
    def listing(key: str, check_files: bool = False):
        return catalog(store, key, check_files=check_files)

    @app.get("/api/v1/runs/{key}/artifacts/{artifact}")
    def content(key: str, artifact: str):
        group, item, path = source(store, key, artifact, ("samples", "exports"))
        if group == "samples":
            _, data = picture(key, path, item["step"], item["index"], expected=item["sha256"])
            return Response(data, media_type="image/png")
        return FileResponse(path, media_type="application/octet-stream", filename=path.name)
