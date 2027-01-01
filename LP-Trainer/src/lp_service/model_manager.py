"""User-initiated model inventory, transfers and repair for the local Canvas."""

import json
import threading

from . import model_locations, model_packages, model_repair, model_scan
from .errors import require
from .model_download import Downloads, prepare


def register(app, library):
    roots = library.roots
    downloads = Downloads(library)
    busy = threading.Lock()

    @app.post("/api/v1/models/pick")
    def pick():
        choices = json.loads(roots.choose("models_many"))
        require(isinstance(choices, list) and len(choices) <= model_locations.LIMIT,
                f"每次最多选择 {model_locations.LIMIT} 个目录")
        refs, warnings = [], []
        for path in choices:
            try:
                refs.append(roots.add("models", path))
            except (ValueError, OSError) as exc:
                warnings.append(str(exc)[:250])
        return {"refs": list(dict.fromkeys(refs)), "warnings": warnings}

    @app.post("/api/v1/models/layout")
    def layout(body: dict):
        return model_locations.layout(roots, body.get("refs"))

    @app.post("/api/v1/models/authorize")
    def authorize(body: dict):
        return model_locations.authorize(roots, body.get("refs"), body.get("paths"))

    @app.post("/api/v1/models/scan")
    def scan(body: dict):
        require(busy.acquire(False), "正在扫描其他目录，请稍后重试", status=409)
        try:
            return model_scan.scan(roots, body.get("refs"))
        finally:
            busy.release()

    @app.post("/api/v1/models/import")
    def add(body: dict):
        require(busy.acquire(False), "正在检查模型，请稍后重试", status=409)
        try:
            return model_scan.save(library, body.get("items"))
        finally:
            busy.release()

    @app.post("/api/v1/models/missing")
    def missing(body: dict):
        return model_repair.missing(library, body.get("parent"))

    @app.post("/api/v1/models/preview-repair")
    def preview(body: dict):
        return model_repair.preview(library, body.get("moves"))

    @app.post("/api/v1/models/repair")
    def apply(body: dict):
        return model_repair.apply(library, body.get("moves"), body.get("proof"))

    @app.get("/api/v1/models/packages")
    def catalog():
        return {"bases": model_packages.catalog(), "folder": str(roots.data / "models")}

    @app.post("/api/v1/models/preview-download")
    def plan(body: dict):
        return prepare(roots, body).review

    @app.post("/api/v1/models/download")
    def download(body: dict):
        return downloads.start(body)

    @app.get("/api/v1/models/download")
    def progress():
        return downloads.progress()

    @app.post("/api/v1/models/pause")
    def pause(body: dict):
        return downloads.cancel(body.get("job"))

    return downloads
