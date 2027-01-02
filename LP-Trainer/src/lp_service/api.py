"""One loopback origin, no cross-origin APIs, no client-supplied command lines."""

import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from lp_trainer.files import UserError, plain_path

from . import (
    assets,
    checks,
    dataset_gallery,
    devices,
    history,
    library,
    model_manager,
    model_quantize,
    runs,
    storage,
    training_choices,
    trials,
    tuning,
    weight_copy,
    weight_inspection,
    workflow_drafts,
    workflow_location,
)
from .catalog import canvas_capabilities, catalog
from .errors import Problem
from .paths import canvas_english, installation_kind, suite_root
from .resources import Roots
from .scheduler import Scheduler
from .store import Store
from .workflow_watch import observe


def policy(app, port, dev_port, store):
    origins = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if dev_port:
        origins.add(f"127.0.0.1:{dev_port}")
    nonce = secrets.token_urlsafe(32)
    cookie = f"lp_canvas_{port}"

    @app.exception_handler(RequestValidationError)
    async def bad_request(_, exc):
        # Never echo untrusted raw JSON, paths or unserializable numbers.
        return JSONResponse(
            {"error": {"message": "请求格式或参数范围无效", "code": "input"}}, status_code=422
        )

    @app.exception_handler(Problem)
    async def problem(_, exc):
        return JSONResponse({"error": exc.info}, status_code=exc.status)

    @app.exception_handler(UserError)
    async def invalid(_, exc):
        return JSONResponse({"error": {"message": str(exc), "code": "engine"}}, status_code=422)

    @app.exception_handler(OSError)
    async def disk(_, exc):
        return JSONResponse({"error": {"message": f"本地文件不可用 {exc}", "code": "disk"}}, status_code=409)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        headers = request.headers
        host = headers.get("host")
        origin = headers.get("origin")
        route = request.url.path
        method = request.method
        session = route == "/api/v1/session" and method == "GET"
        allowed = (
            host in origins
            and (not origin or origin == "http://" + host)
            and headers.get("sec-fetch-site", "same-origin") in ("same-origin", "none")
        )
        if route.startswith("/api/"):
            if session:
                allowed &= headers.get("x-lp-canvas") == "1"
            else:
                key = headers.get("x-lp-session", "")
                if method == "GET" and not key:
                    key = request.cookies.get(cookie, "")
                allowed &= secrets.compare_digest(key.encode(), nonce.encode())
        if not allowed:
            return JSONResponse({"error": {"message": "请从本机画布重新连接", "code": "session"}}, 403)
        if method not in ("GET", "HEAD"):
            length = headers.get("content-length", "")
            if not length.isascii() or not length.isdigit() or len(length) > 10 or int(length) > 2**21:
                return JSONResponse({"error": {"message": "请求需要长度且不能超过 2 MiB"}}, 413)
            if (
                "transfer-encoding" in headers
                or headers.get("content-type", "").split(";")[0] != "application/json"
            ):
                return JSONResponse({"error": {"message": "仅接受 JSON"}}, 415)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        if route.startswith("/api/") or route in ("/", "/index.html", "/monitor.html"):
            response.headers["Cache-Control"] = "no-store"
        return response

    installation = installation_kind(suite_root())

    @app.get("/api/v1/session")
    def connect():
        payload = {"token": nonce, "api": 1, "installation": installation}
        instance = getattr(app.state, "instance", None)
        if instance:
            payload.update(instance=instance, closing=store.closing)
        response = JSONResponse(payload)
        response.set_cookie(cookie, nonce, path="/api/v1", httponly=True, samesite="strict")
        return response


def mount_canvas(app, folder):
    if not (folder / "index.html").is_file():
        raise UserError("请选择含 index.html 的 LP-Canvas 构建目录")
    if canvas_english(folder):
        # Supply the initial locale before either offline script starts. Never edit
        # the installed, hash-checked HTML or add a round trip to the session API.
        def page(html):
            async def entry():
                return HTMLResponse(html)

            return entry

        for name, routes in (("index.html", ("/", "/index.html")), ("monitor.html", ("/monitor.html",))):
            path = plain_path(folder / name)
            if not path.is_file() or path.stat().st_size > 256 << 10:
                continue
            html = path.read_bytes().replace(b'<html lang="zh-CN">', b'<html lang="en">', 1)
            for route in routes:
                app.add_api_route(route, page(html), methods=["GET", "HEAD"])
    app.mount("/", StaticFiles(directory=folder, html=True))


def create_app(home: Path, port=7357, *, canvas=None, grants=(), picker=False, dev_port=None):
    roots = Roots(home, grants, picker=picker)
    scheduler = Scheduler(Store(roots.home))
    tuner = tuning.Tuner(scheduler.store, roots)
    inspector = checks.Checks(roots, store=scheduler.store, tuner=tuner)
    comparisons = trials.Trials(scheduler.store)
    monitor = devices.Monitor()

    @asynccontextmanager
    async def lifespan(app):
        scheduler.start()
        try:
            with observe(records.workflows):
                yield
        finally:
            quantizer.close()
            downloads.close()
            monitor.close()
            tuner.close()
            comparisons.close()
            scheduler.close()
            inspector.close()

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.roots = roots
    policy(app, port, dev_port, scheduler.store)

    @app.get("/api/v1/capabilities")
    def info():
        return {**canvas_capabilities(), "picker": roots.allow_picker, "workflow_folder": library.can_open_folder(),
                "output_folder": library.can_open_folder(), "model_manager": True, "closing": scheduler.store.closing}

    @app.get("/api/v1/devices")
    def device_metrics():
        return monitor.sample()

    @app.post("/api/v1/training/choices")
    def training_parameters(body: dict):
        return training_choices.preview(roots, scheduler.store, body)

    @app.get("/api/v1/diagnostics")
    def diagnostics():
        from .environment import report

        return report()

    @app.get("/api/v1/catalog")
    def fields(base_model: str, adapter: str):
        return catalog(base_model, adapter)

    @app.get("/api/v1/resources")
    def resource_list():
        return {"roots": roots.describe()}

    @app.get("/api/v1/resources/browse")
    def browse(ref: str, offset: int = Query(default=0, ge=0),
               q: str = Query(default="", max_length=120), extension: str = "", direction: str = ""):
        return roots.browse(ref, offset, q=q, extension=extension, direction=direction)

    @app.post("/api/v1/resources/pick")
    def choose(body: dict):
        return roots.pick(body.get("role"))

    records = library.register(app, scheduler.store, roots, canvas=plain_path(canvas) if canvas else None)
    downloads = model_manager.register(app, records)
    quantizer = model_quantize.register(app, records)
    workflow_location.register(app, records.workflows, roots)
    workflow_drafts.register(app, scheduler.store)
    dataset_gallery.register(app, roots)
    storage.register(app, roots, scheduler.store)
    tuning.register(app, tuner)
    trials.register(app, comparisons, records)
    weight_copy.register(app, scheduler.store, roots)
    weight_inspection.register(app, scheduler.store, roots)
    checks.register(app, inspector)
    assets.register(app, scheduler.store)
    history.register(app, scheduler.store, roots)
    runs.register(app, inspector, scheduler)
    if canvas:
        mount_canvas(app, plain_path(canvas))
    else:

        @app.get("/")
        def service():
            return {"service": "LP-Trainer", "api": 1, "canvas": False}

    return app
