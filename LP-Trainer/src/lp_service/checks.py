"""Bounded asynchronous checks. Only a checked train branch can become a job."""

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from lp_trainer.files import fingerprint
from lp_trainer.models.inventory import LiveVerification

from .compiler import compile_branch
from .errors import Problem, require
from .inspection import inspect_branch

TTL = 1800


class Checks:
    def __init__(self, roots):
        self.roots = roots
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="preflight")
        self.lock = threading.RLock()
        self.records = {}

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def begin(self, body):
        target = body.get("target")
        scope = body.get("scope", "train")
        flow = body.get("flow")
        require(scope in ("train", "dataset", "model", "preview", "statistics", "plan_preview"), "预检目标类型无效")
        try:
            fingerprint(flow)
        except (ValueError, RecursionError) as exc:
            raise Problem("工作流数值或嵌套无效") from exc
        with self.lock:
            for key, rec in list(self.records.items()):
                if rec.get("expires", float("inf")) < time.time():
                    del self.records[key]
            pending = [rec for rec in self.records.values() if not rec.get("expires")]
            require(len(pending) < 6, "已有多项检查，请稍后再试", status=429)
            if len(self.records) >= 32:
                del self.records[next(k for k, r in self.records.items() if r.get("expires"))]
            key = uuid.uuid4().hex
            self.records[key] = {"view": {"id": key, "state": "checking", "scope": scope}}
            self.pool.submit(self._run, key, flow, target, scope)
        return {"id": key}

    def _run(self, key, flow, target, scope):
        def emit(kind, **kw):
            with self.lock:
                self.records[key]["view"]["progress"] = {"type": kind, **kw}

        extra = {}
        try:
            comp = compile_branch(self.roots, flow, target, scope)
            result, identity = inspect_branch(self.roots, comp, scope, LiveVerification(emit))
            if scope == "train" and result["state"] in {"ready", "download"}:
                extra.update(identity=identity)
        except Problem as exc:
            result = {"state": "failed", "error": exc.info}
        except (KeyError, OSError, TypeError, ValueError, IndexError, OverflowError, RecursionError) as exc:
            result = {"state": "failed", "error": {"message": f"检查失败 {exc}", "code": "input"}}
        except Exception:
            logging.exception("preflight %s", key)
            result = {"state": "failed", "error": {"message": "检查出错，请查看本地服务日志"}}
        with self.lock:
            expires = int(time.time()) + TTL
            self.records[key] = dict(
                view={"id": key, "scope": scope, "expires": expires, **result}, expires=expires, **extra
            )

    def get(self, key):
        with self.lock:
            rec = self.records.get(key) if isinstance(key, str) else None
            require(
                rec and rec.get("expires", float("inf")) > time.time(),
                "检查不存在或已过期，请重新预检",
                code="expired",
                status=409,
            )
            return {**rec, "view": dict(rec["view"])}


def register(app, checks):
    from .native import import_native

    @app.post("/api/v1/checks", status_code=202)
    def start(body: dict):
        return checks.begin(body)

    @app.get("/api/v1/checks/{key}")
    def view(key: str):
        return checks.get(key)["view"]

    @app.post("/api/v1/workflows/import")
    def translate(body: dict):
        try:
            return import_native(checks.roots, body.get("native"), body.get("base"))
        except Problem:
            raise
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise Problem(f"导入失败 {exc}") from exc
