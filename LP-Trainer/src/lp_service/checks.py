"""Bounded asynchronous checks. Only a checked train branch can become a job."""

import json
import logging
import threading
import time
import uuid
from concurrent.futures import CancelledError, ThreadPoolExecutor

from lp_trainer.files import fingerprint
from lp_trainer.models.inventory import LiveVerification

from .compiler import compile_branch
from .errors import Problem, require
from .forecasts import forecast
from .timeline import timeline
from .inspection import inspect_branch

TTL = 1800


class Checks:
    def __init__(self, roots, *, store=None, tuner=None):
        self.roots = roots
        self.store, self.tuner = store, tuner
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="preflight")
        self.lock = threading.RLock()
        self.records = {}
        self._pending = {}

    def close(self):
        with self.lock:
            for key in tuple(self._pending):
                self.cancel(key)
        self.pool.shutdown(wait=True, cancel_futures=True)

    def cancel(self, key):
        # Publication and cancellation share a single boundary. A ready check
        # may already back a queue request and must remain valid for replay.
        with self.lock:
            task = self._pending.pop(key, None)
            if not task:
                return False
            stopped, future = task
            stopped.set()
            future.cancel()
            self.records.pop(key, None)
            return True

    def begin(self, body):
        target = body.get("target")
        scope = body.get("scope", "train")
        flow = body.get("flow")
        batch = body.get("batch", False)
        require(type(batch) is bool and (not batch or scope == "train"), "批量预检仅支持训练任务")
        require(scope in ("train", "dataset", "model", "preview", "statistics", "plan_preview"), "预检目标类型无效")
        try:
            fingerprint(flow)
        except (ValueError, RecursionError) as exc:
            raise Problem("工作流数值或嵌套无效") from exc
        with self.lock:
            for key, rec in list(self.records.items()):
                if rec.get("expires", float("inf")) < time.time():
                    del self.records[key]
            require(len(self._pending) < 6, "已有多项检查，请稍后再试", status=429)
            if len(self.records) >= 32:
                del self.records[next(k for k, r in self.records.items() if r.get("expires"))]
            key = uuid.uuid4().hex
            self.records[key] = {"view": {"id": key, "state": "checking", "scope": scope}}
            stopped = threading.Event()
            self._pending[key] = stopped, self.pool.submit(self._run, key, stopped, flow, target, scope, batch)
        return {"id": key}

    def _run(self, key, stopped, flow, target, scope, batch):
        def check():
            if stopped.is_set():
                raise CancelledError

        def emit(kind, **kw):
            with self.lock:
                check()
                self.records[key]["view"]["progress"] = {"type": kind, **kw}

        extra = {}
        comp = None
        try:
            check()
            comp = compile_branch(self.roots, flow, target, scope)
            check()
            result, identity = inspect_branch(self.roots, comp, scope, LiveVerification(emit, check), check)
            if scope == "train" and result["state"] in {"ready", "download"}:
                extra.update(identity=identity)
                if batch and result["state"] == "ready":
                    # Keep the exact private input of a successful local preflight.
                    # A single batch POST then needs only the list of check IDs.
                    extra["batch_flow"] = json.dumps(flow, ensure_ascii=False, separators=(",", ":")).encode()
        except CancelledError:
            return
        except Problem as exc:
            result = {"state": "failed", "error": exc.info}
        except (KeyError, OSError, TypeError, ValueError, IndexError, OverflowError, RecursionError) as exc:
            result = {"state": "failed", "error": {"message": f"检查失败 {exc}", "code": "input"}}
        except Exception:
            logging.exception("preflight %s", key)
            result = {"state": "failed", "error": {"message": "检查出错，请查看本地服务日志"}}
        if stopped.is_set():
            return
        if comp and scope in ("train", "plan_preview") and result.get("state") == "ready" and result.get("plan"):
            try:
                result["timeline"] = timeline(comp.cfg, result["plan"], result.get("start_step", 0))
            except (KeyError, ValueError, TypeError, ArithmeticError):
                logging.warning("无法生成训练计划图", exc_info=True)
        if self.store and scope == "train" and result.get("state") == "ready" and result.get("estimates"):
            try:
                result["forecast"] = forecast(self.store, self.tuner, comp.cfg, result, identity)
            except Exception:
                # Optional historical evidence must never invalidate a successful preflight.
                logging.warning("无法读取预估参考数据", exc_info=True)
        if comp and self.store and scope == "train" and comp.branch.groups.get("state"):
            from .recovery import resume_changes

            try:
                if changes := resume_changes(self.store, comp):
                    result["resume_changes"] = changes
            except (Problem, ValueError, TypeError, KeyError, OSError):
                logging.warning("无法获取续训差异，保留原预检结果", exc_info=True)
        # A structured precision mismatch already includes an exact remedy.
        # Generic weight-file hints would incorrectly send users to rebind it.
        if result.get("error") and result["error"].get("code") != "projection_conflict":
            from .recovery import diagnose

            device = comp.cfg.get("runtime", {}).get("device", "") if comp else ""
            if tip := diagnose(result["error"]["message"], device):
                result["guidance"] = tip
        with self.lock:
            if stopped.is_set():
                return
            self._pending.pop(key)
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

    @app.post("/api/v1/checks/{key}/cancel")
    def cancel(key: str):
        return {"canceled": checks.cancel(key)}

    @app.post("/api/v1/workflows/import")
    def translate(body: dict):
        try:
            return import_native(checks.roots, body.get("native"), body.get("base"))
        except Problem:
            raise
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise Problem(f"导入失败 {exc}") from exc
