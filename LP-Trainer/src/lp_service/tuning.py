"""A single disposable, cancelable probe. The local API process never loads CUDA."""

import json
import logging
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

from lp_trainer.files import fingerprint, plain_path
from lp_trainer.tuning import FIELDS, candidates

from .compiler import compile_branch
from .errors import Problem, require
from .processes import occupied

_FINAL = ("complete", "failed", "canceled")
_PREFIX = "[LP_TUNING] "
_LEASE = 180


def _compile(roots, body):
    flow = body.get("flow")
    target = body.get("target")
    require(isinstance(flow, dict) and flow.get("target") == target, "请先选择测速对应的训练任务")
    try:
        fingerprint(flow)
        branch = compile_branch(roots, flow, target, tuning=True)
    except Problem:
        raise
    except (TypeError, ValueError, KeyError, RecursionError, IndexError, OverflowError) as exc:
        raise Problem(f"测速工作流无效 {exc}") from exc
    require(branch.branch.groups["runtime"], "请先为训练任务连接运行资源")
    require(not branch.cfg["resume"]["state"], "完整续训需沿用原设置，请先断开续训保存点")
    return branch


class Tuner:
    def __init__(self, store, roots):
        self.store = store
        self.roots = roots
        self.lock = threading.RLock()
        self.reports = OrderedDict()
        self.view = {}
        self.thread = self.config = None
        self.stopped = self.closed = False

    def start(self, body):
        require(set(body) <= {"flow", "target", "fast", "four_bit", "refresh"}
                and all(type(body.get(k, False)) is bool for k in ("fast", "four_bit", "refresh")),
                "测速需要工作流、目标和明确的加速选择")
        branch = _compile(self.roots, body)
        cfg = branch.cfg
        with self.lock:
            require(not self.closed and not self.store.closing, "服务正在退出", status=409)
            require(not self.thread or not self.thread.is_alive(), "已有本机测速，请稍后再试", status=409)
            require(not self.store.operation and not self.store.active_count()
                    and not occupied(cfg["runtime"]["device"]), "训练或排队期间不能测速", status=409)
            options = {k: body.get(k, False) for k in ("fast", "four_bit")}
            choices = candidates(cfg, **options)
            require(not options["fast"] or any(c["id"] == "bf16" for c in choices),
                    "仅 CUDA 的确定性 BF16 训练可额外对比 BF16 加速")
            require(not options["four_bit"] or any(c["id"] == "nvfp4" for c in choices),
                    "仅启用融合算子的 MOSS INT8 加速可额外对比 NVFP4 反向")
            self.stopped = False
            self.touched = time.monotonic()
            self.config = cfg
            self.view = {"id": uuid.uuid4().hex, "phase": "starting", "target": body["target"]}
            known = [] if body.get("refresh") else [k for k, report in self.reports.items()
                                                      if time.time() - report["measured_at"] < 86400]
            data = {"config": cfg, "known": known, **options}
            self.thread = threading.Thread(target=self._run, args=(data,), name="speed-probe", daemon=True)
            self.thread.start()
            return dict(self.view)

    def _update(self, **values):
        with self.lock:
            self.view = {"id": self.view["id"], "target": self.view["target"], **values}

    def _watch(self, child):
        # Stop a probe left behind by a crashed/reloaded page, even while the
        # worker is loading a large model and has not yet produced any events.
        while child.poll() is None:
            with self.lock:
                if self.stopped or time.monotonic() - self.touched > _LEASE:
                    self.stopped = True
                    child.kill()
                    return
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass

    def _execute(self, data, scratch):
        args = [sys.executable, "-I", "-B", "-u", "-X", "utf8", "-m", "lp_service.tuning_worker",
                str(self.store.home), str(scratch)]
        message = {}
        with subprocess.Popen(args, cwd=self.store.home, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              start_new_session=sys.platform != "win32", close_fds=True) as child:
            watcher = threading.Thread(target=self._watch, args=(child,), daemon=True)
            watcher.start()
            try:
                child.stdin.write(json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf8"))
                child.stdin.close()
                for raw in child.stdout:
                    line = raw.decode("utf8", errors="replace")
                    if line.startswith(_PREFIX):
                        event = json.loads(line[len(_PREFIX):])
                        if event["phase"] in ("result", "failed"):
                            message = event
                        else:
                            self._update(**event)
                child.wait()
            finally:
                if child.poll() is None:
                    child.kill()
                watcher.join(timeout=2)
        if child.returncode or message.get("phase") != "result":
            raise Problem(message.get("error") or "测速进程意外结束，请检查设备和内存")
        signature, report = message["signature"], message["report"]
        cached = report is None
        if cached:
            report = self.reports[signature]
        elif all("error" not in row for row in report["results"]):
            self.reports[signature] = report
            self.reports.move_to_end(signature)
            while len(self.reports) > 8:
                self.reports.popitem(last=False)
        runtime = data["config"]["runtime"]
        return {"phase": "complete", "cached": cached, **report,
                "original": {k: runtime[k] for k in FIELDS if k in runtime}}

    def _run(self, data):
        try:
            with self.store.idle_operation("本机测速"):
                home = plain_path(self.store.home)
                with tempfile.TemporaryDirectory(prefix="speed-", dir=home) as folder:
                    scratch = plain_path(Path(folder))
                    require(scratch.parent == home and scratch.name.startswith("speed-"), "测速临时目录无效")
                    result = self._execute(data, scratch)
        except (OSError, ValueError) as exc:
            result = {"phase": "failed", "error": str(exc)[:500]}
        except Exception:
            logging.exception("speed probe failed")
            result = {"phase": "failed", "error": "测速失败，请查看本机服务日志"}
        with self.lock:
            self._update(**({"phase": "canceled"} if self.stopped else result))

    def get(self, key, stop=False):
        with self.lock:
            require(self.view.get("id") == key, "本次测速已过期", status=410)
            self.touched = time.monotonic()
            if stop and self.view["phase"] not in _FINAL:
                self.stopped = True
            return dict(self.view)

    def validate(self, key, body):
        # This endpoint never persists the workflow or submits training. It checks
        # that routing through shared/split nodes changed only the timed fields.
        with self.lock:
            current = self.get(key)
            require(current["phase"] == "complete" and body.get("target") == current["target"],
                    "请先完成当前分支的测速", status=409)
            selected = next((r for r in current["results"] if r["id"] == body.get("candidate")), None)
            require(selected and selected["changes"] and not selected.get("error")
                    and not selected.get("inactive"), "没有可应用的测速结果")
            expected = deepcopy(self.config)
            expected["runtime"].update(selected["changes"])
        branch = _compile(self.roots, body)
        require(fingerprint(branch.cfg) == fingerprint(expected), "工作流或参数来源已变化，请重新测速", status=409)
        return {"valid": True}

    def close(self):
        with self.lock:
            self.closed = self.stopped = True
            thread = self.thread
        if thread:
            thread.join(timeout=5)


def register(app, tuner):
    @app.post("/api/v1/tuning", status_code=202)
    def start(body: dict):
        return tuner.start(body)

    @app.get("/api/v1/tuning/{key}")
    def view(key: str):
        return tuner.get(key)

    @app.post("/api/v1/tuning/{key}/cancel")
    def cancel(key: str):
        return tuner.get(key, stop=True)

    @app.post("/api/v1/tuning/{key}/validate")
    def validate(key: str, body: dict):
        return tuner.validate(key, body)
