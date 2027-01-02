"""A single disposable, cancelable probe. The local API process never loads CUDA."""

import logging
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

from lp_trainer import batch_search
from lp_trainer.files import UserError, fingerprint, plain_path
from lp_trainer.identity import measured_inputs
from lp_trainer.tuning import FIELDS, candidates

from . import acceleration_history, batch_history, devices
from .compiler import compile_branch
from .errors import Problem, require
from .forecasts import measured_key
from .isolated import execute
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
    require(branch.branch.groups["runtime"], "请先为训练任务连接训练加速")
    require(not branch.cfg["resume"]["state"], "完整续训需沿用原设置，请先断开续训保存点")
    return branch


class Tuner:
    def __init__(self, store, roots):
        self.store = store
        self.roots = roots
        self.lock = threading.RLock()
        self.reports = OrderedDict()
        self.measurements = OrderedDict()
        self.view = {}
        self.thread = self.config = None
        self.stopped = self.closed = False

    def start(self, body):
        flags = {"fast", "four_bit", "multi_bucket", "optimize", "refresh", "profile"}
        require(set(body) <= {"flow", "target", "effective_batch", "goal"} | flags
                and all(type(body.get(k, False)) is bool for k in flags),
                "测速需要工作流、目标和明确的加速选择")
        branch = _compile(self.roots, body)
        cfg = branch.cfg
        extra = {"profile": body.get("profile", False)}
        if "effective_batch" in body or "goal" in body:
            require(not any(body.get(k) for k in ("optimize", "fast", "four_bit")),
                    "自动批次和算子测速请分开进行")
            effective, goal = body.get("effective_batch"), body.get("goal", "balanced")
            try:
                batch_search.request(effective, goal, cfg["runtime"]["device"])
            except UserError as exc:
                raise Problem(str(exc)) from exc
            extra.update(effective_batch=effective, goal=goal)
        with self.lock:
            require(not self.closed and not self.store.closing, "服务正在退出", status=409)
            require(not self.thread or not self.thread.is_alive(), "已有本机测速，请稍后再试", status=409)
            require(not self.store.operation and not self.store.active_count()
                    and not occupied(cfg["runtime"]["device"]), "训练或排队期间不能测速", status=409)
            options = {k: body.get(k, False) for k in ("fast", "four_bit")}
            choices = candidates(cfg, **options, optimize=body.get("optimize", False))
            require(not options["fast"] or any(c["id"] == "bf16" for c in choices),
                    "仅 CUDA 的确定性 BF16 训练可额外对比 BF16 加速")
            require(not options["four_bit"] or any(c["id"] == "nvfp4" for c in choices),
                    "仅启用融合算子的 MOSS INT8 加速可额外对比 NVFP4 反向")
            require(not body.get("optimize") or (cfg["runtime"]["device"] == "cuda"
                    and cfg["runtime"]["compute_mode"] != "deterministic" and not cfg["runtime"]["low_vram"]),
                    "自动调优需要 CUDA 加速训练并关闭极低显存模式")
            self.stopped = False
            self.touched = time.monotonic()
            self.config = cfg
            self.view = {"id": uuid.uuid4().hex, "phase": "starting", "target": body["target"]}
            if branch.acceleration:
                self.view["acceleration"] = branch.acceleration
            known = [] if body.get("refresh") else [k for k, report in self.reports.items()
                                                      if time.time() - report["measured_at"] < 86400]
            data = {"config": cfg, "known": known, "multi_bucket": body.get("multi_bucket", False),
                    "optimize": body.get("optimize", False), **options, **extra}
            self.thread = threading.Thread(target=self._run, args=(data,), name="speed-probe", daemon=True)
            self.thread.start()
            return dict(self.view)

    def _update(self, **values):
        with self.lock:
            self.view = {**{k: self.view[k] for k in ("id", "target", "acceleration") if k in self.view},
                         **values}

    def _canceled(self):
        with self.lock:
            if time.monotonic() - self.touched > _LEASE:
                self.stopped = True
            return self.stopped

    def _execute(self, data, scratch):
        message = execute(self.store.home, scratch, "lp_service.tuning_worker", _PREFIX, data, self._update,
                          self._canceled, "测速进程意外结束，请检查设备和内存")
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
        decision = self.view.get("acceleration")
        if data.get("effective_batch"):
            available = (decision or {}).get("budget_mib", 0)
            if runtime["device"] == "cuda" and not decision:
                card = devices.accelerator()
                if card:
                    available = max(1, card["free_mib"])
            report = batch_search.rate_report(report, data["goal"], available)
        else:
            report = acceleration_history.rate_probe(report, decision)
        return {"phase": "complete", "cached": cached, **report,
                "original_training": {k: data["config"]["training"][k] for k in batch_search.FIELDS},
                "original": {k: runtime[k] for k in FIELDS if k in runtime}}

    def measurement(self, cfg, identity):
        inputs = measured_inputs(*(identity.get(k) for k in ("data", "hashes", "adapter_sources", "resume")))
        key = measured_key(cfg), inputs
        with self.lock:
            item = self.measurements.get(key)
            if item and time.time() - item[0] < 86400:
                return item[1]

    def _remember(self, config, result):
        if result.get("work", {}).get("effective_batch"):
            # Fixed examples and variable training parameters are not a
            # per-operator sweep or a timing of the original training plan.
            batch_history.remember(self.roots.home, config, result)
            return
        acceleration_history.remember(self.roots.home, config, result)
        for row in result["results"]:
            if row.get("inactive") or row.get("error") or not row.get("it_per_sec"):
                continue
            runtime = {**config["runtime"], **row.get("changes", {})}
            key = measured_key({**config, "runtime": runtime}), result["inputs"]
            self.measurements[key] = result["measured_at"], row
            self.measurements.move_to_end(key)
        while len(self.measurements) > 32:
            self.measurements.popitem(last=False)

    def _run(self, data):
        try:
            with self.store.idle_operation("本机测速", confirm_exit=True):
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
            if result.get("phase") == "complete" and not self.stopped:
                try:
                    self._remember(data["config"], result)
                except (KeyError, TypeError, ValueError, OSError, RecursionError):
                    logging.exception("本次测速已完成，但无法更新本机记录")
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
            require(selected and (selected["changes"] or selected.get("training")) and not selected.get("error")
                    and not selected.get("inactive"), "没有可应用的测速结果")
            expected = deepcopy(self.config)
            expected["runtime"].update(selected["changes"])
            if patch := selected.get("training"):
                require(patch.keys() <= set(batch_search.FIELDS), "测速包含未知的批次参数")
                expected["training"].update(patch)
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
    @app.post("/api/v1/tuning/plan")
    def plan(body: dict):
        # Static preview only. No training, weight hashing or directory scan.
        branch = _compile(tuner.roots, body)
        return {"acceleration": branch.acceleration}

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
