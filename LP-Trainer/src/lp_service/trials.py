"""Manual sampling and weight comparisons. No automatic run-finished callbacks."""

import hashlib
import logging
import re
import threading
import time
import uuid
from copy import deepcopy

from fastapi.responses import Response

from lp_trainer.files import fingerprint, plain_path, read_json, write_json
from lp_trainer.weight_trials import combinations, options

from . import assets
from .errors import Problem, require
from .isolated import execute
from .processes import occupied
from .sampling_history import outputs, recent_reports
from .store import FINAL

_TERMINAL = ("complete", "failed", "canceled")


def quote(store, key, body):
    require(set(body) == {"assets", "strengths", "baseline", "sample"}, "请核对权重选择与采样参数")
    row = store.get(key)
    require(row["status"] in FINAL, "请等训练结束并核验产物后再试", status=409)
    record = store.snapshot(key)
    sample = options(record["config"], body["sample"])
    variants = combinations(body["assets"], body["strengths"], body["baseline"], len(sample["prompts"]))
    usable, weights, missing = outputs(store, row, key)
    require(usable, "原输出目录已删除或与记录不符，请从模型库选择底模", status=409)
    require(not any(item["id"] in body["assets"] for item in missing),
            "所选权重已失效，请刷新或选择本地文件", status=409)
    require(all(k in weights for k in body["assets"]), "请只选择此任务已核验的导出权重")
    count = len(variants) * len(sample["prompts"])
    # An explicit confirmation binds even prompt order, strengths and the exact exported files.
    digests = {k: weights[k]["sha256"] for k in body["assets"]}
    return {"count": count, "iterations": count * sample["steps"], "variants": variants,
            "confirm": fingerprint([key, body, digests, record["identity"]])}


class Trials:
    def __init__(self, store):
        self.store = store
        self.lock = threading.RLock()
        self.closed = False
        self.cancel = threading.Event()
        self.view = {}
        self.thread = None

    def folder(self, key, job):
        ids = (job,) if key == "" else (key, job)
        require(all(isinstance(s, str) and re.fullmatch("[a-f0-9]{32}", s) for s in ids),
                "生成记录无效", status=404)
        return plain_path(self.store.home / "trials" / (key or "local") / job)

    def start(self, key, body):
        form = body.get("plan")
        require(isinstance(form, dict), "请先预览出图数量")
        summary = quote(self.store, key, form)
        return self.launch(key, body, summary, self.store.get(key)["device"])

    def launch(self, key, body, summary, device, request=None):
        require(body.get("confirm") == summary["confirm"], "采样设置或文件已变化，请重新核对", status=409)
        form = body["plan"]
        with self.lock:
            require(not self.closed and not self.store.closing, "服务正在退出", status=409)
            require(not self.thread or not self.thread.is_alive(), "已有采样正在生成", status=409)
            require(not self.store.operation and not self.store.active_count() and not occupied(device),
                    "训练、排队或测速期间无法生图，请在空闲时重试", status=409)
            job = uuid.uuid4().hex
            scratch = self.folder(key, job)
            self.cancel.clear()
            self.view = {"id": job, "run": key, "created": time.time(), "phase": "starting", "plan": form,
                         "count": summary["count"], "variants": summary["variants"], "images": [],
                         "directory": str(scratch), "favorites": []}
            if request is not None:
                self.view["source"] = summary["source"]
            self.thread = threading.Thread(target=self._run, args=(key, scratch, request),
                                           name="sampling", daemon=True)
            self.thread.start()
            return deepcopy(self.view)

    def _request(self, key):
        record = self.store.snapshot(key)
        form = self.view["plan"]
        weights = {}
        for asset in form["assets"]:
            if self.cancel.is_set():
                raise Problem("采样已取消")
            _, item, file = assets.source(self.store, key, asset, ("exports",))
            weights[asset] = {"step": item["step"], "ema": item.get("ema", False), "path": str(file),
                              "sha256": item["sha256"]}
        return {"config": record["config"], "hashes": record["identity"]["hashes"], "weights": weights,
                "source": str(assets.root(self.store, self.store.get(key))), "run": key, "id": self.view["id"],
                "sample": form["sample"], "variants": self.view["variants"]}

    def _update(self, phase, **fields):
        with self.lock:
            view = self.view
            if phase == "image":
                folder = self.folder(view["run"], view["id"])
                file = assets.item_path(folder, "samples", fields["path"])
                index = len(view["images"])
                slot, pos = divmod(index, len(view["plan"]["sample"]["prompts"]))
                require((fields["step"], fields["index"]) == (slot + 1, pos), "样图编号不一致")
                meta, content = assets.picture(view["id"], file, slot + 1, pos)
                view["images"].append({"slot": slot, "prompt": pos, "path": fields["path"], **meta,
                                       "sha256": hashlib.sha256(content).hexdigest()})
                view.update(phase="drawing", iteration=0)
            elif phase in ("verifying", "encoding", "loading", "drawing"):
                view.update(phase=phase, **fields)

    def _run(self, key, folder, request=None):
        result = {}
        try:
            with self.store.idle_operation("生图采样"):
                if request is None:
                    request = self._request(key)
                else:
                    request.update(run=key, id=self.view["id"])
                folder.mkdir(parents=True, exist_ok=False)
                execute(self.store.home, folder, "lp_service.trial_worker", "[LP_TRIAL] ", request,
                        self._update, self.cancel.is_set, "出图进程意外结束，请检查设备和内存")
                require(len(self.view["images"]) == self.view["count"], "部分样图未生成")
                result = {"phase": "complete"}
        except (OSError, ValueError) as exc:
            result = {"phase": "failed", "error": str(exc)[:500]}
        except Exception:
            logging.exception("weight comparison failed")
            result = {"phase": "failed", "error": "生图失败，请查看本机服务日志"}
        finally:
            with self.lock:
                self.view.update({"phase": "canceled"} if self.cancel.is_set() else result)
                if folder.is_dir():
                    try:
                        write_json(folder / "report.json", self.view, replace=False)
                    except (OSError, ValueError):
                        self.view["warning"] = "生成清单未能写入磁盘，请检查剩余空间。"

    def _get(self, key, job):
        folder = self.folder(key, job)
        if self.view.get("id") == job and self.view.get("run") == key:
            return self.view
        path = plain_path(folder / "report.json")
        require(path.is_file() and path.stat().st_size < 4 * 2**20, "未找到生成记录", status=404)
        report = read_json(path)
        require(report.get("run") == key and report.get("id") == job and report.get("phase") in _TERMINAL,
                "生成记录与任务不符")
        report["directory"] = str(folder)
        return report

    def inputs(self, key):
        # Only the selected run is read. Don't send the workflow, training logs,
        # sample gallery or checkpoint manifests just to edit a sampling prompt.
        row = self.store.get(key)
        require(row["status"] in FINAL, "训练结束后才能使用生图采样", status=409)
        usable, weights, missing = outputs(self.store, row, key)
        result = {"exports": list(weights.values()), "base": usable, **self.history(key)}
        if not usable:
            result["unavailable"] = "原输出目录已删除、移动或与记录不符"
        if missing:
            result["missing"] = missing
        try:
            sample = self.store.snapshot(key)["config"].get("sample", {})
        except Problem as exc:
            # Already generated pictures can still be viewed without a training snapshot.
            return {**result, "error": str(exc)}
        allowed = ("prompts", "negative_prompt", "width", "height", "steps", "guidance", "seed")
        result["sample"] = {field: sample[field] for field in allowed if field in sample}
        return result

    def history(self, key):
        with self.lock:
            result = {"recent": self._recent(key)}
            if self.view.get("run") == key and self.view["phase"] not in _TERMINAL:
                result["active"] = self.view["id"]
        return result

    def recent(self, key):
        self.store.get(key)
        return self._recent(key)

    def _recent(self, key):
        parent = self.folder(key, "0" * 32).parent
        with self.lock:
            rows = recent_reports(parent)
            if self.view.get("run") == key:
                rows[self.view["id"]] = self.view["created"]
            return [{"id": job, "created": created}
                    for job, created in sorted(rows.items(), key=lambda x: x[1], reverse=True)[:50]]

    def get(self, key, job, stop=False, progress=False):
        with self.lock:
            report = self._get(key, job)
            if stop and report["phase"] not in _TERMINAL:
                self.cancel.set()
                report["phase"] = "canceling"
            if progress:
                # Prompt lists and selected weights are immutable for a confirmed job.
                report = {k: v for k, v in report.items() if k not in ("plan", "directory", "variants", "source")}
            return deepcopy(report)

    def favorite(self, key, job, index, body):
        with self.lock:
            report = self._get(key, job)
            require(type(body.get("value")) is bool and report["phase"] in _TERMINAL
                    and 0 <= index < len(report["images"]), "请选择已完成的样图")
            favorites = set(report["favorites"])
            (favorites.add if body["value"] else favorites.discard)(index)
            updated = sorted(favorites)
            write_json(self.folder(key, job) / "report.json", {**report, "favorites": updated})
            report["favorites"] = updated
            return {"favorites": updated}

    def picture(self, key, job, index):
        with self.lock:
            report = self._get(key, job)
            require(0 <= index < len(report["images"]), "未找到样图", status=404)
            item = report["images"][index]
        path = assets.item_path(self.folder(key, job), "samples", item["path"])
        _, data = assets.picture(job, path, item["slot"] + 1, item["prompt"])
        require(hashlib.sha256(data).hexdigest() == item["sha256"], "图片已变化", status=409)
        return Response(data, media_type="image/png")

    def close(self):
        with self.lock:
            self.closed = True
            self.cancel.set()
            thread = self.thread
        if thread:
            thread.join(timeout=5)


def register(app, trials, library):
    from .local_sampling import register as register_local

    register_local(app, trials, library)
    base = "/api/v1/runs/{key}/trials"

    @app.get("/api/v1/runs/{key}/sampling")
    def inputs(key: str):
        return trials.inputs(key)

    @app.post(base + "/preview")
    def preview(key: str, body: dict):
        return quote(trials.store, key, body)

    @app.post(base, status_code=202)
    def start(key: str, body: dict):
        return trials.start(key, body)

    @app.get(base)
    def recent(key: str):
        return trials.recent(key)

    @app.get(base + "/{job}")
    def current(key: str, job: str, progress: bool = False):
        return trials.get(key, job, progress=progress)

    @app.post(base + "/{job}/cancel")
    def cancel(key: str, job: str):
        return trials.get(key, job, stop=True)

    @app.get(base + "/{job}/images/{index}")
    def picture(key: str, job: str, index: int):
        return trials.picture(key, job, index)

    @app.post(base + "/{job}/images/{index}/favorite")
    def favorite(key: str, job: str, index: int, body: dict):
        return trials.favorite(key, job, index, body)
