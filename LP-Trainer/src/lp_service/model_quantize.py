"""One explicit conversion at a time. Only the service can publish a finished copy."""

import tempfile
import threading
import uuid
from pathlib import Path

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import plain_path
from lp_trainer.models import packing

from . import model_packing
from .errors import require
from .isolated import execute


class Quantizer:
    def __init__(self, library):
        self.library = library
        self.lock = threading.RLock()
        self.canceled = threading.Event()
        self.worker = None
        self.closed = False
        self.view = {"status": "idle"}

    def progress(self):
        with self.lock:
            return dict(self.view)

    def _update(self, **fields):
        with self.lock:
            if self.view.get("phase") != "canceling":
                self.view.update(fields)

    def start(self, body):
        approved = model_packing.confirm(self.library, body)
        store = self.library.store
        require(not store.active_count() and not store.operation, "请在训练队列和设备空闲后量化", status=409)
        with self.lock:
            require(not self.closed and not store.closing, "服务正在退出", status=409)
            require(not self.worker or not self.worker.is_alive(), "已有进行中的底模量化，请稍后重试", status=409)
            self.canceled.clear()
            review = approved.review
            self.view = dict(status="running", phase="starting", job=uuid.uuid4().hex,
                             name=review["name"], path=review["path"], request=review["request"],
                             done=0, total=review["output_bytes"], matrices=0)
            self.worker = threading.Thread(target=self._run, args=(approved,), name="lp-model-quantize", daemon=True)
            self.worker.start()
            return self.progress()

    def cancel(self, job):
        with self.lock:
            require(job and self.view.get("job") == job, "量化任务已变化，请刷新", status=409)
            if self.view["status"] == "running" and self.view["phase"] != "saving":
                self.canceled.set()
                self.view["phase"] = "canceling"
            return self.progress()

    def close(self):
        with self.lock:
            self.closed = True
            if self.view.get("phase") != "saving":
                self.canceled.set()
            worker = self.worker
        if worker:
            worker.join(timeout=5)

    def _stopped(self):
        return self.canceled.is_set() or self.library.store.closing

    def _run(self, approved):
        try:
            with self.library.store.idle_operation("创建量化副本", confirm_exit=True):
                root = plain_path(approved.root)
                root.mkdir(parents=True, exist_ok=True)
                # The child sees a private staging directory on the target
                # filesystem. Aborts, including a killed child, cannot publish.
                with tempfile.TemporaryDirectory(dir=root, prefix=".lp-quant-") as tmp:
                    scratch = plain_path(Path(tmp))
                    require(scratch.parent == root and scratch.name.startswith(".lp-quant-"), "暂存目录无效")
                    result = self._convert(approved, scratch)
        except Exception as exc:
            result = {"status": "failed", "error": str(exc)[:500] or type(exc).__name__}
        with self.lock:
            if self.canceled.is_set() and self.view.get("phase") != "saving":
                result = {"status": "canceled"}
            self.view.update(result, phase=result["status"])

    def _convert(self, approved, scratch):
        require(not self._stopped(), "量化已取消")
        plan, review = approved.plan, approved.review
        message = execute(
            self.library.store.home, scratch, "lp_service.quantize_worker", "[LP_PACK] ",
            dict(params=approved.params, mode=plan.mode, folder=review["request"]["folder"],
                 component=plan.component, signature=plan.signature),
            self._update, self._stopped, "量化进程未完成，请检查磁盘空间与可用内存",
        )
        stage = plain_path(scratch / plan.component)
        packing.validate(REGISTRY.models[plan.base], plan, stage)
        plan.check()
        current = model_packing.prepare(self.library, review["request"])
        require(current.review["proof"] == review["proof"], "模型或路径有变化，未保存副本", status=409)
        with self.lock:
            require(not self._stopped(), "量化已取消")
            self.view["phase"] = "saving"
        # mkdir grants exclusive ownership even on platforms where rename
        # replaces an existing empty directory. Never overwrite an old copy.
        folder = plain_path(approved.target)
        folder.mkdir(exist_ok=False)
        try:
            target = plain_path(folder / plan.component)
            stage.rename(target)
        except Exception:
            folder.rmdir()
            raise
        result = dict(status="complete", done=plan.file_size, matrices=message["matrices"],
                      samples=message["samples"], relative_rmse=message["relative_rmse"])
        try:
            result["item"] = model_packing.register_copy(self.library, approved, target / plan.filename)
        except Exception as exc:
            result["warning"] = "文件已保存，未加入模型库。请手动添加。 " + str(exc)[:320]
        return result


def register(app, library):
    quantizer = Quantizer(library)

    @app.post("/api/v1/models/preview-quantize")
    def preview(body: dict):
        return model_packing.prepare(library, body).review

    @app.post("/api/v1/models/quantize")
    def start(body: dict):
        return quantizer.start(body)

    @app.get("/api/v1/models/quantize")
    def progress():
        return quantizer.progress()

    @app.post("/api/v1/models/quantize/cancel")
    def cancel(body: dict):
        return quantizer.cancel(body.get("job"))

    return quantizer
