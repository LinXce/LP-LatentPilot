"""One resumable, CPU-only transfer per local service. Never starts a training job."""

import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import enclosing_run, file_stamp, fingerprint, plain_path
from lp_trainer.models import hubs, transfer

from . import model_packages
from .catalog import BASE
from .errors import require
from .library_content import resolve_path
from .model_scan import local_stamps, verify
from .onboarding import add_model


class Stopped(Exception):
    pass


@dataclass
class Plan:
    review: dict
    transfers: list
    components: dict
    folder: Path
    title: str


def _destination(roots, ref):
    require(isinstance(ref, str), "请选择已授权的下载目录")
    folder = roots.resolve(ref, ("models",)) if ref else plain_path(roots.data / "models")
    require(not folder.exists() or folder.is_dir(), "下载目录被同名文件占用")
    require(not ref or folder.is_dir(), "请选择模型目录")
    require(enclosing_run(folder) is None, "不能将模型下载到训练输出中")
    return folder


def _file_status(path, file):
    if path.exists():
        require(path.is_file() and path.stat().st_size == file.size, f"已有文件大小不符，保留原文件 {path}")
        return "local", file.size, file_stamp(path.stat())
    partial = plain_path(path.with_suffix(path.suffix + ".part"))
    if partial.exists():
        stat = partial.stat()
        require(partial.is_file() and stat.st_nlink == 1 and stat.st_size <= file.size,
                f"断点文件异常，请检查 {partial}")
        return "partial", stat.st_size, file_stamp(stat)
    return "new", 0, None


def prepare(roots, body):
    base, parts = body.get("base"), body.get("parts")
    source, local = body.get("source", "auto"), body.get("local", {})
    require(isinstance(base, str) and base in REGISTRY.models, "请选择支持的底模")
    require(isinstance(source, str) and (source == "auto" or source in hubs.SOURCES), "请选择可用下载源")
    folder = _destination(roots, body.get("folder", ""))
    options = model_packages.choices(base)
    require(isinstance(parts, dict) and parts.keys() == options.keys() and isinstance(local, dict)
            and local.keys() <= options.keys() and all(isinstance(v, str) for v in local.values()),
            "请逐项选择下载精度或本地文件")
    components, transfers, entries, stamps = {}, [], [], []
    total = resumed = 0
    name = REGISTRY.models[base].label
    for part, variants in options.items():
        code = parts[part]
        if code == "skip":
            continue
        if code == "local":
            path = resolve_path(roots, "model." + part, local.get(part))
            components[part] = path
            stamps.append(file_stamp(path.stat()))
            entries.append(dict(part=part, path=str(path), status="selected", bytes=0, remaining=0))
            continue
        choice = next((p for p in variants if p.code == code), None)
        require(choice is not None, "不支持此底模的存储精度，请重新选择")
        if part in ("transformer", "text_encoder"):
            name += " · " + choice.label
        # Explicit component paths avoid mixing files from two precision choices.
        directory = plain_path(folder / choice.relative(base, part))
        components[part] = directory
        for file in choice.files:
            path = plain_path(directory / file.name)
            status, done, stamp = _file_status(path, file)
            stamps.append(stamp)
            entries.append(dict(part=part, path=str(path), status=status, bytes=file.size, remaining=file.size - done,
                                repository=file.repo, filename=file.remote))
            total += file.size
            resumed += done
            transfers.append((file, path, status, done))
    require(transfers, "请至少选择一个要下载的分件。已有全部分件时可使用「扫描本地模型」。")
    stamps.extend(local_stamps(roots, base, {k: local[k] for k in options if parts[k] == "local"}))
    existing = next(p for p in [folder, *folder.parents] if p.is_dir())
    info = dict(base=base, name=name, source=source, folder=str(folder), files=entries, total=total,
                remaining=total-resumed, complete=len(components) == len(options))
    info["proof"] = fingerprint([info, stamps])
    info["free"] = shutil.disk_usage(existing).free
    info["offline"] = transfer.offline({"offline": False})
    return Plan(info, transfers, components, folder, name)


class Downloads:
    def __init__(self, library):
        self.library = library
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.worker = None
        self.state = {"status": "idle"}

    def progress(self):
        with self.lock:
            return dict(self.state)

    def _update(self, **fields):
        with self.lock:
            self.state.update(fields)

    def close(self):
        self.cancelled.set()
        if self.worker:
            self.worker.join(timeout=1)

    def cancel(self, job):
        with self.lock:
            require(job and self.state.get("job") == job, "下载任务已变化，请刷新", status=409)
            self.cancelled.set()
            return self.progress()

    def _check(self):
        if self.cancelled.is_set() or self.library.store.closing:
            raise Stopped

    def start(self, body):
        plan = prepare(self.library.roots, body)
        info = plan.review
        require(body.get("proof") == info["proof"], "文件或下载选项已变化，请重新预览", status=409)
        require(not info["offline"] or all(e["status"] in ("selected", "local") for e in info["files"]),
                "环境处于离线模式，请使用本地文件")
        require(info["remaining"] <= info["free"], "可用磁盘空间不足")
        with self.lock:
            require(not self.library.store.closing and not (self.worker and self.worker.is_alive()),
                    "已有下载在进行或服务正在关闭", status=409)
            self.cancelled.clear()
            self.state = dict(status="running", phase="prepare", job=uuid.uuid4().hex, name=plan.title,
                              folder=str(plan.folder), total=info["total"], done=info["total"] - info["remaining"],
                              request={k: body[k] for k in ("base", "parts", "local", "folder", "source") if k in body})
            self.worker = threading.Thread(target=self._run, args=(plan,), daemon=True, name="lp-model-download")
            self.worker.start()
            return self.progress()

    def _run(self, plan):
        try:
            self._transfer(plan)
            self._check()
            added = None
            if plan.review["complete"]:
                self._update(phase="inspect", speed=0)
                roots = self.library.roots
                roots.add("models", plan.folder)
                params = {BASE: plan.review["base"]}
                for part, folder in plan.components.items():
                    params["model." + part] = roots.reference(folder, ("models",))
                info = verify(roots, params)
                require(info.get("proof"), "文件已保存，模型分件尚不完整，请重新扫描")
                self._check()
                added = add_model(self.library, plan.title, params)
            self._update(status="complete", item=added, done=plan.review["total"], speed=0)
        except Stopped:
            self._update(status="paused", speed=0)
        except Exception as exc:
            self._update(status="failed", error=str(exc)[:600] or type(exc).__name__, speed=0)

    def _transfer(self, plan):
        self._check()
        info = plan.review
        source = info["source"]
        pending = [file for file, _, _, done in plan.transfers if done < file.size]
        order = [source] if source != "auto" else list(hubs.SOURCES)
        if source == "auto" and pending:
            self._update(phase="probe")
            rates = hubs.rank(max(pending, key=lambda f: f.size))
            order = [r["source"] for r in rates]
            self._update(rates=rates)
        completed = info["total"] - info["remaining"]
        for file, path, status, resume in plan.transfers:
            self._check()
            completed -= resume
            started = time.monotonic()
            self._update(file=file.name, speed=0)

            def report(phase, selected, done, *, begin=started, initial=resume, offset=completed):
                speed = max(0, round((done - initial) / max(.001, time.monotonic() - begin)))
                self._update(phase=phase, source=selected, done=offset + done,
                             speed=speed if phase == "download" else 0)

            hubs.acquire(file, path, () if status == "local" else order, report, self._check)
            completed += file.size
            self._update(done=completed, speed=0)
