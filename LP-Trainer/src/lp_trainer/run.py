"""Run identity, immutable configuration, stage coordination and stop requests."""

import os
import signal
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from . import __version__
from .components import registry
from .components.selection import Selection
from .config_fields import COMMON_FIELDS
from .control import STAGES, StageRequest, activity, control_dir, stop_pending
from .control import request_stop as request_stop
from .data.samples import build_manifest, check_data, manifest_digest
from .files import (
    UserError,
    empty_directory,
    exclusive_lock,
    fingerprint,
    lock_held,
    plain_path,
    read_json,
    unchanged,
    validate_name,
)
from .identity import execution_identity, snapshot_config, snapshot_defaults, verify_identity
from .plan import training_plan
from .runtime import event, event_record
from .snapshots import publish, read_inputs
from .validation import check_resume_source, preflight, verify_adapter_sources


def reserve(output, managed):
    if output["directory"]:
        folder = plain_path(Path(output["directory"]))
        if managed and empty_directory(folder):
            return folder
        try:
            folder.mkdir(parents=True)
        except FileExistsError as exc:
            raise UserError(f"输出已存在，拒绝复用 {folder}") from exc
        return folder
    if managed:
        raise UserError("管理器启动必须指定 output.directory")
    parent = plain_path(Path(output["parent"]))
    parent.mkdir(parents=True, exist_ok=True)
    prefix = f"{output['name']}-{date.today():%Y%m%d}"
    for index in range(1, 100000):
        folder = parent / f"{prefix}-{index:03d}"
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise UserError(f"没有可用的独占输出目录 {parent}")


@dataclass
class Run:
    directory: Path
    run_id: str
    cfg: dict
    parts: dict
    inputs: dict
    control: Path
    interrupted: bool = False
    journal_failed: bool = False
    resume_source: dict | None = None
    adapter_sources: dict | None = None

    selection: Selection = field(init=False, repr=False)
    resources: dict = field(init=False, repr=False, default_factory=dict)
    _configuration: str = field(init=False, repr=False)
    _activity: tuple | None = field(init=False, repr=False, default=None)
    _snapshot: str | None = field(init=False, repr=False, default=None)
    stage_request: StageRequest | None = field(init=False, repr=False, default=None)
    boundary: object | None = field(init=False, repr=False, default=None)

    def __post_init__(self):
        self.selection = registry.REGISTRY.resolve(self.cfg)
        self._configuration = fingerprint([self.cfg, self.parts, self.resume_source, self.adapter_sources])

    def check_initialization(self):
        check_resume_source(self.cfg, self.resume_source)
        verify_adapter_sources(self.cfg, self.selection, self.adapter_sources)

    @property
    def component(self):
        return self.selection.model

    @property
    def adapter(self):
        return self.selection.adapter

    @property
    def identity(self):
        """Bind the trajectory to training inputs, independently of preview settings."""
        return execution_identity(self.cfg, self.parts, self.inputs)

    def emit(self, kind, **values):
        self._append(event(self.run_id, kind, **values))

    def _append(self, record):
        # A log write must never prevent a checkpoint or a safe stop.
        if not self.journal_failed:
            try:
                journal = plain_path(self.directory / "events.jsonl")
                if journal.exists() and journal.stat().st_nlink != 1:
                    raise UserError("日志文件存在多个硬链接")
                with journal.open("a", encoding="utf8", newline="\n") as f:
                    f.write(record + "\n")
            except (OSError, UserError) as exc:
                self.journal_failed = True
                event(self.run_id, "warning", message=f"日志写入失败 {exc}")

    def stopping(self):
        self.interrupted = (self.interrupted or stop_pending(self)
                            or (self.stage_request is not None and self.stage_request.pending()))
        return self.interrupted

    @contextmanager
    def coordinate(self):
        with exclusive_lock(self.directory / ".sequence.lock"), activity(self, "run") as owner:
            yield owner["stage_id"]

    @contextmanager
    def stage(self, name, *, sequence_id=None):
        if name not in STAGES:
            raise UserError(f"未知任务阶段 {name}")
        with lock(self.directory):
            if (fingerprint([self.cfg, self.parts, self.resume_source, self.adapter_sources]) != self._configuration
                    or manifest_digest(self.inputs) != self.inputs["digest"]):
                raise UserError("组件或配置在任务绑定后发生变化，拒绝启动阶段")
            if self._snapshot != fingerprint(read_json(plain_path(self.directory / "resolved.json"))):
                raise UserError("运行清单在阶段启动前已刷新或改变，请重新打开任务")
            if any((self.directory / file).exists() for file in ("training.started", "result.json")):
                raise UserError("该任务已启动过训练，请选择保存点并在新目录恢复")
            if name == "train":
                for child in ("checkpoints", "exports", "samples"):
                    existing = plain_path(self.directory / child)
                    if existing.exists() and not empty_directory(existing):
                        raise UserError(f"任务含有历史训练产物，拒绝复用 {existing}")
            with activity(self, name, sequence_id=sequence_id) as live:
                self.emit("stage", stage=name, status="started", stage_id=live["stage_id"])
                old = {}

                def interrupt(*_):
                    self.interrupted = True

                try:
                    for sig in (signal.SIGINT, getattr(signal, "SIGBREAK", None)):
                        if sig is not None:
                            old[sig] = signal.signal(sig, interrupt)
                    if name == "train":
                        self.check_initialization()
                    unchanged(self.parts)
                    check_data(self.cfg["data"], self.inputs)
                    yield
                except Exception as exc:
                    # The CLI reports the exception to stdout once. Persist it only
                    # for a stage we actually own, including its input checks.
                    self._append(event_record(self.run_id, "error", stage=name,
                                              message=str(exc), error_type=type(exc).__name__))
                    raise
                finally:
                    for sig, handler in old.items():
                        signal.signal(sig, handler)


def lock(directory):
    return exclusive_lock(directory / ".stage.lock")


def prepare(cfg, *, run_id=None, managed=False, control=None, stage_request=None, resume_sha256=None):
    if managed and not run_id:
        raise UserError("管理器启动必须传入 --run-id")
    key = validate_name(run_id or uuid.uuid4().hex, "run_id")
    out = cfg["output"]
    if managed and not out["directory"]:
        raise UserError("管理器启动必须指定 output.directory")
    explicit = plain_path(Path(out["directory"])) if out["directory"] else None
    external = control_dir(explicit, key, control) if control is not None else None
    if out["directory"] and os.path.lexists(out["directory"]):
        if not managed or not empty_directory(Path(out["directory"])):
            raise UserError(f"输出已存在，拒绝复用 {out['directory']}")
    event(key, "stage", stage="prepare", status="started")
    def emit(kind, **kw):
        if stage_request:
            stage_request.check()
        event(key, kind, **kw)

    checked = preflight(cfg, acquire=True, emit=emit, check=stage_request.check if stage_request else None,
                        resume_sha256=resume_sha256)
    if stage_request:
        stage_request.check()
    selection, parts = checked.selection, checked.parts
    manifest = checked.manifest
    directory = reserve(out, managed)
    ctrl = external or control_dir(directory, key, None)
    run = Run(directory, key, cfg, parts, manifest, ctrl, resume_source=checked.resume_source,
              adapter_sources=checked.adapter_sources)
    # An exclusive marker protects races with managed, pre-created directories.
    identity = run.identity
    with lock(directory):
        run._snapshot = publish(directory, {
            "engine_version": __version__, "run_id": key, "config": cfg,
            "directory": str(directory), **selection.ids, "components": parts,
            "resume_source": run.resume_source, "adapter_sources": run.adapter_sources,
            "identity": identity, "contract": identity["contract"], "control": str(ctrl),
        }, manifest)
    mode = cfg["data"].get("slider_mode", "off")
    run.emit("prepared", **selection.ids, directory=str(directory), items=len(manifest["samples"]),
             estimates=checked.estimates, **({"slider_mode": mode} if mode != "off" else {}))
    return run


def reopen(cfg, directory, run_id, control=None, *, refresh=False):
    directory = plain_path(Path(directory))
    if refresh:
        if not plain_path(directory / "resolved.json").is_file():
            raise UserError("刷新前请先准备有效的任务目录")
        with lock(directory):
            if lock_held(directory / ".sequence.lock") or any(
                    (directory / k).exists() for k in ("training.started", "result.json")):
                raise UserError("运行或训练启动后不能更新输入")
            if cfg["resume"]["state"]:
                raise UserError("完整恢复必须保留原始数据，请另建任务")
            return _open(cfg, directory, run_id, control, refresh=True)
    return _open(cfg, directory, run_id, control, refresh=False)


def _open(cfg, directory, run_id, control, *, refresh):
    data = read_json(plain_path(directory / "resolved.json"))
    key = validate_name(run_id, "run_id")
    original = snapshot_defaults(snapshot_config(data))
    if "ram_cache_mib" not in original["runtime"]:
        amount = COMMON_FIELDS["runtime.ram_cache_mib"].default
        original = {**original, "runtime": {**original["runtime"], "ram_cache_mib": amount}}
    if "compute_mode" in cfg["runtime"] and "compute_mode" not in original["runtime"]:
        original = {**original, "runtime": {**original["runtime"], "compute_mode": "deterministic"}}
    if cfg == data["config"]:
        cfg = original
    if data.get("run_id") != key or original != cfg or Path(data["directory"]) != directory:
        raise UserError("运行编号、已绑定配置、底模、微调算法或目录不一致")
    ctrl = control_dir(directory, key, control or data["control"])
    if ctrl != Path(data["control"]):
        raise UserError("控制目录与原始绑定不一致")
    if "parts_digest" in data and data["parts_digest"] != fingerprint(data["components"]):
        raise UserError("准备后的模型文件清单损坏或发生改变")
    manifest = read_inputs(directory, data, recover=refresh)
    run = Run(directory, key, cfg, data["components"], manifest, ctrl,
              resume_source=data.get("resume_source"), adapter_sources=data.get("adapter_sources"))
    verify_identity(data["identity"], run.identity)
    run._snapshot = fingerprint(data)
    if refresh:
        unchanged(run.parts)
        run.check_initialization()
        inputs = build_manifest(cfg, run.parts)
        training_plan(cfg["training"], inputs["samples"])
        run.inputs = inputs
        identity = run.identity
        data.update(identity=identity, contract=identity["contract"], config=cfg,
                    **run.selection.ids, engine_version=__version__)
        run._snapshot = publish(directory, data, inputs, refresh=True)
    return run
