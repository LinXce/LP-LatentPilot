"""Stop requests bind to a live worker or its coordinating run, never just a PID."""

import os
import re
import uuid
from contextlib import contextmanager
from pathlib import Path

from .files import UserError, lock_held, plain_path, read_json, validate_name, write_json
from .runtime import event

STAGES = ("cache-latents", "cache-text", "train")


def control_dir(directory, run_id, external):
    if external is None:
        if directory is None:
            raise UserError("缺少任务输出目录")
        return plain_path(directory / "control")
    path = plain_path(Path(external))
    own = directory is not None and path == directory / "control"
    if not own and (path.name != "control" or path.parent.name != run_id):
        raise UserError("外部控制目录必须绑定到本次任务编号")
    if path.exists() and not path.is_dir():
        raise UserError("控制目录被同名文件占用")
    if not own:
        for ancestor in path.parents:
            if (ancestor / "resolved.json").is_file() and (ancestor / "inputs.json").is_file():
                raise UserError("外部控制目录不能位于历史任务内")
    return path


def _token(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value) is not None


class ManagedStop(Exception):
    """A supervisor cancellation arrived before a trainable state existed."""


class StageRequest:
    """A one-use token is passed privately to just one worker, including during startup."""

    def __init__(self, directory, run_id, stage, external, token):
        if not _token(token) or not external or stage not in STAGES:
            raise UserError("受管阶段缺少有效控制目录或启动标识")
        self.path = control_dir(directory, run_id, external) / "manager.stop"
        self.expected = {"v": 1, "run_id": run_id, "stage": stage, "token": token}

    def pending(self):
        if not self.path.is_file():
            return False
        try:
            message = read_json(plain_path(self.path))
            return message == self.expected and type(message["v"]) is int
        except (OSError, ValueError):
            return False

    def check(self):
        if self.pending():
            raise ManagedStop


def live_record(directory, key, *, sequence=False):
    """Only a worker holding its OS lock may receive a stop."""
    name = "sequence" if sequence else "stage"
    path = plain_path(directory / ("sequence.json" if sequence else "active.json"))
    if not path.is_file() or not lock_held(directory / f".{name}.lock"):
        return None
    try:
        record = read_json(path)
    except FileNotFoundError:  # A worker retired between the two reads.
        return None
    if (record.get("run_id") != key or type(record.get("pid")) is not int or record["pid"] <= 0
            or record.get("stage") not in (("run",) if sequence else STAGES)
            or not _token(record.get("stage_id"))
            or ("sequence_id" in record and (sequence or not _token(record["sequence_id"])))):
        raise UserError("运行中的任务与目录归属不匹配")
    return record


@contextmanager
def activity(run, stage, *, sequence_id=None):
    """Caller owns the corresponding OS lock for the entire context."""
    sequence = stage == "run"
    record = {"run_id": run.run_id, "pid": os.getpid(), "stage": stage, "stage_id": uuid.uuid4().hex}
    parent = None
    if not sequence:
        parent = live_record(run.directory, run.run_id, sequence=True)
        if (parent or {}).get("stage_id") != sequence_id:
            raise UserError("阶段与负责本次运行的进程不匹配")
        if parent:
            record["sequence_id"] = sequence_id
    run.control.mkdir(parents=True, exist_ok=True)
    path = plain_path(run.directory / ("sequence.json" if sequence else "active.json"))
    write_json(path, record)
    run.interrupted = False
    run._activity = record, parent
    try:
        yield record
    finally:
        run._activity = None
        try:
            if read_json(path) == record:
                path.unlink()
        except (OSError, ValueError) as exc:
            run.emit("warning", message=f"阶段标记清理失败 {exc}")


def stop_pending(run):
    if run._activity is None:
        return False
    path = plain_path(run.control / "stop.request")
    if not path.is_file():
        return False
    try:
        message = read_json(path)
    except (OSError, ValueError):
        return False
    own, parent = run._activity
    if message == own or message == parent:
        return True
    # A request addressed to a child during its final writes must prevent the
    # coordinator from launching a new stage, even if that child already exited.
    return (own["stage"] == "run" and message.get("run_id") == own["run_id"]
            and message.get("sequence_id") == own["stage_id"] and message.get("stage") in STAGES
            and _token(message.get("stage_id")))


def request_stop(directory: Path):
    directory = plain_path(directory)
    info = read_json(plain_path(directory / "resolved.json"))
    key = validate_name(info.get("run_id"), "run_id")
    if Path(info["directory"]) != directory:
        raise UserError("运行中的任务与目录归属不匹配")
    active = live_record(directory, key) or live_record(directory, key, sequence=True)
    if active is None:
        raise UserError("任务没有正在运行的阶段，未发送停止请求")
    ctrl = control_dir(directory, key, info["control"])
    write_json(ctrl / "stop.request", active)
    event(key, "stop_requested", stage=active["stage"], pid=active["pid"], stage_id=active["stage_id"])
