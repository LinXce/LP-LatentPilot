"""Opt-in update-boundary safeguards. Rotation only examines checkpoints this process published."""

import shutil
import time
import uuid
from collections import OrderedDict

from . import checkpoint
from .files import UserError, plain_path, read_json, sha256, write_json
from .optimizer_spec import buffer_bytes

AUTOMATIC = ("scheduled", "timer")
_GIB = 2**30


def save_bytes(params, args, output):
    """Allow room for one state and matching exports, including metadata and small scalar tensors."""
    count = sum(p.numel() for p in params.values())
    averaged = bool(args.get("ema_window"))
    buffers = buffer_bytes(args["optimizer"], count, [p.shape for p in params.values()], args)
    state = 4 * (1 + int(averaged))
    weights = (4 if output["precision"] == "fp32" else 2) * (1 + int(averaged and output.get("export_ema", True)))
    aux = 0
    if output.get("dora_format", "comfy") == "comfy":
        aux = state * sum(p.numel() for key, p in params.items() if key.endswith(".magnitude"))
    return count * (state + weights) + buffers + aux + 4096 * len(params) + 2**20


def _files(path, manifest):
    """Refuse redirects, extra files, unexpected directories and hard links."""
    if sha256(plain_path(path / "manifest.json")) != manifest:
        raise UserError("检查点清单在保存后发生了变化")
    info = read_json(path / "manifest.json")
    files = checkpoint.payloads(info["optimizer_name"], info["ema"], info.get("dora_comfy", False)) + ("manifest.json",)
    names = set(files) | {"optimizer", "rng"}
    for folder in (path, path / "optimizer", path / "rng"):
        entries = {plain_path(p).relative_to(path).as_posix() for p in plain_path(folder).iterdir()}
        if entries != {s for s in names if (path / s).parent == folder}:
            raise UserError("检查点中含有不在清单中的文件")
    for name in files:
        file = plain_path(path / name)
        if not file.is_file() or file.stat().st_nlink != 1:
            raise UserError("检查点文件已被替换或有其他链接")
    return files


def _retire(run, old, digest, successor):
    root = plain_path(run.directory / "checkpoints")
    path = plain_path(root / f"step_{old:08d}")
    files = _files(path, digest)
    state = checkpoint.inspect_state(path, run.identity)
    if (state["step"] != old or state["run_id"] != run.run_id or state.get("purpose") not in AUTOMATIC
            or old >= successor):
        raise UserError("待清理的检查点归属不符")
    # Record the intentional omission separately from the optional training log.
    # A receipt is ignored while the original path is still present.
    receipt = plain_path(root / ".retired" / f"{old:08d}.json")
    write_json(receipt, {"run_id": run.run_id, "step": old, "successor": successor}, replace=False)
    quarantine = plain_path(root / (".retiring-" + uuid.uuid4().hex))
    path.rename(quarantine)
    try:
        _files(quarantine, digest)
    except (OSError, ValueError, KeyError):
        if not path.exists():
            quarantine.rename(path)
        raise
    # Never recursively remove an output directory or traverse an unknown file.
    for name in files:
        plain_path(quarantine / name).unlink()
    for folder in (quarantine / "optimizer", quarantine / "rng", quarantine):
        plain_path(folder).rmdir()
    run.emit("checkpoint_retired", step=old, successor=successor,
             message=f"按保留策略清理第 {old} 步自动检查点，已核验第 {successor} 步状态")


class CheckpointPolicy:
    def __init__(self, run, params):
        self.run = run
        args = run.cfg["training"]
        self.interval = args.get("checkpoint_minutes", 0) * 60
        self.keep = args.get("checkpoint_keep", 0)
        self.reserve = args.get("checkpoint_reserve_gib", 0.)
        self.space = save_bytes(params, args, run.cfg["output"]) if self.reserve else 0
        self.last = time.monotonic()
        self.next_check = 0.
        self.automatic = OrderedDict()
        self.frozen = False

    def timed(self):
        return bool(self.interval and time.monotonic() - self.last >= self.interval)

    def low_disk(self, pending):
        if not self.reserve or (not pending and time.monotonic() < self.next_check):
            return False
        self.next_check = time.monotonic() + 30
        try:
            free = shutil.disk_usage(self.run.directory).free
        except OSError as exc:
            self.run.emit("warning", message=f"无法检查输出盘空间，将在下次更新时段重试。{exc}")
            return False
        if free / _GIB > self.reserve + self.space * (2 if pending else 1) / _GIB:
            return False
        self.run.emit("warning", code="disk_guard", free_bytes=free,
                      message=f"输出盘仅余 {free / _GIB:.2f} GiB，接近预留值 {self.reserve:g} GiB，尝试保存后停止")
        return True

    def protect(self, step):
        # An on-demand save may coincide with a scheduled one.
        self.automatic.pop(step, None)

    def published(self, directory, step):
        if self.keep and not self.frozen:
            self.automatic[step] = sha256(plain_path(directory / "manifest.json"))

    def committed(self, directory, step):
        self.last = time.monotonic()
        if self.frozen or step not in self.automatic or len(self.automatic) <= self.keep:
            return
        state = checkpoint.inspect_state(directory, self.run.identity)
        if (state["run_id"] != self.run.run_id or state["step"] != step
                or state.get("purpose") not in AUTOMATIC
                or sha256(plain_path(directory / "manifest.json")) != self.automatic[step]):
            raise UserError("新检查点核验未通过，保留所有旧检查点")
        old, digest = next(iter(self.automatic.items()))
        try:
            _retire(self.run, old, digest, step)
            self.automatic.pop(old)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.frozen = True
            self.run.emit("warning", message=f"第 {old} 步检查点无法安全清理，本次任务暂停自动清理。{exc}")
