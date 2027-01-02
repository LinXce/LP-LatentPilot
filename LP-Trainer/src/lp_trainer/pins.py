"""Distribution locks shared with the stdlib bootstraps. No installers run here."""

import re
import sys
import time
import uuid
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

from .files import UserError, exclusive_lock, fingerprint, lock_held, plain_path, read_json

MANAGED = "lp-runtime.json"
LOCKS = ("torch-cu130", "win-cu130", "service-win-cu130")
_VERSION = re.compile(r"[0-9][a-zA-Z0-9.+_-]{0,62}")


def pins(trainer: Path) -> dict[str, str]:
    """Read exactly the three shipped lock files. Never pass requirements text to a shell."""
    result = {}
    for name in LOCKS:
        file = plain_path(trainer / f"requirements-{name}.txt")
        for line in file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or (
                    name == "win-cu130" and line == "-r requirements-torch-cu130.txt"):
                continue
            package, _, version = line.partition("==")
            if (not re.fullmatch("[a-z0-9][a-z0-9-]{0,62}", package) or not _VERSION.fullmatch(version)
                    or package in result):
                raise UserError(f"{file.name} 仅支持不重复的固定依赖版本")
            result[package] = version
    if not {"torch", "safetensors", "pillow", "fastapi", "uvicorn", "bitsandbytes"} <= result.keys():
        raise UserError("Windows 训练和服务依赖清单不完整")
    return result


def linux_packages(trainer: Path) -> dict[str, dict]:
    """Read the Linux CUDA wheel manifest without importing any installed packages."""
    data = read_json(plain_path(trainer.parent / "tools/linux/wheels.json"))
    rows = data.get("cu130")
    if (data.get("format") != 1 or data.get("target") != "cp312-manylinux_2_28_x86_64"
            or not isinstance(rows, dict)
            or not {"torch", "bitsandbytes", "triton", "nvidia-cuda-runtime", "fastapi",
                    "uvicorn", "safetensors", "pillow"} <= rows.keys()
            or any(not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name)
                   or not isinstance(row, dict) or not isinstance(row.get("version"), str)
                   or not _VERSION.fullmatch(row["version"]) for name, row in rows.items())
            or not rows["torch"]["version"].endswith("+cu130")):
        raise UserError("Linux CUDA 13.0 依赖清单不完整")
    return rows


def installed(name):
    try:
        value = metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    return value if isinstance(value, str) and _VERSION.fullmatch(value) else "unknown"


def runtime_busy(project: Path) -> bool:
    uses = plain_path(project / "local/runtime-users")
    return any(lock_held(path) for path in uses.glob("*.lock"))


def _runtime_home():
    runtime = Path(sys.prefix)
    if runtime.name == "runtime" and runtime.parent.name == "local" and (runtime / MANAGED).is_file():
        return runtime.parent
    # Editable source installs can serve a custom --home. They must still hold
    # the checkout's update lock, even when its default user/ doesn't exist.
    trainer = Path(__file__).absolute().parents[2]
    if trainer.name == "LP-Trainer" and (trainer.parent / "tools/source.py").is_file():
        return trainer.parent / "local"
    return None


@contextmanager
def using_runtime():
    """Protect each live CLI, worker and service, including those with an explicit --home."""
    local = _runtime_home()
    if local is None:
        yield
        return
    uses = plain_path(local / "runtime-users")
    uses.mkdir(exist_ok=True, parents=True)
    file = uses / (uuid.uuid4().hex + ".lock")
    try:
        with exclusive_lock(file):
            # Publish before checking. Installation takes setup.lock before checking readers.
            for _ in range(10):
                if not lock_held(local / "setup.lock"):
                    break
                time.sleep(0.05)
            else:
                raise UserError("项目正在安装或修复，请稍后再试")
            yield
    finally:
        try:
            file.unlink(missing_ok=True)
        except OSError:
            pass  # A stale, unlocked file never counts as an active reader.


def managed(runtime: Path) -> dict | None:
    path = plain_path(runtime / MANAGED)
    if not path.exists():
        return None
    record = read_json(path)
    if (record.get("format") != 1 or record.get("product") != "LP-LatentPilot"
            or not isinstance(record.get("engine"), str) or not _VERSION.fullmatch(record["engine"])
            or not isinstance(record.get("lock"), str) or not re.fullmatch("[a-f0-9]{64}", record["lock"])):
        raise UserError("无法核验独立运行环境的安装记录")
    return record


def summary(trainer: Path, runtime: Path | None = None):
    """Version metadata only. File integrity is checked offline by the setup process."""
    runtime = runtime or Path(sys.prefix)
    try:
        record = managed(runtime)
        if record and record.get("platform") == "linux-x86_64":
            lock = {key: row["version"] for key, row in linux_packages(trainer).items()}
        elif sys.platform == "linux" and not record:
            return None
        else:
            lock = pins(trainer)
        changes = []
        for name, expected in lock.items():
            version = installed(name)
            if version != expected:
                changes.append({"package": name, "expected": expected, "version": version})
        return {"managed": bool(record), "count": len(lock), "differences": changes,
                "lock_changed": bool(record and record["lock"] != fingerprint(lock))}
    except (ValueError, OSError):
        return None
