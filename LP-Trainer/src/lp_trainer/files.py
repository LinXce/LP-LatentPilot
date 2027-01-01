"""File operations shared by snapshots, caches, checkpoints and exports."""

import errno
import hashlib
import json
import os
import re
import uuid
from contextlib import contextmanager
from pathlib import Path


class UserError(ValueError):
    """An actionable input or run integrity error."""


def validate_name(value: str, label: str) -> str:
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or len(value) > 120 or value.endswith(".")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
            or re.fullmatch(r"(?i:con|conin\$|conout\$|prn|aux|nul|(?:com|lpt)[1-9¹²³]) *(?:\..*)?", value)):
        raise UserError(f"{label} 不是安全的文件名")
    return value


def fingerprint(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def sha256(path: Path, *, on_read=None) -> str:
    with path.open("rb") as f:
        if on_read is None:
            return hashlib.file_digest(f, "sha256").hexdigest()
        digest = hashlib.sha256()
        chunk = memoryview(bytearray(2**20))
        while size := f.readinto(chunk):
            digest.update(chunk[:size])
            on_read(size)
        return digest.hexdigest()


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise UserError(f"预期 JSON 对象 {path}")
    return data


def plain_path(path: Path) -> Path:
    """Do not follow an output redirect, even if its destination is missing."""
    path = Path(os.path.abspath(path))
    for item in (path, *path.parents):
        if item.is_symlink() or item.is_junction():
            raise UserError(f"写入路径含链接或目录联接 {item}")
    return path


def enclosing_run(path: Path, *, include_self: bool = True) -> Path | None:
    """Find the nearest run markers without reading or trusting their contents."""
    candidates = (path, *path.parents) if include_self else path.parents
    for directory in candidates:
        if (directory / "resolved.json").is_file() and (directory / "inputs.json").is_file():
            return directory
    return None


@contextmanager
def atomic_file(path: Path, *, replace: bool = True):
    """Close and flush a sibling file before exposing it to readers."""
    path = plain_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        yield tmp
        with tmp.open("rb+") as fp:
            os.fsync(fp.fileno())
        if replace:
            os.replace(tmp, path)
        elif os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, data, *, replace=True) -> None:
    with atomic_file(path, replace=replace) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
                       + "\n", encoding="utf-8", newline="\n")


def _try_lock(stream):
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise
    return True


@contextmanager
def exclusive_lock(path: Path):
    """One writer per resource. The OS releases this lock even after a crash."""
    with plain_path(path).open("a+b") as stream:
        if not _try_lock(stream):
            raise UserError(f"另一进程正在使用 {path.parent}")
        yield


def lock_held(path: Path) -> bool:
    """A stale JSON record alone cannot establish that a worker is alive."""
    try:
        with plain_path(path).open("r+b") as stream:
            return not _try_lock(stream)
    except FileNotFoundError:
        return False


def empty_directory(path: Path) -> bool:
    return path.is_dir() and next(path.iterdir(), None) is None


def file_stamp(stat):
    """Keep the filesystem identity separate from portable model content digests."""
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "file_id": f"{stat.st_dev}:{stat.st_ino}", "ctime_ns": stat.st_ctime_ns}


def unchanged(parts):
    for component in parts.values():
        for entry in component["files"]:
            path = Path(entry["path"])
            if not path.is_file():
                raise UserError(f"缺失本地文件 {path}")
            s = path.stat()
            stamp = file_stamp(s)
            # Old snapshots only recorded length and modification time.
            fields = ("size", "mtime_ns", *(k for k in ("ctime_ns", "file_id") if k in entry))
            if (any(stamp[k] != entry[k] for k in fields)
                    or (entry.get("sha256")
                        and (s.st_size <= 4 * 2**20 or path.suffix.lower() in (".json", ".jinja", ".txt"))
                        and sha256(path) != entry["sha256"])):
                raise UserError(f"准备后模型文件发生变化 {path}")
