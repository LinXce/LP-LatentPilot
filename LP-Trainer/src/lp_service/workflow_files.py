"""Standalone Canvas files. All paths here are relative to one service-owned tree."""

import hashlib
import json
import os
import re
import stat
from pathlib import Path

from lp_trainer.files import UserError, atomic_file, plain_path, validate_name

from .errors import Problem, require
from .library_content import validate
from .store import dump

SUFFIX = ".lpflow.json"
LIMIT = 2**21
_FAMILIES = {"moss_image_base": "MOSS", "moss_image_sft": "MOSS", "anima": "Anima", "krea2": "Krea2"}


def family(flow):
    bases = {n["params"].get("components.base_model", "moss_image_base")
             for n in flow["nodes"] if n["kind"] == "model"
             and isinstance(n["params"].get("components.base_model", ""), str)}
    folders = {_FAMILIES.get(base, "") for base in bases}
    return folders.pop() if len(folders) == 1 else ""


def filename(name):
    """Keep the display name in the document, including legal titles like 'A/B' and 'CON'."""
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().rstrip(". ") or "_"
    try:
        validate_name(stem, "工作流文件名")
    except UserError:
        stem = "_" + stem
    # Leave space for the temporary sibling used by atomic_file, including for emoji.
    codec, limit = ("utf-16-le", 384) if os.name == "nt" else ("utf-8", 192)
    return stem.encode(codec)[:limit].decode(codec, "ignore").rstrip(". ") + SUFFIX


def resolve(root, relative):
    parts = relative.split("/")
    require(relative.lower().endswith(SUFFIX) and all(
        p and p not in (".", "..") and "\\" not in p and ":" not in p for p in parts
    ), "工作流文件位置无效", code="file")
    return plain_path(root.joinpath(*parts))


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def stamp(s):
    # Windows DirEntry does not populate inode/device. Verify content separately on every read/write.
    identity = "" if os.name == "nt" else f"{s.st_dev}:{s.st_ino}:"
    return f"{identity}{s.st_size}:{s.st_mtime_ns}:{s.st_ctime_ns}"


def _regular(s):
    return stat.S_ISREG(s.st_mode) and not getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def directory(root):
    """Never follow a junction or a symlink. A failed scan must not look like an empty tree."""
    pending = [(plain_path(root), "")]
    while pending:
        parent, prefix = pending.pop()
        with os.scandir(parent) as entries:
            for entry in entries:
                try:
                    s = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    continue
                if stat.S_ISDIR(s.st_mode):
                    pending.append((Path(entry.path), prefix + entry.name + "/"))
                elif entry.name.lower().endswith(SUFFIX) and _regular(s):
                    yield prefix + entry.name, stamp(s)


def read_bytes(path):
    s = plain_path(path).stat(follow_symlinks=False)
    require(_regular(s) and s.st_size <= LIMIT, "工作流文件无效或超过 2 MiB", status=409, code="file")
    with path.open("rb") as f:
        data = f.read(LIMIT + 1)
    end = path.stat(follow_symlinks=False)
    require(len(data) <= LIMIT and stamp(s) == stamp(end) and os.path.samestat(s, end),
            "正在写入工作流文件，请刷新后重试", status=409, code="conflict")
    return data


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 字段重复")
    return obj


def decode(data):
    try:
        flow = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_object)
        info = validate(None, "workflow", flow)
        dump(flow).encode("utf-8")  # reject non-finite numbers and unpaired surrogates
        return flow, info
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise Problem("工作流文件格式有误，请先检查 JSON 或从备份恢复", status=409, code="file") from exc


def encode(flow):
    pretty = (json.dumps(flow, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if len(pretty) <= LIMIT:
        return pretty
    compact = dump(flow).encode()
    require(len(compact) <= LIMIT, "工作流超过 2 MiB")
    return compact


def checked(path, digest):
    try:
        data = read_bytes(path)
    except (OSError, UserError, Problem) as exc:
        raise Problem("工作流文件已移动、移除或无法读取，请刷新或另存为副本",
                      status=409, code="conflict") from exc
    require(checksum(data) == digest, "工作流文件已在其他程序中修改，请重新打开或另存为副本",
            status=409, code="conflict")
    return data


def write(path, data, *, expected=None):
    """Create exclusively, or replace only the exact revision that was backed up."""
    try:
        with atomic_file(path, replace=expected is not None) as tmp:
            tmp.write_bytes(data)
            if expected is not None:
                checked(path, expected)
    except FileExistsError as exc:
        raise Problem("该位置已有文件，请换一个名称", status=409, code="duplicate") from exc


def backup(home, key, data):
    require(re.fullmatch("[0-9a-f]{32}", key), "工作流编号无效")
    with atomic_file(home / "backups" / "workflows" / (key + SUFFIX)) as tmp:
        tmp.write_bytes(data)


def publish(home, destination, data, previous, row):
    """Back up the verified previous version for edits, renames and removals."""
    if previous is None:
        write(destination, data)
        return
    digest = row["file_hash"]
    old = checked(previous, digest)
    backup(home, row["id"], old)
    if destination is not None and destination == previous:
        write(destination, data, expected=digest)
        return
    if destination is not None:
        write(destination, data)
    try:
        checked(previous, digest)
        previous.unlink()
    except BaseException:
        if destination is not None:
            checked(destination, checksum(data))
            destination.unlink()
        raise
