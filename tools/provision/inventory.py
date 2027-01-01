"""Allowlisted CPython and installed wheel files for a relocatable Windows runtime."""

import base64
import hashlib
import os
import re
import stat
import sys
from importlib import metadata
from pathlib import Path, PureWindowsPath

from lp_trainer.files import UserError, plain_path, sha256, validate_name

BOOT_PATH = ".\nLib\nDLLs\n"
RUNTIME_PATH = BOOT_PATH + "Lib/site-packages\n../../LP-Trainer/src\n"
PTH = "python312._pth"
_TOP = ("LICENSE.txt", "python.exe", "pythonw.exe", "python3.dll", "python312.dll",
        "vcruntime140.dll", "vcruntime140_1.dll")
_EXCLUDE = {"site-packages", "test", "tests", "__pycache__", "idlelib", "turtledemo",
            "demos", "nmake", "tix8.4.3"}
_OMIT = {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json"}


def platform_check():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        raise UserError("独立安装需要 Windows x64 和 64 位 CPython 3.12")
    if __import__("sysconfig").get_platform() != "win-amd64":
        raise UserError("当前依赖包仅支持 Windows x64")


def relative(name: str):
    if (not isinstance(name, str) or not name or "\\" in name or len(name) > 500
            or PureWindowsPath(name).drive or PureWindowsPath(name).root):
        raise UserError("安装包文件名无效")
    for part in name.split("/"):
        validate_name(part, "安装包路径")
    return Path(name)


def reader(source):
    """Reject directory junctions and file links. Cache parent checks only for this one walk."""
    base = plain_path(source)
    seen = {base}

    def checked_file(name):
        rel = relative(name)
        path, folder = base / rel, base
        for part in rel.parts[:-1]:
            folder = folder / part
            if folder in seen:
                continue
            info = folder.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise UserError("安装包目录含链接或重解析点")
            seen.add(folder)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise UserError(f"不是常规安装文件 {name}")
        return path

    return checked_file


def checked(source, name):
    return reader(source)(name)


def python_files(source):
    yield from _TOP
    for top in ("Lib", "DLLs", "tcl"):
        if not (source / top).is_dir():
            raise UserError(f"缺少 CPython 组件 {top}")
        for current, dirs, files in os.walk(source / top):
            base = Path(current)
            if base.is_junction() or base.is_symlink():
                raise UserError("解释器目录不可包含链接")
            dirs[:] = sorted(d for d in dirs if d.casefold() not in _EXCLUDE)
            for name in sorted(files):
                item = base / name
                if item.suffix.lower() in (".pyc", ".pyo", ".pdb", ".lib", ".ps1", ".csh",
                                            ".sh", ".bat", ".cmd", ".exe", ".pth"):
                    continue
                if name.startswith(("_test", "_ctypes_test", "sitecustomize", "usercustomize")):
                    continue
                if top == "DLLs" and item.suffix.lower() not in (".pyd", ".dll"):
                    continue
                yield item.relative_to(source).as_posix()


def python_index(source):
    items = {}
    file = reader(source)
    for name in python_files(source):
        path = file(name)
        items[name] = [path.stat().st_size, sha256(path)]
    return items


def wheel_index(site, lock):
    """Read data files from wheel RECORD only. Skip launchers outside site-packages and local metadata."""
    selected = {}
    for dist in metadata.distributions(path=[str(site)]):
        name = re.sub(r"[-_.]+", "-", dist.name or "").lower()
        if name in lock and dist.version == lock[name]:
            if name in selected:
                raise UserError(f"本地环境里存在重复的 {name}，请使用干净的构建环境")
            selected[name] = dist
    if missing := lock.keys() - selected.keys():
        raise UserError("本地环境缺少指定版本的 " + "、".join(sorted(missing)))
    items = {}
    for dist in selected.values():
        rows = dist.files
        if not rows:
            raise UserError(f"缺少 {dist.name} 的安装记录")
        for item in rows:
            if (".." in item.parts or item.name in _OMIT or "__pycache__" in item.parts
                    or item.suffix.lower() in (".pyc", ".pyo", ".pth")):
                continue
            if not item.hash or item.hash.mode != "sha256" or item.size is None:
                raise UserError(f"无法核验 {dist.name} 的文件清单")
            name = item.as_posix()
            relative(name)
            if name in items:
                raise UserError(f"多份依赖声明了同一个文件 {name}")
            items[name] = [item.size, base64.urlsafe_b64decode(item.hash.value + "==").hex()]
    return items


def validate_index(items, *, limit=8 << 30):
    if not isinstance(items, dict) or not items or len(items) > 100_000:
        raise UserError("安装包文件清单无效")
    seen = set()
    size = 0
    for name, row in items.items():
        relative(name)
        key = name.casefold()
        if (key in seen or not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int
                or row[0] < 0 or not isinstance(row[1], str) or not re.fullmatch("[0-9a-f]{64}", row[1])):
            raise UserError("安装包包含重名或无效记录")
        seen.add(key)
        size += row[0]
        if size > limit:
            raise UserError("安装包超出允许的解压大小")
    return size


def transfer(src, dest, record, name):
    checksum = hashlib.sha256()
    count = 0
    while piece := src.read(2**20):
        count += len(piece)
        if count > record[0]:
            raise UserError(f"文件大小不符 {name}")
        checksum.update(piece)
        if dest is not None:
            dest.write(piece)
    if count != record[0] or checksum.hexdigest() != record[1]:
        raise UserError(f"文件校验不通过 {name}")


def verify_files(folder, rows, progress=None):
    """Verify an existing runtime or an offline build input without copying it."""
    size = validate_index(rows)
    file_at = reader(folder)
    for i, (name, rec) in enumerate(rows.items()):
        if progress and i % 500 == 0:
            progress(i, len(rows))
        with file_at(name).open("rb") as src:
            transfer(src, None, rec, name)
    return size


def copy_files(source, target, index, *, from_scratch=False):
    file = reader(source)
    folders = set()
    for name, rec in index.items():
        path = file(name)
        dest = target / name
        if dest.parent not in folders:
            dest.parent.mkdir(parents=True, exist_ok=True)
            folders.add(dest.parent)
        if from_scratch:
            # Only for a private pip --target directory on the same volume.
            # Move just the verified RECORD entries, never an entire site-packages.
            stat_info = path.stat()
            if (stat_info.st_nlink != 1 or stat_info.st_size != rec[0] or sha256(path) != rec[1]
                    or dest.exists()):
                raise UserError(f"文件校验不通过 {name}")
            try:
                path.rename(dest)
                continue
            except PermissionError:
                # A scanner can temporarily deny a rename while still allowing
                # reads. Retain exclusive creation and full verification below.
                pass
        with path.open("rb") as src, dest.open("xb") as out:
            transfer(src, out, rec, name)
