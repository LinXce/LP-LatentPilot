"""Local source snapshots. Never stages files, creates commits or contacts a remote."""

import json
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from suite_files import (
    MAX_FILE,
    MAX_SUM,
    ROOT,
    SUITE,
    digest,
    is_link,
    validate_bytes,
    validate_path,
)

STORE = ROOT.parent / "_backups" / SUITE / "versions"
ID = re.compile(r"\d{8}-\d{6}-\d{6}")
ARCHIVE = f"{SUITE}.zip"
# The original manifests and ZIPs keep their own project name.
# Only these exact labels may be used to select a file or strip a ZIP prefix.
_PROJECTS = (SUITE, "LP-Training-Suite")


def outside_tree(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("请选择当前工作区以外的目录，防止备份被重复收集")
    return path


def snapshots(store: Path):
    if not store.exists():
        return []
    return sorted(
        p.name
        for p in store.iterdir()
        if ID.fullmatch(p.name) and not is_link(p) and (p / "manifest.json").is_file()
    )


def locate(store: Path, name: str) -> Path:
    if name == "latest":
        ids = snapshots(store)
        if not ids:
            raise ValueError("还没有本地快照")
        name = ids[-1]
    if not ID.fullmatch(name):
        raise ValueError("版本应为 list 中的快照编号或 latest")
    path = store / name
    if not path.is_dir() or is_link(path):
        raise ValueError(f"找不到本地快照 {name}")
    return path


def hashes(files: dict[str, bytes]):
    return {name: digest(data) for name, data in files.items()}


def metadata(path: Path) -> dict:
    file = path / "manifest.json"
    if not file.is_file() or is_link(file) or file.stat().st_size > MAX_FILE:
        raise ValueError(f"{path.name} 的清单缺失或未完成，请选择完整版本")
    info = json.loads(file.read_bytes())
    if info["format"] != 1 or info["id"] != path.name or info["project"] not in _PROJECTS:
        raise ValueError("快照版本或项目不匹配")
    return info


def load(store: Path, name: str = "latest") -> tuple[dict, dict[str, bytes]]:
    path = locate(store, name)
    info = metadata(path)
    archive = path / (info["project"] + ".zip")
    return info, read_archive(archive, info)


def read_archive(archive: Path, info: dict) -> dict[str, bytes]:
    name = info["id"]
    project = info["project"]
    if project not in _PROJECTS or archive.name != f"{project}.zip":
        raise ValueError(f"{name} 的归档名与项目不符")
    if is_link(archive) or not archive.is_file() or archive.stat().st_size > MAX_SUM + MAX_FILE:
        raise ValueError(f"{name} 的归档缺失或大小异常")
    raw = archive.read_bytes()
    if digest(raw) != info["sha256"]:
        raise ValueError(f"{name} 的归档摘要不符，已停止读取")
    data = {}
    seen = set()
    total = 0
    with ZipFile(BytesIO(raw)) as z:
        for entry in z.infolist():
            key = entry.filename.removeprefix(project + "/")
            validate_path(key)
            if key == entry.filename or key.casefold() in seen or entry.is_dir():
                raise ValueError(f"归档的文件名或层级错误 {entry.filename!r}")
            total += entry.file_size
            if entry.file_size > MAX_FILE or total > MAX_SUM:
                raise ValueError("归档超出源码大小范围")
            seen.add(key.casefold())
            data[key] = z.read(entry)
            validate_bytes(key, data[key])
    if not data or hashes(data) != info["files"]:
        raise ValueError(f"{name} 的逐文件核对未通过")
    return data


def save(store: Path, files: dict[str, bytes], note: str, versions: dict | None) -> Path:
    if not note.strip() or len(note) > 500 or not note.isprintable():
        raise ValueError("请提供 1 到 500 个字符的单行改动说明")
    now = datetime.now().astimezone()
    path = outside_tree(store) / now.strftime("%Y%m%d-%H%M%S-%f")
    path.mkdir(parents=True, exist_ok=False)
    archive = path / ARCHIVE
    with ZipFile(archive, "x", ZIP_DEFLATED) as z:
        for key, data in sorted(files.items()):
            z.writestr(SUITE + "/" + key, data)
    info = {
        "format": 1,
        "project": SUITE,
        "id": path.name,
        "time": now.isoformat(timespec="seconds"),
        "note": note,
        "versions": versions,
        "sha256": digest(archive.read_bytes()),
        "files": hashes(files),
    }
    # A snapshot becomes visible to list/latest only after verification.
    pending = path / "manifest.pending"
    with pending.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    read_archive(archive, json.loads(pending.read_bytes()))
    pending.rename(path / "manifest.json")
    return path


def changes(files, other):
    previous = hashes(other)
    current = hashes(files)
    for key in sorted(previous.keys() | current.keys()):
        if previous.get(key) != current.get(key):
            yield ("A" if key not in previous else "D" if key not in current else "M"), key


def restore(store: Path, name: str, target: Path):
    info, data = load(store, name)
    if is_link(target) or target.exists():
        raise ValueError("恢复需要一个尚不存在的新目录，避免覆盖历史文件或当前工作")
    folder = outside_tree(target)
    if folder.is_relative_to(store.resolve()):
        raise ValueError("请选择快照库外的新目录")
    folder.mkdir(parents=True, exist_ok=False)
    for key, content in data.items():
        p = folder / key
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.resolve().is_relative_to(folder):
            raise ValueError(f"恢复路径越界 {key}")
        with p.open("xb") as dst:
            dst.write(content)
        if digest(p.read_bytes()) != info["files"][key]:
            raise ValueError(f"恢复后文件核对失败 {key}")
    return folder
