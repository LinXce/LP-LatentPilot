"""Validate local, application-only ZIPs before requesting a desktop restart."""

import hashlib
import json
import zipfile
from pathlib import Path

from lp_trainer.files import UserError, plain_path, sha256

from . import release
from .inventory import transfer

MAX_PACKAGE = 64 << 20


def notes(meta):
    fields = {}
    for name in ("notes", "notes_en"):
        text = meta.get(name, "")
        if not isinstance(text, str) or len(text) > 1200:
            raise UserError("更新说明格式无效")
        if name == "notes" or text.strip():
            fields[name] = text.strip()
    return fields


def check_sizes(sizes):
    if (not 1 < len(sizes) <= 8000 or sum(sizes.values()) > MAX_PACKAGE
            or max(sizes.values()) > 8 << 20):
        raise UserError("更新包类型或解压大小无效")
    if release.MANIFEST not in sizes or sizes[release.MANIFEST] > 4 << 20:
        raise UserError("所选 ZIP 缺少应用更新清单")


def _metadata(package):
    rows = package.infolist()
    sizes = {row.orig_filename: row.file_size for row in rows}
    if len(sizes) != len(rows):
        raise UserError("更新包缺少清单或存在重复条目")
    check_sizes(sizes)
    if any(row.is_dir() or row.flag_bits & 1 or row.filename != row.orig_filename
           or row.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
           or (row.external_attr >> 16) & 0o170000 not in (0, 0o100000) for row in rows):
        raise UserError("更新包类型或解压大小无效")
    data = package.read(release.MANIFEST)
    meta = release.manifest(json.loads(data))
    if sizes.keys() != set(meta["sha256"]) | {release.MANIFEST}:
        raise UserError("更新包与版本清单不匹配")
    return data, meta


def index(source):
    path = Path(source)
    if not path.is_absolute() or path.drive.startswith("\\\\") or path.suffix.lower() != ".zip":
        raise UserError("请选择本地程序更新 ZIP")
    path = plain_path(path)
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_PACKAGE:
        raise UserError("请选择程序更新 ZIP，完整离线包仅用于安装")
    try:
        with zipfile.ZipFile(path) as package:
            _, meta = _metadata(package)
    except (zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise UserError("无法读取更新包，请重新选择完整的程序更新 ZIP") from exc
    return {**release.identity(meta), "bytes": path.stat().st_size,
            "file": path.name, "sha256": sha256(path), **notes(meta)}


def extract(file, info, target):
    """Read a bounded, application-only ZIP, even when the source is a local folder."""
    with file.open("rb") as stream:
        if file.stat().st_size != info["bytes"] or hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
            raise UserError("更新包校验未通过")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            data, meta = _metadata(archive)
            if release.identity(meta) != release.identity(info) or notes(meta) != notes(info):
                raise UserError("更新包与版本清单不匹配")
            target.mkdir()
            for name, digest in meta["sha256"].items():
                dest = target / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(name) as src, dest.open("xb") as fp:
                    transfer(src, fp, [archive.getinfo(name).file_size, digest], name)
            (target / release.MANIFEST).write_bytes(data)
    return release.read(target)
