"""Hash-checked distribution files. Installers never unpack an arbitrary archive tree."""

import json
import sys
import tempfile
import zipfile
from pathlib import Path

from lp_trainer.files import UserError, fingerprint, plain_path, read_json, sha256, write_json
from lp_trainer.pins import pins

from .inventory import (
    BOOT_PATH,
    PTH,
    checked,
    copy_files,
    platform_check,
    python_index,
    reader,
    transfer,
    validate_index,
    wheel_index,
)

ARCHIVE = "dependencies.zip"
INDEX = "dependencies.json"
MANIFEST = "kit.json"


def _archive(out, site, index):
    file = reader(site)
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
        for name in sorted(index):
            size, _ = index[name]
            with file(name).open("rb") as src, package.open(name, "w", force_zip64=size > 2**30) as dst:
                transfer(src, dst, index[name], name)


def prepare(folder: Path, trainer: Path, *, offline=True, notify=print):
    """Build from an approved CPython installation and a matching, locked build environment."""
    platform_check()
    target = plain_path(folder)
    if target.exists():
        raise UserError("构建目录已存在，请指定一个新目录或复用已核验的安装包")
    lock = pins(trainer)
    target.mkdir(parents=True)
    source = plain_path(Path(sys.base_prefix))
    notify("收集 CPython、标准库与安装界面")
    boot = python_index(source)
    validate_index(boot, limit=256 << 20)
    copy_files(source, target / "python", boot)
    (target / "python" / PTH).write_text(BOOT_PATH, encoding="ascii", newline="\n")
    package = {"format": 1, "target": "cp312-win-amd64", "lock": fingerprint(lock), "python": boot}
    if offline:
        notify(f"核验并打包 {len(lock)} 项固定依赖")
        site = plain_path(Path(sys.prefix) / "Lib/site-packages")
        rows = wheel_index(site, lock)
        validate_index(rows)
        write_json(target / INDEX, rows, replace=False)
        _archive(target / ARCHIVE, site, rows)
        package.update(archive=sha256(target / ARCHIVE), index=sha256(target / INDEX))
    write_json(target / MANIFEST, package, replace=False)
    notify("安装包依赖已备齐")
    return target


def _json(folder, name, limit, digest=None):
    file = checked(folder, name)
    if file.stat().st_size > limit or (digest and sha256(file) != digest):
        raise UserError(f"清单校验失败 {name}")
    try:
        return read_json(file)
    except (RecursionError, ValueError) as exc:
        raise UserError(f"清单格式无效 {name}") from exc


def layout(folder, lock, *, offline=True):
    """Validate metadata only. The caller must still hash the archive contents."""
    meta = _json(folder, MANIFEST, 4 << 20)
    if (meta.get("format") != 1 or meta.get("target") != "cp312-win-amd64"
            or meta.get("lock") != fingerprint(lock)):
        raise UserError("安装包与当前训练依赖版本不一致，请使用同版本的安装包")
    boot = meta.get("python")
    validate_index(boot, limit=256 << 20)
    if checked(folder, "python/" + PTH).read_bytes() != BOOT_PATH.encode("ascii"):
        raise UserError("启动解释器路径配置已改变")
    if not offline:
        return meta, {}
    if not meta.get("archive") or not meta.get("index"):
        raise UserError("缺少离线依赖，请使用离线整合包，或明确选择联网安装")
    wheel = _json(folder, INDEX, 32 << 20, meta["index"])
    validate_index(wheel)
    return meta, wheel


def indexes(folder, lock, *, offline=True):
    meta, wheel = layout(folder, lock, offline=offline)
    if offline and sha256(checked(folder, ARCHIVE)) != meta["archive"]:
        raise UserError("离线依赖包校验失败，请重新解压原始整合包")
    return meta["python"], wheel


def unpack(folder, dest, index, notify):
    """Stream into a private new directory, compare all entries with the expected manifest."""
    total = validate_index(index)
    dest.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(checked(folder, ARCHIVE), "r") as package:
        members = package.infolist()
        if len(members) != len(index) or {m.orig_filename for m in members} != set(index):
            raise UserError("压缩包条目与离线依赖清单不一致")
        done, shown = 0, -1
        for n, entry in enumerate(members):
            record = index[entry.orig_filename]
            if (entry.is_dir() or entry.file_size != record[0] or entry.flag_bits & 1
                    or (entry.external_attr >> 16) & 0o170000 not in (0, 0o100000)):
                raise UserError("安装包包含不支持的条目")
            target = dest / entry.orig_filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(entry) as src, target.open("xb") as out:
                transfer(src, out, record, entry.orig_filename)
            done += record[0]
            progress = int(65 * done / max(1, total) + 35 * (n + 1) / len(members))
            if progress > shown:
                notify(f"安装并校验依赖 {progress}%")
                shown = progress


def reuse_archive(path, dest, lock, notify):
    """Use only the dependency payload from a trusted older full kit. Never run its launcher."""
    prefix = "LP-LatentPilot/local/installer/"
    path = plain_path(path)
    if not path.is_file() or path.suffix.lower() != ".zip" or path.stat().st_size > 10 << 30:
        raise UserError("请选择完整的 Windows 离线 ZIP 包")
    notify("正在校验离线包中的依赖，底模和工作区不会被复制")
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(dir=dest.parents[2]) as tmp:
        def entry(name, limit):
            items = [row for row in archive.infolist() if row.orig_filename == prefix + name]
            if len(items) != 1 or not 0 < items[0].file_size <= limit or items[0].flag_bits & 1:
                raise UserError("未找到完整的离线依赖，请选择原始 Windows 整合包 ZIP")
            return items[0]

        meta = json.loads(archive.read(entry(MANIFEST, 4 << 20)))
        if (not isinstance(meta, dict) or meta.get("format") != 1 or meta.get("target") != "cp312-win-amd64"
                or meta.get("lock") != fingerprint(lock)):
            raise UserError("离线包的依赖版本不同，未更换环境")
        folder = plain_path(Path(tmp))
        for name, limit, key in ((INDEX, 32 << 20, "index"), (ARCHIVE, 8 << 30, "archive")):
            item = entry(name, limit)
            with archive.open(item) as src, (folder / name).open("xb") as dst:
                transfer(src, dst, [item.file_size, meta.get(key)], name)
        wheels = _json(folder, INDEX, 32 << 20)
        unpack(folder, dest, wheels, notify)
        return wheels
