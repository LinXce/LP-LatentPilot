"""Build a relocatable CUDA installer, on Windows or Linux, from a clean source allowlist."""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from suite_files import ROOT, SUITE, collect, is_link

sys.path.insert(0, str(ROOT / "LP-Trainer/src"))

from build_assets import canvas
from lp_trainer import __version__
from lp_trainer.files import plain_path, sha256
from lp_trainer.pins import linux_packages, pins
from provision.online import packages

INSTALLER = f"{SUITE}-{__version__}-linux-x86_64.run"
REQUIRED = {
    "docs/Linux安装.md", "LP-Trainer/pyproject.toml", "LP-Trainer/THIRD_PARTY.md",
    "LP-Canvas/THIRD_PARTY.md", "LP-Canvas/docs/用户节点手册.md",
    "LP-Canvas/docs/功能与使用指南.md", "LP-Canvas/docs/User-Guide.en.md", "LP-Canvas/docs/Node-Reference.en.md",
    "LP-Canvas/docs/Linux.en.md", "docs/Windows安装.md", "LP-Canvas/README.md", "LP-Trainer/README.md",
    "LP-Canvas/docs/联调与复查.md",
    "LP-Trainer/examples/config.loha.toml", "LP-Trainer/examples/config.boft.toml",
    *("LP-Trainer/docs/" + name + ".md" for name in (
        "05-MOSS训练指南", "08-LoKr训练", "14-独立安装与验收", "15-精细化训练与验证",
        "17-Anima", "18-Krea2", "19-Agent接入", "20-Slider-LoRA", "21-微调算法与底模精度",
    )),
    "LP-Trainer/src/lp_trainer/__main__.py", "LP-Trainer/src/lp_service/api.py",
    "tools/linux/installer.py", "tools/linux/launch.py", "tools/linux/wheels.json", "tools/linux/THIRD_PARTY.txt",
    *("tools/provision/" + module + ".py" for module in (
        "__init__", "online", "downloads", "inventory", "language", "english")),
}


def archive_location(path, record):
    if not isinstance(record, dict):
        raise ValueError("Python 运行时清单无效")
    name = record.get("name")
    url = record.get("browser_download_url")
    if (not isinstance(name, str)
            or not re.fullmatch(r"cpython-3\.12\.\d+\+\d{8}-x86_64-unknown-linux-gnu-install_only_stripped\.tar\.gz", name)
            or url != "https://github.com/astral-sh/python-build-standalone/releases/download/"
            + name.split("+")[1][:8] + "/" + name.replace("+", "%2B")
            or type(record.get("size")) is not int or not 0 < record["size"] < 80 << 20
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", str(record.get("digest")))):
        raise ValueError("Python 运行时清单无效")
    return plain_path(path or ROOT / "local/linux-build" / name)


def python_archive(path, record):
    file = archive_location(path, record)
    if not path and not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
            part = Path(tmp) / record["name"]
            with urllib.request.urlopen(record["browser_download_url"], timeout=60) as stream:
                data = stream.read(record["size"] + 1)
            verify_python_bytes(data, record)
            part.write_bytes(data)
            os.replace(part, file)
            return data
    return verify_archive(file, record)


def verify_python_bytes(data, record):
    if len(data) != record["size"] or "sha256:" + hashlib.sha256(data).hexdigest() != record["digest"]:
        raise ValueError("CPython 大小或 SHA-256 不匹配")
    return data


def _embedded_python(file, size):
    """Read only a regular runtime member. Never execute or extract the supplied app."""
    limit = 128 << 20
    if not 0 < file.stat().st_size <= limit:
        raise ValueError("Linux 安装文件大小异常")
    with file.open("rb") as source:
        head = source.read(64 << 10)
        match = re.search(rb"(?m)^tail -c \+(\d{10}) -- ", head)
        offset = int(match[1]) - 1 if match else 0
        if not 0 < offset <= len(head) or not head[:offset].endswith(b"exit 0\n"):
            raise ValueError("无法识别 Linux 安装文件")
        source.seek(offset)
        digest = hashlib.file_digest(source, "sha256").hexdigest().encode()
        if digest not in head[:offset]:
            raise ValueError("Linux 安装文件内容校验失败")
        source.seek(offset)
        with gzip.GzipFile(fileobj=source) as payload:
            data = payload.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Linux 安装文件解压大小超出限制")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        matches = [item for item in archive if item.name == "python.tar.gz"]
        if (len(matches) != 1 or matches[0].type != tarfile.REGTYPE or matches[0].issparse()
                or matches[0].size != size):
            raise ValueError("未找到唯一且大小匹配的 CPython 归档")
        with archive.extractfile(matches[0]) as runtime:
            return runtime.read(size + 1)


def verify_archive(file, record):
    if file.suffix.lower() == ".run":
        data = _embedded_python(file, record["size"])
    else:
        with file.open("rb") as source:
            data = source.read(record["size"] + 1)
    # The current source lock is authoritative even if an old installer is self-consistent.
    return verify_python_bytes(data, record)


def application(sources):
    files = {name: sources[name] for name in REQUIRED}
    files.update({key: value for key, value in sources.items() if
                  key.startswith(("LP-Trainer/src/lp_service/", "LP-Trainer/src/lp_trainer/"))
                  and key.endswith((".py", ".json"))
                  or key.startswith("LP-Trainer/licenses/") and key.endswith(".txt")
                  or key.startswith("LP-Canvas/docs/") and key.endswith(".en.md")
                  # The node manual links to selected public experiment reports.
                  or key.startswith("LP-Trainer/experiments/") and key.count("/") == 2
                  and key.endswith(".md") and key.encode() in files["LP-Canvas/docs/用户节点手册.md"]})
    files[SUITE] = sources["tools/linux/launch.sh"].replace(b"\r\n", b"\n")
    # The installed entry points are the two Linux guides. The repository
    # showcase and its screenshots stay out of the runtime distribution.
    files["README.md"] = files["docs/Linux安装.md"].replace(b"](../LP-Canvas/docs/", b"](LP-Canvas/docs/")
    files["README.en.md"] = (
        files["LP-Canvas/docs/Linux.en.md"]
        .replace("](../../docs/Linux安装.md)".encode(), b"](README.md)")
        .replace(b"](User-Guide.en.md", b"](LP-Canvas/docs/User-Guide.en.md")
        .replace(b"](Node-Reference.en.md", b"](LP-Canvas/docs/Node-Reference.en.md")
    )
    return files


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o755 if name == "app/" + SUITE else 0o644
    tar.addfile(info, io.BytesIO(data))


def installer(header, files, python):
    payload = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=payload, mode="wb", mtime=0, compresslevel=6) as compressed,
        tarfile.open(fileobj=compressed, mode="w|") as tar,
    ):
        for key, data in sorted(files.items()):
            add(tar, "app/" + key, data)
        add(tar, "python.tar.gz", python)
    body = payload.getvalue()
    stub = header.replace(b"\r\n", b"\n").rstrip() + b"\n"
    if stub.count(b"@@OFFSET@@") != 1 or stub.count(b"@@DIGEST@@") != 1 or not stub.endswith(b"exit 0\n"):
        raise ValueError("安装脚本边界无效")
    stub = stub.replace(b"@@DIGEST@@", hashlib.sha256(body).hexdigest().encode())
    offset = str(len(stub) + 1).zfill(len(b"@@OFFSET@@")).encode()
    return stub.replace(b"@@OFFSET@@", offset) + body


def plan(python=None, *, check_only=False):
    rows = linux_packages(ROOT / "LP-Trainer")
    lock = {key: row["version"] for key, row in rows.items()}
    packages(lock, rows)
    for key, version in pins(ROOT / "LP-Trainer").items():
        if key != "colorama" and lock.get(key) != version:
            raise ValueError(f"请同步 Linux 依赖 {key} {version}")
    sources = collect()
    assets, version = canvas(sources)
    files = application(sources) | assets
    record = json.loads(files["tools/linux/wheels.json"])["python"]
    if check_only:
        cached = archive_location(python, record)
        if python or cached.exists():
            verify_archive(cached, record)
        return {"target": "linux-x86_64", "trainer": __version__, "canvas": version,
                "files": len(files), "application_bytes": sum(map(len, files.values())),
                "wheels": len(rows), "full_runtime_download_bytes": sum(row["bytes"] for row in rows.values()),
                "includes_training_runtime": False, "bootstrap_python_archive_bytes": record["size"],
                "python": "verified" if cached.is_file() else "download required at build time"}
    return sources["tools/linux/header.sh"], files, record


def build(out, python=None):
    out = plain_path(out)
    final = out / INSTALLER
    checksum = out / (INSTALLER + ".sha256")
    if any(f.exists() or is_link(f) for f in (final, checksum)):
        raise ValueError("目标文件已存在，请另选输出目录")
    header, files, record = plan(python)
    archive = python_archive(python, record)
    blob = installer(header, files, archive)
    digest = hashlib.sha256(blob).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / INSTALLER
        stage.write_bytes(blob)
        stage.chmod(0o755)
        if sha256(stage) != digest:
            raise ValueError("写入安装文件失败")
        stage.rename(final)
        with checksum.open("x", encoding="ascii", newline="\n") as fp:
            fp.write(f"{digest}  {INSTALLER}\n")
    print(final, len(blob), "bytes", digest, f"{len(files)} application files")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--python-archive", type=Path, help="复用已有 CPython tar.gz 或旧版 .run 中与当前摘要相符的 Python")
    cli.add_argument("--out", type=Path, default=ROOT / f"local/packages/Linux-{__version__}-x86_64")
    cli.add_argument("--check", action="store_true", help="只核对画布、源码和依赖，不联网、不生成安装包")
    args = cli.parse_args()
    if args.check:
        print(json.dumps(plan(args.python_archive, check_only=True), indent=2))
    else:
        build(args.out, args.python_archive)
