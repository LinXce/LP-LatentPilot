"""Build a relocatable CUDA installer, on Windows or Linux, from a clean source allowlist."""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from suite_files import PRIVATE, ROOT, SUITE, collect, is_link

sys.path.insert(0, str(ROOT / "LP-Trainer/src"))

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
    *("tools/provision/" + module + ".py" for module in ("__init__", "online", "downloads", "inventory")),
}


def python_archive(path, record):
    name = record["name"]
    url = record["browser_download_url"]
    if (not re.fullmatch(r"cpython-3\.12\.\d+\+\d{8}-x86_64-unknown-linux-gnu-install_only_stripped\.tar\.gz", name)
            or url != "https://github.com/astral-sh/python-build-standalone/releases/download/"
            + name.split("+")[1][:8] + "/" + name.replace("+", "%2B")
            or not 0 < record["size"] < 80 << 20):
        raise ValueError("Python 运行时清单无效")
    file = plain_path(path or ROOT / "local/linux-build" / name)
    if not path and not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
            part = Path(tmp) / name
            with urllib.request.urlopen(url, timeout=60) as stream, part.open("xb") as out:
                shutil.copyfileobj(stream, out)
            verify_archive(part, record)
            os.replace(part, file)
    verify_archive(file, record)
    return file


def verify_archive(file, record):
    if file.stat().st_size != record["size"] or "sha256:" + sha256(file) != record["digest"]:
        raise ValueError("CPython 大小或 SHA-256 不匹配")


def canvas():
    directory = plain_path(ROOT / "LP-Canvas/dist")
    names = {"index.html", "monitor.html", "mark.svg", "inspector-idle.png"}
    for page in ("index.html", "monitor.html"):
        html = plain_path(directory / page).read_text(encoding="utf8")
        assets = re.findall(r'<script [^>]*src="\./(assets/[\w-]+\.js)"', html)
        if len(assets) != 1:
            raise ValueError(f"请重新构建画布并检查 {page} 的资源")
        names.add(assets[0])
    files = {}
    for name in sorted(names):
        source = plain_path(directory / name)
        if not source.is_file() or source.stat().st_size > 12 << 20:
            raise ValueError(f"画布文件异常 {name}")
        raw = source.read_bytes()
        if not raw or PRIVATE.search(raw):
            raise ValueError(f"画布文件为空或包含敏感信息 {name}")
        files["LP-Canvas/dist/" + name] = raw
    newest = max(p.stat().st_mtime_ns for p in (ROOT / "LP-Canvas/src").rglob("*")
                 if p.is_file() and not is_link(p))
    if newest > (directory / "index.html").stat().st_mtime_ns:
        raise ValueError("请先运行 npm --prefix LP-Canvas run build")
    return files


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


def build(out, python=None):
    rows = linux_packages(ROOT / "LP-Trainer")
    lock = {key: row["version"] for key, row in rows.items()}
    packages(lock, rows)
    for key, version in pins(ROOT / "LP-Trainer").items():
        if key != "colorama" and lock.get(key) != version:
            raise ValueError(f"请同步 Linux 依赖 {key} {version}")
    sources = collect()
    files = application(sources) | canvas()
    record = json.loads(files["tools/linux/wheels.json"])["python"]
    archive = python_archive(python, record)
    blob = installer(sources["tools/linux/header.sh"], files, archive.read_bytes())
    digest = hashlib.sha256(blob).hexdigest()
    out = plain_path(out)
    out.mkdir(parents=True, exist_ok=True)
    final = out / INSTALLER
    checksum = out / (INSTALLER + ".sha256")
    if any(f.exists() or is_link(f) for f in (final, checksum)):
        raise ValueError("目标文件已存在，请另选输出目录")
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
    cli.add_argument("--python-archive", type=Path, help="已下载的 CPython tar.gz，必须与锁定哈希一致")
    cli.add_argument("--out", type=Path, default=ROOT / f"local/packages/Linux-{__version__}-x86_64")
    args = cli.parse_args()
    build(args.out, args.python_archive)
