"""Build separate local static and source archives with a file manifest (Python 3.12+)."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
VERSION = json.loads((ROOT / "package.json").read_bytes())["version"]
SHARED = ("README.md", "CHANGELOG.md", "THIRD_PARTY.md", "Start-Canvas.ps1")
ARTWORK = "inspector-idle.png"
SOURCE = (
    "package.json",
    "package-lock.json",
    "index.html",
    "monitor.html",
    "tsconfig.json",
    "vite.config.ts",
    ".gitignore",
    ".gitattributes",
    ".prettierrc.json",
)


def include(files, path):
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError(path)
    files[path.relative_to(ROOT).as_posix()] = path.read_bytes()


def collect(source):
    files = {}
    for name in (*SHARED, *(SOURCE if source else ())):
        include(files, ROOT / name)
    folders = (
        ("docs", "src", "public", "tests", "tools") if source else ("docs", "dist")
    )
    for name in folders:
        for file in (ROOT / name).walk():
            directory, folders_here, names = file
            folders_here[:] = [
                part
                for part in folders_here
                if part not in ("node_modules", "__pycache__")
            ]
            for leaf in names:
                path = directory / leaf
                if name == "docs" and not (
                    leaf.endswith(".en.md") or leaf in {"功能与使用指南.md", "用户节点手册.md", "画布设计.md"}
                ):
                    continue
                if path == ROOT / "dist/.lp-build.json":
                    continue  # Build host receipt, not an offline app asset.
                if path == ROOT / ("public" if source else "dist") / ARTWORK or path == ROOT / "tools/node-manual.sha256.txt":
                    include(files, path)
                    continue
                if path.suffix not in {
                    ".ts",
                    ".vue",
                    ".css",
                    ".js",
                    ".mjs",
                    ".md",
                    ".svg",
                    ".py",
                    ".html",
                    ".json",
                }:
                    raise ValueError(f"Unexpected release file {path}")
                if ".local." in leaf or leaf.startswith("."):
                    raise ValueError(path)
                include(files, path)
    if not source:
        allowed = {"dist/mark.svg", f"dist/{ARTWORK}"}
        for entry in ("index", "monitor"):
            page = f"dist/{entry}.html"
            html = files[page].decode()
            allowed.add(page)
            scripts = re.findall(r'<script defer src="\./(assets/[\w-]+\.js)"', html)
            if (
                len(scripts) != 1
                or VERSION.encode() not in files.get("dist/" + scripts[0], b"")
                or not scripts[0].startswith(f"assets/{entry}-")
            ):
                raise ValueError("Build both matching pages with npm run build")
            allowed.add("dist/" + scripts[0])
        if {name for name in files if name.startswith("dist/")} != allowed:
            raise ValueError("Unexpected or missing static asset in dist")
    return files


def write_package(out, source):
    name = f"LP-Canvas-{VERSION}" + ("-source" if source else "")
    package = out / f"{name}.zip"
    files = collect(source)
    files["SHA256SUMS.txt"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {path}\n"
        for path, data in sorted(files.items())
    ).encode()
    with ZipFile(package, "x", compression=ZIP_DEFLATED) as bundle:
        for path, data in sorted(files.items()):
            bundle.writestr(
                ZipInfo("LP-Canvas/" + path), data, compress_type=ZIP_DEFLATED
            )
    with ZipFile(package) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Archive verification failed")
    digest = hashlib.sha256(package.read_bytes()).hexdigest()
    with package.with_suffix(".sha256").open(
        "x", encoding="ascii", newline="\n"
    ) as stream:
        stream.write(f"{digest}  {package.name}\n")
    print(package.name, len(files), digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "local/releases")
    target = parser.parse_args().out
    target.mkdir(parents=True, exist_ok=True)
    write_package(target, False)
    write_package(target, True)
