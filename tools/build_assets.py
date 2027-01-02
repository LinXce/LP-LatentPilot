"""One read-only check of both offline frontend entries for Windows and Linux."""

import json
import re

from lp_trainer import __version__
from lp_trainer.files import UserError
from provision.inventory import reader
from suite_checks import check
from suite_files import ROOT, digest, validate_bytes

CANVAS_INPUTS = {"index.html", "monitor.html", "package.json", "package-lock.json",
                 "tools/build.mjs", "tools/catalogPlugin.ts", "vite.config.ts"}
_REBUILD = "请重新构建画布 · npm --prefix LP-Canvas run build"


def source_digest(table):
    inputs = {}
    for key, data in sorted(table.items()):
        name = key.removeprefix("LP-Canvas/")
        if key != name and (name.startswith(("src/", "public/")) or name in CANVAS_INPUTS):
            inputs[name] = digest(data)
    return digest(json.dumps(inputs, ensure_ascii=False, separators=(",", ":")).encode())


def canvas(table, root=ROOT):
    versions = check(table)
    if versions["trainer"] != __version__:
        raise UserError("当前 Python 引擎版本与源码不一致")
    read = reader(root / "LP-Canvas/dist")
    try:
        receipt = read(".lp-build.json")
        if receipt.stat().st_size > 16384:
            raise UserError(_REBUILD)
        stated = json.loads(receipt.read_bytes())
    except (OSError, ValueError) as exc:
        raise UserError(_REBUILD) from exc
    if not isinstance(stated, dict) or stated.get("source") != source_digest(table):
        raise UserError(_REBUILD)
    files = {}

    def add(name):
        key = "LP-Canvas/dist/" + name
        path = read(name)
        if not 0 < path.stat().st_size <= 4 << 20:
            raise UserError(f"画布文件大小异常 {name}")
        data = path.read_bytes()
        validate_bytes("LP-Canvas/public/" + name if name.endswith(".png") else key, data)
        files[key] = data
        return data

    for entry in ("index", "monitor"):
        page = add(entry + ".html")
        scripts = re.findall(rb'<script [^>]*src="\./(assets/[\w-]+\.js)"', page)
        if len(scripts) != 1 or not scripts[0].startswith(f"assets/{entry}-".encode()):
            raise UserError(_REBUILD)
        script = add(scripts[0].decode())
        if versions["canvas"].encode() not in script or (entry == "index" and __version__.encode() not in script):
            raise UserError(_REBUILD)
    for name in ("mark.svg", "inspector-idle.png"):
        if add(name) != table["LP-Canvas/public/" + name]:
            raise UserError(_REBUILD)
    if stated.get("files") != {key.removeprefix("LP-Canvas/dist/"): digest(data) for key, data in files.items()}:
        raise UserError("画布构建内容与清单不符。" + _REBUILD)
    return files, versions["canvas"]
