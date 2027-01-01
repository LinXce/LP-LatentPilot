"""Create a local Windows distribution. No workspace data, model weights or network access."""

import argparse
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import suite_files as sources  # noqa: E402
from provision import bundle  # noqa: E402
from provision.inventory import PTH, checked, platform_check, reader, relative, transfer  # noqa: E402

from lp_trainer import __version__  # noqa: E402
from lp_trainer.files import UserError, plain_path, sha256  # noqa: E402
from lp_trainer.pins import LOCKS, pins  # noqa: E402

CARRY = {
    "lp-agent.cmd", "tools/setup.py", "docs/Windows安装.md",
    "LP-Canvas/Start-Canvas.ps1", "LP-Canvas/THIRD_PARTY.md", "LP-Canvas/docs/用户节点手册.md",
    "LP-Trainer/pyproject.toml", "LP-Trainer/THIRD_PARTY.md", "LP-Trainer/requirements-mcp.txt",
    "LP-Trainer/tools/serve_mcp.py", "LP-Trainer/docs/19-Agent接入.md", "LP-Trainer/docs/20-Slider-LoRA.md",
    "LP-Trainer/tools/compare_runs.py", "LP-Trainer/README.md", "LP-Trainer/CHANGELOG.md",
    "LP-Canvas/README.md", "LP-Canvas/CHANGELOG.md",
    *("LP-Trainer/requirements-" + key + ".txt" for key in LOCKS),
}
INSTALLER = "local/installer/"


def include(name):
    return (name in CARRY
            or name.startswith(("LP-Canvas/docs/", "LP-Trainer/docs/", "LP-Trainer/experiments/"))
            and name.count("/") == 2 and name.endswith(".md")
            or name.startswith(("LP-Trainer/licenses/", "tools/launcher/licenses/")) and name.endswith(".txt")
            or name.startswith("tools/provision/") and name.endswith(".py")
            or name.startswith(("LP-Trainer/src/lp_service/", "LP-Trainer/src/lp_trainer/"))
            and name.endswith((".py", ".json")))


def payload():
    table = sources.collect()
    output = {name: data for name, data in table.items() if include(name)}
    if missing := CARRY - output.keys():
        raise UserError("缺少安装文件 " + ", ".join(sorted(missing)))
    output["README.md"] = output["docs/Windows安装.md"]
    exe = checked(ROOT, sources.LAUNCHER)
    if (exe.stat().st_size > 8 << 20 or any((ROOT / item).stat().st_mtime_ns > exe.stat().st_mtime_ns
            for item in sources.NATIVE_LAUNCHER)):
        raise UserError("请先重新构建 Windows 启动器")
    output[sources.LAUNCHER] = exe.read_bytes()
    if not output[sources.LAUNCHER].startswith(b"MZ"):
        raise UserError("启动器格式无效")
    canvas = json.loads(table["LP-Canvas/package.json"])["version"]
    cap = json.loads(table["LP-Canvas/src/catalog.json"])["capabilities"]
    if cap["engine_version"] != __version__:
        raise UserError("请同步引擎参数目录后重新构建画布")
    dist = "LP-Canvas/dist/"
    changed = max((ROOT / name).stat().st_mtime_ns for name in table if name.startswith("LP-Canvas/src/"))
    for entry in ("index", "monitor"):
        page = dist + entry + ".html"
        html = checked(ROOT, page).read_bytes()
        sources.validate_bytes(page, html)
        match = re.findall(r'src="\./(assets/[\w-]+\.js)"', html.decode())
        if len(match) != 1 or not match[0].startswith(f"assets/{entry}-"):
            raise UserError(f"未找到画布入口文件 {page}")
        script = dist + match[0]
        asset = checked(ROOT, script)
        code = asset.read_bytes()
        sources.validate_bytes(script, code)
        if (asset.stat().st_mtime_ns < changed or canvas.encode() not in code
                or (entry == "index" and __version__.encode() not in code)):
            raise UserError("请重新构建当前版本的画布")
        output[page], output[script] = html, code
    for name in ("mark.svg", "inspector-idle.png"):
        if checked(ROOT, dist + name).read_bytes() != table["LP-Canvas/public/" + name]:
            raise UserError("画布资源不匹配，请重新构建")
        output[dist + name] = table["LP-Canvas/public/" + name]
    return output, canvas


def pack(target, kit, *, offline=True):
    boot, _ = bundle.indexes(kit, pins(ROOT / "LP-Trainer"), offline=offline)
    table, canvas = payload()
    root = sources.SUITE + "/"
    checksums = {}
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as out:
        def put(name, data):
            relative(name)
            if name in checksums:
                raise UserError(f"安装文件重复 {name}")
            checksums[name] = sources.digest(data)
            out.writestr(root + name, data)

        for path, data in sorted(table.items()):
            put(path, data)
        put(INSTALLER + bundle.MANIFEST, checked(kit, bundle.MANIFEST).read_bytes())
        put(INSTALLER + "python/" + PTH, checked(kit, "python/" + PTH).read_bytes())
        source = reader(kit / "python")
        for path, row in sorted(boot.items()):
            name = INSTALLER + "python/" + path
            with source(path).open("rb") as src, out.open(root + name, "w") as dst:
                transfer(src, dst, row, name)
            checksums[name] = row[1]
        if offline:
            put(INSTALLER + bundle.INDEX, checked(kit, bundle.INDEX).read_bytes())
            file = checked(kit, bundle.ARCHIVE)
            name = INSTALLER + bundle.ARCHIVE
            digest = json.loads(checked(kit, bundle.MANIFEST).read_bytes())["archive"]
            entry = zipfile.ZipInfo(root + name)
            with file.open("rb") as src, out.open(entry, "w", force_zip64=True) as dst:
                transfer(src, dst, [file.stat().st_size, digest], name)
            checksums[name] = digest
        info = {"product": sources.SUITE, "trainer": __version__, "canvas": canvas,
                "offline": offline, "sha256": checksums}
        out.writestr(root + "suite.json", json.dumps(info, indent=2, ensure_ascii=False))
    return len(checksums)


def build(output, *, kit=None, offline=True):
    platform_check()
    output = plain_path(output)
    digest = output.with_suffix(".zip.sha256")
    if output.suffix != ".zip" or output.exists() or digest.exists():
        raise UserError("请选择一个未使用的 .zip 文件名")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="lp-build-") as tmp:
        work = Path(tmp)
        if kit is None:
            kit = bundle.prepare(work / "kit", ROOT / "LP-Trainer", offline=offline)
        archive = work / output.name
        count = pack(archive, plain_path(kit), offline=offline)
        result = sha256(archive)
        checksum = work / digest.name
        checksum.write_text(f"{result}  {output.name}\n", encoding="utf-8")
        archive.rename(output)
        checksum.rename(digest)
    print(f"{output}   {count:,} 项内容   SHA-256 {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建本机 Windows x64 整合包", allow_abbrev=False)
    parser.add_argument("--kit", type=Path, help="复用同一份已校验的依赖目录")
    parser.add_argument("--bootstrap-only", action="store_true", help="仅包含安装器，首次安装需要用户确认联网")
    parser.add_argument("--output", type=Path, help="新的 ZIP 路径")
    args = parser.parse_args()
    variant = "-Bootstrap" if args.bootstrap_only else ""
    name = f"{sources.SUITE}-{__version__}-Windows-x64{variant}.zip"
    build(args.output or ROOT / "local/packages" / name, kit=args.kit, offline=not args.bootstrap_only)
