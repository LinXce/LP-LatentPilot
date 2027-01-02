"""Create a local Windows distribution. No workspace data, model weights or network access."""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import suite_files as sources  # noqa: E402
from build_assets import canvas as canvas_assets  # noqa: E402
from provision import bundle, inventory, online  # noqa: E402
from provision.release import CARRY, REVISION, include as managed_file  # noqa: E402,F401
from provision.inventory import PTH, checked, platform_check, reader, relative, transfer  # noqa: E402

from lp_trainer import __version__  # noqa: E402
from lp_trainer.files import UserError, fingerprint, plain_path, sha256  # noqa: E402
from lp_trainer.pins import pins  # noqa: E402

INSTALLER = "local/installer/"


def include(name):
    # Previous Windows installations can still own reports in their manifests.
    # Do not add those files to new releases, even from a supplied source table.
    return managed_file(name) and not sources.local_record(name)


def handbook_links(table, output):
    # Keep the existing updater allowlist. The root README is a copy one
    # level above docs/, and cross-platform guides belong in LP-Canvas/docs/.
    output["README.md"] = output["docs/Windows安装.md"].replace(b"](../LP-Canvas/docs/", b"](LP-Canvas/docs/")
    output["LP-Canvas/docs/Linux.zh-CN.md"] = table["docs/Linux安装.md"].replace(b"](../LP-Canvas/docs/", b"](")
    # The r2 updater can accept new handbook pages, but rejects a new
    # examples/ directory before it even loads the new update code.
    for method in ("loha", "boft"):
        file = f"config.{method}.toml"
        content = output.pop("LP-Trainer/examples/" + file, None)
        if content is None:
            continue
        output["LP-Trainer/docs/" + file + ".md"] = (
            f"# {file}\n\n```toml\n".encode() + content.rstrip(b"\r\n") + b"\n```\n")
        for key in output:
            if key.endswith(".md"):
                output[key] = output[key].replace(
                    ("examples/" + file + ")").encode(), ("docs/" + file + ".md)").encode())
    for name, body in output.items():
        if name.startswith("LP-Canvas/docs/") and name.endswith(".md"):
            output[name] = body.replace("](../../docs/Linux安装.md".encode(), b"](Linux.zh-CN.md")


def payload(table=None):
    if table is None:
        table = sources.collect()
    output = {name: data for name, data in table.items() if include(name)}
    if missing := CARRY - output.keys():
        raise UserError("缺少安装文件 " + ", ".join(sorted(missing)))
    handbook_links(table, output)
    exe = checked(ROOT, sources.LAUNCHER)
    if (exe.stat().st_size > 8 << 20 or any((ROOT / item).stat().st_mtime_ns > exe.stat().st_mtime_ns
            for item in sources.NATIVE_LAUNCHER | {"tools/launcher/build.py", "tools/launcher/icon.py"})):
        raise UserError("请先重新构建 Windows 启动器")
    output[sources.LAUNCHER] = exe.read_bytes()
    if not output[sources.LAUNCHER].startswith(b"MZ"):
        raise UserError("启动器格式无效")
    assets, canvas = canvas_assets(table)
    if (canvas + "\0").encode("utf-16-le") not in output[sources.LAUNCHER]:
        raise UserError("启动器版本与画布不匹配，请先重新构建 Windows 启动器")
    output.update(assets)
    return output, canvas


def pack(target, kit, *, offline=True, revision=REVISION, prepared=None):
    # transfer() verifies the complete dependency ZIP while streaming it into
    # the unpublished output. Avoid a second multi-GB read before the copy.
    lock = pins(ROOT / "LP-Trainer")
    meta, _ = bundle.layout(kit, lock, offline=offline)
    boot = meta["python"]
    table, canvas = prepared or payload()
    root = sources.SUITE + "/"
    checksums = {}
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as out:
        def put(name, data):
            relative(name)
            if name in checksums:
                raise UserError(f"安装文件重复 {name}")
            checksums[name] = sources.digest(data)
            out.writestr(zipfile.ZipInfo(root + name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)

        for path, data in sorted(table.items()):
            put(path, data)
        put(INSTALLER + bundle.MANIFEST, json.dumps(meta, sort_keys=True, separators=(",", ":")).encode())
        put(INSTALLER + "python/" + PTH, inventory.BOOT_PATH.encode("ascii"))
        source = reader(kit / "python")
        for path, row in sorted(boot.items()):
            name = INSTALLER + "python/" + path
            with source(path).open("rb") as src, out.open(root + name, "w") as dst:
                transfer(src, dst, row, name)
            checksums[name] = row[1]
        if offline:
            index = checked(kit, bundle.INDEX).read_bytes()
            if sources.digest(index) != meta["index"]:
                raise UserError("离线依赖清单已变化")
            put(INSTALLER + bundle.INDEX, index)
            file = checked(kit, bundle.ARCHIVE)
            name = INSTALLER + bundle.ARCHIVE
            digest = meta["archive"]
            entry = zipfile.ZipInfo(root + name)
            with file.open("rb") as src, out.open(entry, "w", force_zip64=True) as dst:
                transfer(src, dst, [file.stat().st_size, digest], name)
            checksums[name] = digest
        info = {"product": sources.SUITE, "trainer": __version__, "canvas": canvas, "revision": revision,
                "lock": fingerprint(lock),
                "offline": offline, "sha256": checksums}
        out.writestr(zipfile.ZipInfo(root + "suite.json"), json.dumps(info, indent=2, ensure_ascii=False),
                     compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)
    return len(checksums)


def check_inputs(*, kit=None, offline=True):
    """Read the actual locked inputs. Never stage, download or assemble a ZIP."""
    platform_check()
    files, canvas = payload()
    lock = pins(ROOT / "LP-Trainer")
    online.packages(lock)
    if kit is None:
        boot = inventory.python_index(Path(sys.base_prefix))
        wheels = {}
        if offline:
            site = plain_path(Path(sys.prefix) / "Lib/site-packages")
            wheels = inventory.wheel_index(site, lock)
            inventory.verify_files(site, wheels)
    else:
        kit = plain_path(kit)
        boot, wheels = bundle.indexes(kit, lock, offline=offline)
        inventory.verify_files(kit / "python", boot)
    return {"target": "windows-offline" if offline else "windows-bootstrap",
            "trainer": __version__, "canvas": canvas, "revision": REVISION,
            "files": len(files), "application_bytes": sum(map(len, files.values())),
            "bootstrap_python_files": len(boot),
            "bootstrap_python_bytes": inventory.validate_index(boot, limit=256 << 20),
            "includes_training_runtime": offline, "dependency_files": len(wheels),
            "dependency_bytes": sum(row[0] for row in wheels.values())}


def build(output, *, kit=None, offline=True):
    platform_check()
    output = plain_path(output)
    digest = output.with_suffix(".zip.sha256")
    if output.suffix != ".zip" or output.exists() or digest.exists():
        raise UserError("请选择一个未使用的 .zip 文件名")
    # Reject stale editor inputs before doing any expensive dependency compression.
    prepared = payload()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="lp-build-") as tmp:
        work = Path(tmp)
        if kit is None:
            kit = bundle.prepare(work / "kit", ROOT / "LP-Trainer", offline=offline)
        archive = work / output.name
        count = pack(archive, plain_path(kit), offline=offline, prepared=prepared)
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
    parser.add_argument("--check", action="store_true", help="只读校验构建输入，不创建安装包")
    parser.add_argument("--output", type=Path, help="新的 ZIP 路径")
    args = parser.parse_args()
    variant = "-Bootstrap" if args.bootstrap_only else ""
    name = f"{sources.SUITE}-{__version__}-Windows-x64{variant}.zip"
    if args.check:
        print(json.dumps(check_inputs(kit=args.kit, offline=not args.bootstrap_only), indent=2))
    else:
        build(args.output or ROOT / "local/packages" / name, kit=args.kit, offline=not args.bootstrap_only)
