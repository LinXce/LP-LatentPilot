"""Build a single-file first installer and the small, application-only in-app release."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_portable import ROOT, pack, payload
from launcher.icon import icon
from provision import bundle, online, release, update_zip
from provision.inventory import platform_check

from lp_trainer import __version__
from lp_trainer.files import UserError, fingerprint, plain_path, sha256
from suite_files import digest
from lp_trainer.pins import pins

NAME = release.PRODUCT + "-Install.exe"
MANIFEST = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"><security><requestedPrivileges>
    <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
  </requestedPrivileges></security></trustInfo>
  <application xmlns="urn:schemas-microsoft-com:asm.v3"><windowsSettings>
    <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
  </windowsSettings></application>
</assembly>"""


def compile_installer(work, payload, output, revision):
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    version = ".".join(__version__.split(".")[:3])
    (work / "app.ico").write_bytes(icon())
    (work / "app.manifest").write_text(MANIFEST, encoding="utf-8")
    (work / "Payload.cs").write_text(
        'using System.Reflection;\n[assembly: AssemblyTitle("LP-LatentPilot Install")]\n'
        + f'[assembly: AssemblyInformationalVersion("{__version__}-r{revision}")]\n'
        + f'[assembly: AssemblyFileVersion("{version}.{revision % 65535}")]\n'
        + 'internal static class Payload { public const string SHA256 = "' + sha256(payload).upper() + '"; }\n',
        encoding="utf-8")
    subprocess.run([compiler, "/nologo", "/warnaserror+", "/codepage:65001", "/target:winexe",
                    "/platform:x64", "/optimize+", "/win32icon:app.ico", "/win32manifest:app.manifest",
                    "/r:System.IO.Compression.dll", "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll",
                    "/resource:kit.zip,suite.zip", "/out:" + str(output),
                    ROOT / "tools/launcher/Installer.cs", "Payload.cs"],
                   cwd=work, creationflags=subprocess.CREATE_NO_WINDOW, check=True)


def app_manifest(prepared, lock, revision, notes, notes_en):
    files, canvas = prepared
    meta = {"product": release.PRODUCT, "trainer": __version__, "canvas": canvas, "revision": revision,
            "lock": fingerprint(lock), "offline": False, "notes": notes.strip(),
            "sha256": {name: digest(data) for name, data in sorted(files.items())}}
    if notes_en.strip():
        meta["notes_en"] = notes_en.strip()
    release.manifest(meta)
    update_zip.notes(meta)
    return meta


def make_update(files, meta, output):
    output.mkdir()
    file = output / f"{release.PRODUCT}-{meta['trainer']}-r{meta['revision']}-Update.zip"
    # A program-only update never needs to assemble or open an installer.
    with zipfile.ZipFile(file, "x") as archive:
        for name in sorted(files):
            archive.writestr(zipfile.ZipInfo(name), files[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)
        archive.writestr(zipfile.ZipInfo(release.MANIFEST), json.dumps(meta, ensure_ascii=False, indent=2),
                         compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)
    info = update_zip.index(file)
    file.with_suffix(".zip.sha256").write_text(f"{info['sha256']}  {file.name}\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        update_zip.extract(file, info, Path(tmp) / "app")
    print(f"{info['file']}  {info['bytes']:,} bytes")


def make_installer(work, prepared, revision, product):
    kit = bundle.prepare(work / "kit", ROOT / "LP-Trainer", offline=False)
    archive = work / "kit.zip"
    pack(archive, kit, offline=False, revision=revision, prepared=prepared)
    program = product / NAME
    compile_installer(work, archive, program, revision)
    (product / (NAME + ".sha256")).write_text(f"{sha256(program)}  {NAME}\n", encoding="utf-8")
    print(f"{NAME}  {program.stat().st_size:,} bytes")


def build(dest, revision, notes, notes_en, *, target, check_only):
    if target not in ("installer", "update", "both") or not 1 <= revision < 2**31:
        raise UserError("请选择目标和递增的正整数修订号")
    if target != "update":
        platform_check()
    lock = pins(ROOT / "LP-Trainer")
    rows = online.packages(lock)
    prepared = payload()
    files, canvas = prepared
    bootstrap = {}
    meta = app_manifest(prepared, lock, revision, notes, notes_en)
    if target != "installer":
        update_zip.check_sizes({name: len(value) for name, value in files.items()} |
                               {release.MANIFEST: len(json.dumps(meta, ensure_ascii=False, indent=2).encode())})
    if target != "update":
        compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        if not compiler.is_file():
            raise UserError("未找到 .NET Framework x64 编译器")
        if check_only:
            from provision.inventory import python_index, validate_index
            python_files = python_index(Path(sys.base_prefix))
            bootstrap = {"bootstrap_python_files": len(python_files),
                         "bootstrap_python_bytes": validate_index(python_files, limit=256 << 20)}
    if check_only:
        return {"target": target, "trainer": __version__, "canvas": canvas, "revision": revision,
                "files": len(files), "application_bytes": sum(map(len, files.values())),
                "wheels": len(rows), "full_runtime_download_bytes": sum(row["bytes"] for row in rows.values()),
                "includes_training_runtime": False, **bootstrap}
    dest = plain_path(dest)
    if dest.exists():
        raise UserError("构建目录已存在，请使用新的 --output 目录或递增修订号")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="lp-light-") as temp:
        work = plain_path(Path(temp))
        product = work / "release"
        product.mkdir()
        if target in ("update", "both"):
            make_update(files, meta, product / "updates")
        if target in ("installer", "both"):
            make_installer(work, prepared, revision, product)
        product.rename(dest)
    print(dest)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="仅检查输入，不出包")
    parser.add_argument("--target", choices=("installer", "update", "both"), help="选择需要的产物")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision", type=int, default=release.REVISION)
    parser.add_argument("--notes", default="")
    parser.add_argument("--notes-en", default="")
    args = parser.parse_args(argv)
    if not args.target and not args.check:
        parser.error("请显式指定 --target installer、update 或 both。只检查请用 --check。")
    suffix = "-" + args.target if args.target in ("installer", "update") else ""
    base = ROOT / "local/packages" / f"Windows-{__version__}-r{args.revision}{suffix}"
    result = build(args.output or base, args.revision, args.notes, args.notes_en,
                   target=args.target or "both", check_only=args.check)
    if args.check:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
