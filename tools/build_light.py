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

from build_portable import ROOT, pack
from launcher.icon import icon
from provision import bundle, online, release, update_zip
from provision.inventory import platform_check

from lp_trainer import __version__
from lp_trainer.files import UserError, plain_path, sha256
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


def make_update(payload, output, notes):
    output.mkdir()
    prefix = release.PRODUCT + "/"
    with zipfile.ZipFile(payload) as kit:
        meta = release.manifest(json.loads(kit.read(prefix + release.MANIFEST)), kit=True)
        meta["sha256"] = {k: v for k, v in meta["sha256"].items() if not k.startswith(release.KIT)}
        meta["notes"] = notes.strip()
        release.manifest(meta)
        file = output / f"{release.PRODUCT}-{meta['trainer']}-r{meta['revision']}-Update.zip"
        with zipfile.ZipFile(file, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as archive:
            for name in sorted(meta["sha256"]):
                archive.writestr(name, kit.read(prefix + name))
            archive.writestr(release.MANIFEST, json.dumps(meta, ensure_ascii=False, indent=2))
    info = update_zip.index(file)
    file.with_suffix(".zip.sha256").write_text(f"{info['sha256']}  {file.name}\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        update_zip.extract(file, info, Path(tmp) / "app")
    return info


def build(dest, revision, notes):
    platform_check()
    if not 1 <= revision < 2**31:
        raise UserError("需要一个递增的正整数修订号")
    online.packages(pins(ROOT / "LP-Trainer"))
    dest = plain_path(dest)
    if dest.exists():
        raise UserError("构建目录已存在，请使用新的 --output 目录或递增修订号")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="lp-light-") as temp:
        work = plain_path(Path(temp))
        product = work / "release"
        product.mkdir()
        kit = bundle.prepare(work / "kit", ROOT / "LP-Trainer", offline=False)
        payload = work / "kit.zip"
        pack(payload, kit, offline=False, revision=revision)
        info = make_update(payload, product / "updates", notes)
        program = product / NAME
        compile_installer(work, payload, program, revision)
        (product / (NAME + ".sha256")).write_text(f"{sha256(program)}  {NAME}\n", encoding="utf-8")
        print(f"{NAME}  {program.stat().st_size:,} bytes")
        print(f"{info['file']}  {info['bytes']:,} bytes")
        product.rename(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision", type=int, default=release.REVISION)
    parser.add_argument("--notes", default="支持在「设置 → 软件更新」中选择更新包、核对版本和重启安装。")
    args = parser.parse_args()
    base = ROOT / "local/packages" / f"Windows-{__version__}-r{args.revision}"
    build(args.output or base, args.revision, args.notes)
