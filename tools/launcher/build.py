"""Build the x64 Windows client with MSVC and the pinned WebView2 SDK."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from icon import icon
from sdk import prepare

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
NAME = "LP-LatentPilot.exe"


def toolchain():
    import winreg

    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    path = subprocess.check_output(
        [
            finder,
            "-utf8",
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        encoding="utf-8-sig",
        creationflags=subprocess.CREATE_NO_WINDOW,
    ).strip()
    if not path:
        raise RuntimeError("需要 Visual Studio 的 x64 C++ 生成工具")
    vc = Path(path) / "VC"
    version = (vc / "Auxiliary/Build/Microsoft.VCToolsVersion.default.txt").read_text().strip()
    compiler = vc / "Tools/MSVC" / version
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows Kits\Installed Roots") as key:
        sdk = Path(winreg.QueryValueEx(key, "KitsRoot10")[0])
    kits = [p.name for p in (sdk / "Include").glob("10.*") if (sdk / "bin" / p.name / "x64/rc.exe").is_file()]
    if not kits:
        raise RuntimeError("需要 Windows 10 或 11 SDK")
    latest = max(kits, key=lambda v: tuple(map(int, v.split("."))))
    return compiler, sdk, latest


def resources():
    version = json.loads((ROOT / "LP-Canvas/package.json").read_bytes())["version"]
    parts = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-dev\.(\d+))?", version)
    if not parts:
        raise ValueError("Unexpected Canvas version")
    numbers = ",".join(parts.groups("0"))
    return f'''1 ICON "app.ico"
1 VERSIONINFO
FILEVERSION {numbers}
PRODUCTVERSION {numbers}
FILEOS 0x40004L
FILETYPE 1
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904b0"
    BEGIN
      VALUE "FileDescription", "LP-LatentPilot Desktop"
      VALUE "FileVersion", "{version}"
      VALUE "ProductName", "LP-LatentPilot"
      VALUE "ProductVersion", "{version}"
      VALUE "OriginalFilename", "{NAME}"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
'''


def build():
    if os.name != "nt":
        raise RuntimeError("请在 Windows x64 构建")
    vc, sdk, version = toolchain()
    binary = vc / "bin/Hostx64/x64"
    include, lib = sdk / "Include" / version, sdk / "Lib" / version
    output = ROOT / NAME
    work = ROOT / "local"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="build-launcher-") as temp:
        tmp = Path(temp)
        prepare(work / "sdk", tmp)
        (tmp / "app.ico").write_bytes(icon())
        (tmp / "app.rc").write_text(resources(), encoding="ascii")
        subprocess.run(
            [sdk / "bin" / version / "x64/rc.exe", "/nologo", "app.rc"],
            cwd=tmp,
            stdout=sys.stdout,
            stderr=sys.stderr,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        common = [
            binary / "cl.exe",
            "/nologo",
            "/O1",
            "/MT",
            "/utf-8",
            "/W4",
            "/WX",
            "/DNOMINMAX",
            "/Brepro",
            "/I",
            vc / "include",
            "/I",
            include / "ucrt",
            "/I",
            include / "shared",
            "/I",
            include / "um",
        ]
        subprocess.run(
            [*common, "/std:c17", "/c", SOURCE / "windows.c"],
            cwd=tmp,
            stdout=sys.stdout,
            stderr=sys.stderr,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        subprocess.run(
            [
                *common,
                "/std:c++20",
                "/EHsc",
                "/Zc:__cplusplus",
                "/external:W0",
                "/external:I",
                tmp,
                "/external:I",
                include / "cppwinrt",
                "/external:I",
                include / "winrt",
                "/Fe:" + NAME,
                "windows.obj",
                SOURCE / "desktop.cpp",
                SOURCE / "close.cpp",
                SOURCE / "frame.cpp",
                SOURCE / "tray.cpp",
                SOURCE / "editor.cpp",
                SOURCE / "monitor.cpp",
                SOURCE / "summary.cpp",
                SOURCE / "shutdown.cpp",
                SOURCE / "updates.cpp",
                "app.res",
                "/link",
                "/SUBSYSTEM:WINDOWS",
                "/MANIFEST:EMBED",
                "/MACHINE:X64",
                "/LIBPATH:" + str(vc / "lib/x64"),
                "/LIBPATH:" + str(lib / "um/x64"),
                "/LIBPATH:" + str(lib / "ucrt/x64"),
                "user32.lib",
                "comctl32.lib",
                "comdlg32.lib",
                "kernel32.lib",
                "gdi32.lib",
                "ole32.lib",
                "oleaut32.lib",
                "shell32.lib",
                "shlwapi.lib",
                "version.lib",
                "advapi32.lib",
                "runtimeobject.lib",
                "windowsapp.lib",
                "winhttp.lib",
                "dwmapi.lib",
                "WebView2LoaderStatic.lib",
                "/INCREMENTAL:NO",
                "/DYNAMICBASE",
                "/NXCOMPAT",
                "/OPT:REF",
                "/OPT:ICF",
                "/Brepro",
            ],
            # The linker invokes rc.exe to embed the common-controls manifest.
            env={**os.environ, "PATH": str(sdk / "bin" / version / "x64") + os.pathsep + os.environ["PATH"]},
            cwd=tmp,
            stdout=sys.stdout,
            stderr=sys.stderr,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        # Verify the executable before swapping out the installed launcher.
        # Without this dependency Windows cannot resolve TaskDialogIndirect.
        subprocess.run(
            [sdk / "bin" / version / "x64/mt.exe", "-nologo", f"-inputresource:{NAME};#1",
             "-out:embedded.manifest"],
            cwd=tmp, check=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if b"Microsoft.Windows.Common-Controls" not in (tmp / "embedded.manifest").read_bytes():
            raise RuntimeError("启动器缺少 Windows 通用控件清单，已保留原程序")
        (tmp / NAME).replace(output)
    print(f"{output}  {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    build()
