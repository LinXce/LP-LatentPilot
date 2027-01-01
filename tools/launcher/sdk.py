"""Retrieve only the pinned native WebView2 loader and C++ headers at build time."""

import hashlib
import io
import urllib.request
from pathlib import Path
from zipfile import ZipFile

VERSION = "1.0.4402.50"
PACKAGE = f"microsoft.web.webview2.{VERSION}.nupkg"
URL = f"https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/{VERSION}/{PACKAGE}"
SHA256 = "ce932a5fc2e49a050839434eec3d31f8ff0b7cb8e2ffcc79cb541b256f4b1f2b"
FILES = ("include/WebView2.h", "include/WebView2EnvironmentOptions.h", "x64/WebView2LoaderStatic.lib")


def prepare(cache: Path, destination: Path):
    package = cache / PACKAGE
    if package.is_file():
        data = package.read_bytes()
    else:
        print("Fetching Microsoft.Web.WebView2", VERSION, "from NuGet")
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read(40 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError(f"WebView2 SDK 校验失败。请检查 {package}")
    with ZipFile(io.BytesIO(data)) as sdk:
        for member in FILES:
            (destination / Path(member).name).write_bytes(sdk.read("build/native/" + member))
        for leaf in ("LICENSE.txt", "NOTICE.txt"):
            license_path = Path(__file__).parent / "licenses" / ("WebView2-" + leaf)
            if sdk.read(leaf).decode().splitlines() != license_path.read_text(encoding="utf8").splitlines():
                raise RuntimeError(f"请核对 WebView2 附带声明 {license_path}")
    if not package.exists():
        cache.mkdir(exist_ok=True, parents=True)
        with package.open("xb") as f:
            f.write(data)
