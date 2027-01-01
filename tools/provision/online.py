"""Install only pinned, hash-verified wheels, with no dependency resolution during setup."""

import os
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from lp_trainer.files import UserError, plain_path, read_json

from .downloads import endpoint, fetch
from .inventory import checked, relative

WHEELS = Path(__file__).with_name("windows-wheels.json")
_RUN = "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"


def packages(lock, manifest=None):
    records = manifest if isinstance(manifest, dict) else read_json(plain_path(manifest or WHEELS))
    if records.keys() != lock.keys():
        raise UserError("下载清单和训练依赖不一致，请使用配套的安装包")
    for key, row in records.items():
        if not isinstance(row, dict) or row.get("version") != lock[key]:
            raise UserError(f"{key} 版本不匹配，请检查安装包")
        address = endpoint(row.get("url"))
        allowed = {"download.pytorch.org", "download-r2.pytorch.org"} if key == "torch" else {"files.pythonhosted.org"}
        name = row.get("name")
        if (address.netloc not in allowed or relative(name).name != name or not name.endswith(".whl")
                or urllib.parse.unquote(address.path.split("/")[-1]) != name
                or not name.lower().replace("_", "-").startswith(f"{key}-{lock[key]}-".lower())
                or type(row.get("bytes")) is not int or not 0 < row["bytes"] <= 4 << 30
                or not re.fullmatch("[0-9a-f]{64}", str(row.get("sha256")))):
            raise UserError(f"{key} 下载文件信息无效")
    return records


def retrieve(lock, cache, notify, manifest=None, *, use_mirrors=True):
    records = packages(lock, manifest)
    cache = plain_path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    total = sum(row["bytes"] for row in records.values())
    done = 0
    files = []
    failed = set()

    def get_wheel(i, key, row, done):
        shown, last = -1, 0.0
        origin = "本地缓存"

        def selected(host, received):
            nonlocal origin, shown
            origin = {"mirrors.aliyun.com": "阿里云镜像", "mirrors.nju.edu.cn": "南大镜像",
                      "pypi.tuna.tsinghua.edu.cn": "清华镜像"}.get(host, "官方源")
            shown = -1
            progress(received)

        def progress(count):
            nonlocal shown, last
            current = (done + count) * 100 // total
            now = time.monotonic()
            if current != shown or now - last > 1:
                notify(f"下载与校验 {i}/{len(records)}  ·  {key}  ·  {origin}   "
                       f"{(done+count)/2**20:,.0f} / {total/2**20:,.0f} MiB   {current}%")
                shown = current
                last = now

        return fetch(row["url"], cache / row["name"], row["bytes"], row["sha256"], progress,
                     use_mirrors=use_mirrors, failed=failed, source=selected)

    for i, (key, row) in enumerate(sorted(records.items(), key=lambda item: -item[1]["bytes"]), 1):
        files.append(get_wheel(i, key, row, done))
        done += row["bytes"]
    return files


def download(lock, folder: Path, notify, *, cache=None, manifest=None):
    wheels = Path(sys.base_prefix) / "Lib/ensurepip/_bundled"
    candidates = list(wheels.glob("pip-*.whl"))
    if len(candidates) != 1:
        raise UserError("当前 Python 未附带 pip，请使用离线整合包")
    wheel = checked(wheels, candidates[0].name)
    files = retrieve(lock, cache or folder / "downloads", notify, manifest)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "PYTHON"))}
    env.update(PIP_CONFIG_FILE=os.devnull, TEMP=str(folder), TMP=str(folder))
    target = folder / "packages"
    notify(f"正在离线安装已校验的 {len(files)} 项依赖，解压 PyTorch 可能需要几分钟")
    args = [sys.executable, "-I", "-B", "-X", "utf8", "-c", _RUN, str(wheel),
            "--isolated", "--disable-pip-version-check", "--no-input", "install",
            "--target", str(target), "--no-index", "--no-compile", "--no-deps",
            "--no-cache-dir", "--only-binary=:all:", *map(str, files)]
    process = subprocess.run(args, cwd=folder, env=env, stdin=subprocess.DEVNULL, check=False,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if process.returncode:
        raise UserError("固定依赖安装失败。请检查空间和目录长度，或选择离线包。"
                        + process.stderr.decode("utf-8", "replace")[-360:])
    return target


def clear_downloads(cache, lock, notify, manifest=None):
    """After the verified switch discard only files we can identify as our downloads."""
    try:
        for row in packages(lock, manifest).values():
            file = plain_path(cache / row["name"])
            if file.is_file() and file.stat().st_size == row["bytes"] and file.stat().st_nlink == 1:
                file.unlink()
        if cache.is_dir() and not any(cache.iterdir()):
            cache.rmdir()
    except (OSError, ValueError):
        notify("独立环境已就绪，部分下载缓存仍保留在 local/setup-downloads")
