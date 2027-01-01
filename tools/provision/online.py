"""Install only pinned, hash-verified wheels, with no dependency resolution during setup."""

import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path

from lp_trainer.files import UserError, plain_path, read_json

from .downloads import endpoint, fetch
from .inventory import checked, relative
from .language import Text

WHEELS = Path(__file__).with_name("windows-wheels.json")
_RUN = "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"


class DownloadProgress(Text):
    """The UI can offer pause without interpreting the displayed language."""


def estimate(records, cache):
    """Metadata only. A cached prefix remains untrusted until fetch checks the full digest."""
    cache = plain_path(cache)
    total = remaining = 0
    for row in records.values():
        size = row["bytes"]
        total += size
        saved = 0
        for suffix in ("", ".part"):
            file = plain_path(cache / (row["name"] + suffix))
            if not file.exists():
                continue
            stat = file.stat()
            if not file.is_file() or stat.st_nlink != 1:
                raise UserError("下载缓存目录存在非普通文件，请检查目录")
            if stat.st_size == size or suffix and stat.st_size < size:
                saved = max(saved, stat.st_size)
        remaining += size - saved
    return {"count": len(records), "bytes": total, "remaining": remaining}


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


# Keep large downloads (which can already open six range requests) exclusive.
_SMALL_WHEEL = 16 << 20
_WORKERS = 3


class _Batch:
    """One serialized progress stream and cancellation boundary for all small wheels."""

    def __init__(self, records, notify):
        self.count = len(records)
        self.total = sum(r["bytes"] for r in records.values())
        self.notify = notify
        self.mutex = threading.Lock()
        self.error = None
        self.failed_hosts = set()
        self.offsets = {}
        self.finished = 0
        self.shown = -1
        self.last = 0.0

    def progress(self, key, origin, received, *, force=False, verified=False):
        with self.mutex:
            if self.error is not None:
                raise CancelledError()
            # A mirror switch can reuse a prefix or restart at zero. Never count it twice.
            self.offsets[key] = received
            size = sum(self.offsets.values())
            self.finished += int(verified)
            complete = self.finished == self.count
            percent = 100 if complete else min(99, size * 100 // self.total)
            now = time.monotonic()
            if force or complete or percent != self.shown or now - self.last > 1:
                self.notify(DownloadProgress("下载与校验 {0}/{1}  ·  {2}  ·  {3}   {4} / {5} MiB   {6}%",
                                             min(self.finished + 1, self.count), self.count, key, origin,
                                             f"{size/2**20:,.0f}", f"{self.total/2**20:,.0f}", percent))
                self.shown, self.last = percent, now


def retrieve(lock, cache, notify, manifest=None, *, use_mirrors=True):
    records = packages(lock, manifest)
    cache = plain_path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    batch = _Batch(records, notify)

    def get_wheel(item):
        key, row = item
        origin = Text("本地缓存")
        with batch.mutex:
            if batch.error is not None:
                return
            failed = batch.failed_hosts.copy()

        def selected(host, received):
            nonlocal origin
            origin = Text({"mirrors.aliyun.com": "阿里云镜像", "mirrors.nju.edu.cn": "南大镜像",
                           "pypi.tuna.tsinghua.edu.cn": "清华镜像"}.get(host, "官方源"))
            batch.progress(key, origin, received, force=True)

        def progress(count):
            batch.progress(key, origin, count)

        try:
            file = fetch(row["url"], cache / row["name"], row["bytes"], row["sha256"], progress,
                         use_mirrors=use_mirrors, failed=failed, source=selected)
            batch.progress(key, origin, row["bytes"], verified=True)
            return file
        except Exception as exc:
            # Preserve the first error (including the wizard's pause signal). Stop
            # queued transfers and let active ones close their partial files first.
            with batch.mutex:
                if batch.error is None:
                    batch.error = exc
        finally:
            with batch.mutex:
                batch.failed_hosts.update(failed)

    items = sorted(records.items(), key=lambda item: -item[1]["bytes"])
    files = []
    for item in items:
        if item[1]["bytes"] <= _SMALL_WHEEL:
            break
        files.append(get_wheel(item))
        if batch.error is not None:
            raise batch.error
    small = items[len(files):]
    if len(small) > 1:
        with ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="lp-wheel") as pool:
            files.extend(pool.map(get_wheel, small))
    elif small:
        files.append(get_wheel(small[0]))
    if batch.error is not None:
        raise batch.error
    return files


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def wheel_list(directory, rows, *, receipt=None):
    directory = plain_path(directory.expanduser())
    if not directory.is_dir():
        raise UserError(f"依赖目录不可用 {directory}")
    lines = []
    for key, row in sorted(rows.items()):
        path = plain_path(directory / row["name"])
        info = path.stat() if path.is_file() else None
        if info is None or info.st_size != row["bytes"]:
            raise UserError(Text("缺少匹配的 {0} 文件或长度不符 {1}", key, path.name))
        if receipt is not None:
            receipt[path.name] = _identity(info)
        # pip validates even the offline wheels against the embedded lock before installation.
        lines.append(f"{path.as_uri()} --hash=sha256:{row['sha256']}")
    return "\n".join(lines) + "\n"


def download(lock, folder: Path, notify, *, cache=None, manifest=None, use_mirrors=True, receipt=None):
    wheels = Path(sys.base_prefix) / "Lib/ensurepip/_bundled"
    candidates = list(wheels.glob("pip-*.whl"))
    if len(candidates) != 1:
        raise UserError("当前 Python 未附带 pip，请使用离线整合包")
    wheel = checked(wheels, candidates[0].name)
    cache = cache or folder / "downloads"
    rows = packages(lock, manifest)
    retrieve(lock, cache, notify, rows, use_mirrors=use_mirrors)
    # A file list keeps the Windows command short even with long installation paths.
    requirements = folder / "wheels.txt"
    requirements.write_text(wheel_list(cache, rows, receipt=receipt), encoding="ascii")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "PYTHON"))}
    env.update(PIP_CONFIG_FILE=os.devnull, TEMP=str(folder), TMP=str(folder))
    target = folder / "packages"
    notify(Text("正在离线安装已校验的 {0} 项依赖，解压 PyTorch 可能需要几分钟", len(rows)))
    args = [sys.executable, "-I", "-B", "-X", "utf8", "-c", _RUN, str(wheel),
            "--isolated", "--disable-pip-version-check", "--no-input", "install",
            "--target", str(target), "--no-index", "--no-compile", "--no-deps",
            "--no-cache-dir", "--only-binary=:all:", "--require-hashes", "-r", str(requirements)]
    process = subprocess.run(args, cwd=folder, env=env, stdin=subprocess.DEVNULL, check=False,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if process.returncode:
        raise UserError("固定依赖安装失败。请检查空间和目录长度，或选择离线包。"
                        + process.stderr.decode("utf-8", "replace")[-360:])
    return target


def clear_downloads(cache, receipt, notify):
    """Only discard unchanged files used by this successful pip invocation."""
    retained = False
    try:
        cache = plain_path(cache)
        for name, stamp in receipt.items():
            file = plain_path(cache / relative(name))
            if file.parent != cache or not file.is_file():
                continue
            info = file.stat()
            if info.st_nlink == 1 and _identity(info) == stamp:
                file.unlink()
            else:
                retained = True
        if cache.is_dir() and not any(cache.iterdir()):
            cache.rmdir()
    except (OSError, ValueError):
        retained = True
    if retained:
        notify("独立环境已就绪。部分下载缓存已变动或仍在使用，已保留。")
