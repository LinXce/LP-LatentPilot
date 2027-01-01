"""Pinned public artifacts only. Hub libraries remain offline during training."""

import hashlib
import http.client
import os
import re
import shutil
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ..files import UserError, exclusive_lock, plain_path, sha256


def matches(file, spec, digest=None):
    if file.stat().st_size != spec["size"]:
        return False
    if "sha256" in spec:
        return (digest or sha256(file)) == spec["sha256"]
    # Git's blob ID covers the header too. Used only for the small config files.
    data = file.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == spec["git"]


def offline(model):
    return model["offline"] or any(
        os.getenv(k, "").strip().lower() in {"1", "yes", "true", "on"}
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def _stream(url, tmp, size, report, *, checkpoint=None, timeout=45):
    offset = tmp.stat().st_size if tmp.exists() else 0
    if offset == size:
        return
    request = Request(url, headers={"Accept-Encoding": "identity"})
    if 0 < offset < size:
        request.add_header("Range", f"bytes={offset}-")
    with urlopen(request, timeout=timeout) as response:
        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise UserError("下载源返回了网页，请更换来源")
        if response.status == 206:
            interval = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", interval)
            if (not match or int(match[1]) != offset or int(match[3]) != size
                    or not offset <= int(match[2]) < size):
                raise UserError("服务端返回了错误的断点范围")
        elif response.status == 200:
            if response.headers.get("Content-Length") not in (None, str(size)):
                raise UserError("下载源返回的文件长度不一致")
            offset = 0  # Server ignored Range. Restart instead of appending twice.
        else:
            raise UserError(f"意外的下载响应 HTTP {response.status}")
        if shutil.disk_usage(tmp.parent).free < size - offset:
            raise UserError(f"磁盘空间不足，需要 {size-offset} 字节，缓存目录 {tmp.parent}")
        if checkpoint:
            checkpoint()
        with tmp.open("ab" if offset else "wb") as dst:
            report(offset)
            last = time.monotonic()
            while block := response.read(2**20):
                if checkpoint:
                    checkpoint()
                offset += len(block)
                if offset > size:
                    raise UserError("下载内容超过官方文件长度")
                dst.write(block)
                if time.monotonic() - last >= (0.25 if checkpoint else 2):
                    report(offset)
                    last = time.monotonic()
            dst.flush()
            os.fsync(dst.fileno())
        if offset != size:
            raise OSError(f"未下载完整 {offset}/{size}")


def publish(tmp, path):
    """No replacement if another writer has already published the final file."""
    if os.name == "nt":
        os.rename(tmp, path)
    else:
        os.link(tmp, path)
        tmp.unlink()


def download(repo: dict, name: str, path: Path, emit):
    spec = repo["files"][name]
    remote = spec.get("repo_id", repo["id"])
    revision = spec.get("revision", repo["revision"])
    filename = spec.get("filename", name)
    url = f"https://huggingface.co/{remote}/resolve/{revision}/{filename}"
    path = plain_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = plain_path(path.with_suffix(path.suffix + ".part"))

    def report(done):
        emit("download", file=name, bytes=done, total=spec["size"])

    with exclusive_lock(path.parent / ".download.lock"):
        if path.exists():
            if not matches(path, spec):
                raise UserError(f"缓存校验失败，请移走此文件后重试 {path}")
            return
        if tmp.exists() and (not tmp.is_file() or tmp.stat().st_nlink != 1):
            raise UserError(f"临时文件异常 {tmp}")
        for attempt in range(3):
            try:
                _stream(url, tmp, spec["size"], report)
                if not matches(tmp, spec):
                    # Never publish corrupt bytes. Only our private partial can be reset.
                    tmp.unlink()
                    if not attempt:
                        continue
                    raise UserError(f"官方文件校验失败 {name}")
                publish(tmp, path)
                report(spec["size"])
                return
            except (OSError, http.client.HTTPException) as exc:
                if isinstance(exc, HTTPError) and exc.code in (401, 403):
                    raise UserError(f"{name} 需要访问权限。请在 https://huggingface.co/{remote} 核对授权，"
                                    "将文件放到本机并指定模型路径") from None
                retry = not isinstance(exc, HTTPError) or exc.code in (408, 429, 500, 502, 503, 504)
                if attempt == 2 or not retry:
                    cause = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
                    raise UserError(f"下载失败 {name} ({cause})，可重新执行以续传，"
                                    f"或在本地提供该组件。来源 {url}") from None
                emit("download_retry", file=name, attempt=attempt + 2)
                time.sleep(2**attempt)
