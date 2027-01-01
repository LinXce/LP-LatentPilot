"""Explicit interactive downloads from known hosts. Training retains its own offline policy."""

import http.client
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from ..files import UserError, exclusive_lock, plain_path, sha256
from . import transfer

SOURCES = {"hf": "Hugging Face", "mirror": "HF 镜像", "ms": "魔搭 ModelScope"}
_MS = {
    "OpenMOSS-Team/MOSS-Image-Base": "OpenMOSS/MOSS-Image-Base",
    "OpenMOSS-Team/MOSS-Image-SFT": "OpenMOSS/MOSS-Image-SFT",
    "google-t5/t5-small": "AI-ModelScope/t5-small",
}
_NETWORK = (OSError, http.client.HTTPException, UserError)


def url(file, source):
    # The catalog owns both repository and filename. Mirror bytes must pass the same pinned hash.
    if source == "ms":
        repo = _MS.get(file.repo, file.repo)
        return f"https://modelscope.cn/models/{repo}/resolve/master/{quote(file.remote)}"
    host = {"hf": "huggingface.co", "mirror": "hf-mirror.com"}[source]
    return f"https://{host}/{file.repo}/resolve/{file.revision}/{quote(file.remote)}"


def _failure(exc):
    if isinstance(exc, HTTPError):
        exc.close()
        return f"HTTP {exc.code}"
    if isinstance(exc, UserError):
        return str(exc)[:160]
    return type(exc).__name__


def _probe(file, source):
    length = min(256 * 1024, file.size)
    request = Request(url(file, source), headers={"Range": f"bytes=0-{length-1}", "Accept-Encoding": "identity"})
    start = time.monotonic()
    try:
        with urlopen(request, timeout=5) as response:
            if response.status == 206:
                interval = response.headers.get("Content-Range", "")
                if not re.fullmatch(f"bytes 0-{length-1}/{file.size}", interval):
                    raise UserError("文件长度不匹配")
            elif response.status != 200 or response.headers.get("Content-Length") not in (None, str(file.size)):
                raise UserError("文件长度不匹配")
            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise UserError("站点未返回模型文件")
            if len(response.read(length)) != length:
                raise UserError("测速数据不完整")
        return dict(source=source, rate=round(length / max(.001, time.monotonic() - start)))
    except _NETWORK as exc:
        return dict(source=source, rate=0, error=_failure(exc))


def rank(file):
    """Rank by equal-size ranged GETs including connection latency, never a HEAD-only estimate."""
    with ThreadPoolExecutor(max_workers=len(SOURCES), thread_name_prefix="lp-source") as pool:
        return sorted(pool.map(lambda s: _probe(file, s), SOURCES), key=lambda r: -r["rate"])


def verify(file, path, check):
    digest = sha256(path, on_read=lambda _: check()) if "sha256" in file.spec else None
    return transfer.matches(path, file.spec, digest)


def acquire(file, path, order, report, check):
    path = plain_path(path)
    check()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = plain_path(path.with_suffix(path.suffix + ".part"))
    with exclusive_lock(path.parent / ".download.lock"):
        if path.exists():
            report("verify", "", file.size)
            if not verify(file, path, check):
                raise UserError(f"本地文件校验失败，已保留原文件。请检查或更换目录 {path}")
            return
        if not order:
            raise UserError(f"预览时已有的文件已移动，请重新检查 {path}")
        if partial.exists() and (not partial.is_file() or partial.stat().st_nlink != 1
                                 or partial.stat().st_size > file.size):
            raise UserError(f"断点文件异常，请检查 {partial}")
        problems = []
        # Auto may change source, never the selected precision. A manual choice stays on one host.
        for source in [*order, order[0]]:
            check()
            try:
                report("download", source, partial.stat().st_size if partial.exists() else 0)
                transfer._stream(url(file, source), partial, file.size,
                                 lambda n: report("download", source, n), checkpoint=check, timeout=15)
                report("verify", source, file.size)
                if not verify(file, partial, check):
                    partial.unlink()
                    raise UserError("文件哈希与发布清单不符")
                check()
                transfer.publish(partial, path)
                return
            except _NETWORK as exc:
                problems.append(SOURCES[source] + " " + _failure(exc))
                if path.exists():
                    break
        raise UserError(f"{file.name} 未完成。{'，'.join(dict.fromkeys(problems))}。可重试续传或选择本地文件。")
