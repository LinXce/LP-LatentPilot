"""Bounded, explicit HTTPS transfers. A partial file is never considered a verified download."""

import hashlib
import http.client
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lp_trainer.files import UserError, plain_path, sha256


# Only rewrite the two known upstream path prefixes. Never look up an index or accept
# a URL or hash from a mirror. A new upstream layout will use its original URL.
_BASES = {
    "download.pytorch.org": ("/whl/", ("mirrors.aliyun.com/pytorch-wheels/", "mirrors.nju.edu.cn/pytorch/whl/")),
    "files.pythonhosted.org": ("/packages/", ("pypi.tuna.tsinghua.edu.cn/packages/", "mirrors.aliyun.com/pypi/packages/")),
}
_BASES["download-r2.pytorch.org"] = _BASES["download.pytorch.org"]
_MIRRORS = {site.split("/")[0] for _, sites in _BASES.values() for site in sites}


def mirror_urls(url):
    source = endpoint(url)
    prefix, sites = _BASES.get(source.netloc, ("", ()))
    if not source.path.startswith(prefix):
        return ()
    name = source.path[len(prefix):]
    return tuple(f"https://{site}{name}" for site in sites)


def endpoint(url):
    if not isinstance(url, str) or len(url) > 2048 or re.search(r"[\s\\\x00-\x1f]", url):
        raise UserError("请填写完整的 HTTPS 地址")
    value = urllib.parse.urlsplit(url)
    if (value.scheme != "https" or not value.hostname or value.username is not None
            or value.password is not None or value.query or value.fragment or not value.path.startswith("/")
            or not value.path.isascii() or any(p in (".", "..") for p in value.path.split("/"))):
        raise UserError("仅支持不含凭据、参数和片段的 HTTPS 地址")
    return value


class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        src, dest = endpoint(request.full_url), urllib.parse.urlsplit(newurl)
        if (dest.scheme != "https" or dest.username is not None or dest.password is not None
                or (src.hostname, src.port) != (dest.hostname, dest.port)):
            raise UserError("下载地址跳转到了不同来源，请改用直接的 HTTPS 地址")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def request(url, offset=0, end=None):
    address = endpoint(url)
    headers = {"Accept-Encoding": "identity", "User-Agent": "LP-LatentPilot/Setup"}
    if offset or end is not None:
        headers["Range"] = f"bytes={offset}-{end if end is not None else ''}"
    timeout = 12 if address.hostname in _MIRRORS else 45
    return urllib.request.build_opener(_Redirect()).open(urllib.request.Request(url, headers=headers), timeout=timeout)


class _NoRanges(Exception):
    pass


def _range(url, start, end, size):
    # One dropped connection should not evict an otherwise fast mirror for a 2 GB wheel.
    retries = 1 if endpoint(url).hostname in _MIRRORS else 2
    for attempt in range(retries + 1):
        try:
            with request(url, start, end) as response:
                if response.status == 200:
                    raise _NoRanges
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise UserError("下载分段范围与请求不符")
                block = response.read(end - start + 2)
                if len(block) != end - start + 1:
                    raise ConnectionError("分段下载中断")
                return block
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
                if exc.code == 416:
                    raise _NoRanges from exc
            if (attempt == retries
                    or isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500):
                raise
            time.sleep(attempt + 1)


def _large(url, partial, size, offset, notify):
    """Bound RAM and open requests. Only persist a contiguous prefix so a retry needs no sidecar."""
    digest = hashlib.sha256()
    if offset:
        with partial.open("rb") as fp:
            while data := fp.read(1 << 20):
                digest.update(data)
    notify(offset)
    start = offset
    # Probe actual range support before opening parallel requests.
    started = time.monotonic()
    first = _range(url, start, min(start + (1 << 20), size) - 1, size)
    # Long range requests can otherwise leave all workers waiting behind a
    # single slow connection on metered or high-latency networks.
    elapsed = time.monotonic() - started
    block = (1 if elapsed > 0.6 else 3 if elapsed > 0.2 else 8) << 20
    start += len(first)
    with partial.open("ab" if offset else "wb") as fp, ThreadPoolExecutor(max_workers=6) as pool:
        digest.update(first)
        fp.write(first)
        notify(start)
        spans = iter(range(start, size, block))
        pending = []
        while True:
            while len(pending) < 6 and (pos := next(spans, None)) is not None:
                pending.append(pool.submit(_range, url, pos, min(pos + block, size) - 1, size))
            if not pending:
                break
            chunk = pending.pop(0).result()
            fp.write(chunk)
            digest.update(chunk)
            notify(fp.tell())
    return digest.hexdigest()


def _receive(url, partial, size, notify, *, mirror=False):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == size:
        return sha256(partial)
    if offset > size:
        partial.unlink()
        offset = 0
    if size > 128 << 20 and size - offset > 1 << 20:
        try:
            return _large(url, partial, size, offset, notify)
        except _NoRanges:
            if mirror:
                raise UserError("镜像不支持分段下载，正在更换来源") from None
            offset = 0
    with request(url, offset) as response:
        if response.status == 200:
            if offset and mirror:
                raise UserError("镜像不支持续传，正在更换来源")
            offset = 0  # Server ignored Range, restart instead of appending duplicate content.
        elif response.status != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
            raise UserError("远端返回了错误的下载区间")
        length = response.headers.get("Content-Length")
        if length is not None and str(length) != str(size - offset):
            raise UserError("远端文件长度与已核准清单不符")
        digest = hashlib.sha256()
        if offset:
            with partial.open("rb") as src:
                while part := src.read(1 << 20):
                    digest.update(part)
        elif partial.exists():
            partial.unlink()
        with partial.open("ab" if offset else "xb") as handle:
            notify(offset)
            while chunk := response.read(1 << 20):
                offset += len(chunk)
                if offset > size:
                    raise UserError("下载超出已核准大小")
                digest.update(chunk)
                handle.write(chunk)
                notify(offset)
        if offset != size:
            raise ConnectionError("文件尚未下载完整")
        return digest.hexdigest()


def fetch(url: str, dest: Path, size: int, digest: str, notify, *, use_mirrors=False, failed=None, source=None):
    endpoint(url)
    dest = plain_path(dest)
    partial = plain_path(dest.with_name(dest.name + ".part"))
    for item in (dest, partial):
        if item.exists() and (not item.is_file() or item.stat().st_nlink != 1):
            raise UserError("下载缓存目录存在非普通文件，请检查目录")
    if dest.exists() and dest.stat().st_size == size and sha256(dest) == digest:
        notify(size)
        return dest
    if partial.is_file() and partial.stat().st_size == size:
        if sha256(partial) == digest:
            os.replace(partial, dest)
            notify(size)
            return dest
        partial.unlink()

    def select(host):
        if source:
            received = partial.stat().st_size if partial.exists() else 0
            source(host, received if received < size else 0)

    if use_mirrors:
        for mirror in mirror_urls(url):
            host = endpoint(mirror).hostname
            if failed is not None and host in failed:
                continue
            select(host)
            try:
                actual = _receive(mirror, partial, size, notify, mirror=True)
            except (OSError, http.client.HTTPException, UserError) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                elif isinstance(exc, (PermissionError, FileNotFoundError, FileExistsError)):
                    raise
            else:
                if actual == digest:
                    os.replace(partial, dest)
                    return dest
                partial.unlink(missing_ok=True)
            # A missing or unreachable mirror should not delay all remaining wheels.
            if failed is not None:
                failed.add(host)
    official = endpoint(url).hostname
    select(official)
    restarted = False
    for attempt in range(3):
        try:
            resumed = partial.exists() and partial.stat().st_size > 0
            actual = _receive(url, partial, size, notify)
            if actual != digest:
                partial.unlink(missing_ok=True)
                # A bad cached prefix can poison an otherwise correct official suffix.
                # Retry from byte zero once, never reuse an unverified composite.
                if resumed and not restarted and attempt < 2:
                    restarted = True
                    select(official)
                    continue
                raise UserError("下载文件的 SHA-256 校验失败，已丢弃异常内容。请重试或使用离线包。")
            os.replace(partial, dest)
            return dest
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc, (PermissionError, FileNotFoundError, FileExistsError)):
                raise
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
                if exc.code == 416:
                    partial.unlink(missing_ok=True)
            if attempt == 2:
                raise UserError(f"{dest.name} 下载失败。已保留进度，可检查网络和磁盘后重试。") from exc
            time.sleep(attempt + 1)
