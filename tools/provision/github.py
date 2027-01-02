"""Opt-in, read-only access to the official LP-LatentPilot stable release."""

import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from lp_trainer.files import UserError, atomic_file, plain_path, sha256

from . import release, update_zip
from .language import Text

API = "https://api.github.com/repos/LinXce/LP-LatentPilot/releases"
PAGE = "https://github.com/LinXce/LP-LatentPilot/releases"
_VERSION = r"(?P<version>\d{1,5}\.\d{1,5}\.\d{1,5}(?:[.-]dev\.?\d{1,6})?)"
_NAMES = {
    "windows": (r"LP-LatentPilot-Install\.exe", 128 << 20),
    "linux": (rf"LP-LatentPilot-{_VERSION}-linux-x86_64\.run", 512 << 20),
    "update": (rf"LP-LatentPilot-{_VERSION}-r(?P<revision>[1-9]\d{{0,9}})-Update\.zip", update_zip.MAX_PACKAGE),
}
_INVALID = "GitHub 发行文件缺少有效的大小或 SHA-256 校验信息。"
_UNAVAILABLE = "暂时无法访问 GitHub Releases，请检查网络或稍后再试。"


@dataclass(frozen=True)
class Asset:
    name: str
    number: int
    size: int
    digest: str
    version: str
    revision: int


class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urllib.parse.urlsplit(newurl)
        if (not req.full_url.startswith(API + "/assets/") or dest.scheme != "https"
                or dest.netloc not in {"release-assets.githubusercontent.com", "objects.githubusercontent.com"}
                or dest.fragment):
            raise UserError("GitHub 文件跳转地址无效。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(asset=None):
    binary = asset is not None
    url = f"{API}/assets/{asset.number}" if binary else API + "/latest"
    headers = {"User-Agent": "LP-LatentPilot/Updates", "Accept-Encoding": "identity",
               "Accept": "application/octet-stream" if binary else "application/vnd.github+json"}
    return urllib.request.build_opener(_Redirect()).open(urllib.request.Request(url, headers=headers), timeout=20)


def latest(kind):
    """No client-provided URL, pre-release, source archive or executable as an app update."""
    pattern, limit = _NAMES[kind]
    try:
        with _open() as response:
            raw = response.read((1 << 20) + 1)
            if response.status != 200 or len(raw) > 1 << 20:
                raise UserError(_INVALID)
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == 404:
            return None
        raise UserError(_UNAVAILABLE) from None
    except (OSError, http.client.HTTPException):
        raise UserError(_UNAVAILABLE) from None
    try:
        meta = json.loads(raw)
    except (ValueError, RecursionError):
        raise UserError(_INVALID) from None
    if (not isinstance(meta, dict) or meta.get("prerelease") is not False or meta.get("draft") is not False
            or not isinstance(meta.get("assets"), list)):
        raise UserError(_INVALID)
    matches = []
    for item in meta["assets"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise UserError(_INVALID)
        match = re.fullmatch(pattern, item["name"], re.ASCII)
        if not match or item.get("state") != "uploaded":
            continue
        size, number = item.get("size"), item.get("id")
        digest = re.fullmatch("sha256:([0-9a-f]{64})", str(item.get("digest")))
        revision = int(match.groupdict().get("revision", 0))
        if (not digest or type(number) is not int or not 0 < number < 2**63
                or type(size) is not int or not 0 < size <= limit or revision >= 2**31):
            raise UserError(_INVALID)
        matches.append(Asset(item["name"], number, size, digest[1], match.groupdict().get("version", ""), revision))
    if len(matches) > 1:
        raise UserError("发行版包含多个匹配文件，请在 GitHub 上手动选择。")
    return matches[0] if matches else None


def download(asset, folder, *, update=False, notify=None):
    """Publish the download only after length and GitHub's asset digest both match."""
    name = asset.digest + ".zip" if update else asset.name
    target = plain_path(folder / name)
    if target.exists():
        if target.is_file() and target.stat().st_size == asset.size and sha256(target) == asset.digest:
            return target
        raise UserError("下载目标已有不同内容，未覆盖。")
    with atomic_file(target, replace=False) as tmp:
        digest = hashlib.sha256()
        remaining = asset.size
        deadline = time.monotonic() + 1800
        report_at = 0
        with tmp.open("xb") as writer:
            try:
                with _open(asset) as response:
                    if response.status != 200:
                        raise UserError(_UNAVAILABLE)
                    while remaining:
                        if time.monotonic() > deadline:
                            raise UserError(_UNAVAILABLE)
                        chunk = response.read(min(1 << 18, remaining))
                        if not chunk:
                            break
                        digest.update(chunk)
                        writer.write(chunk)
                        remaining -= len(chunk)
                        if notify and (not remaining or time.monotonic() >= report_at):
                            done = asset.size - remaining
                            notify(Text("正在下载更新 · {0} / {1} MiB · {2}%", f"{done / 2**20:.1f}",
                                        f"{asset.size / 2**20:.1f}", done * 100 // asset.size))
                            report_at = time.monotonic() + 0.5
                    if remaining or response.read(1) or digest.hexdigest() != asset.digest:
                        raise UserError("下载文件与 GitHub 的大小或 SHA-256 不符，已取消。")
            except (OSError, http.client.HTTPException):
                raise UserError(_UNAVAILABLE) from None
    return target


def offer(current, token=""):
    item = latest("update")
    if token:
        if item is None or item.digest != token:
            raise UserError("发行文件已变化，请重新检查。")
    if item is None:
        return None, "最新正式版尚无 Windows 更新包。可稍后再试或选择本地更新包。"
    if item.revision <= current["revision"] or release.version(item.version) < release.version(current["trainer"]):
        return None, "GitHub 暂无适用的新版更新包。"
    return item, ""
