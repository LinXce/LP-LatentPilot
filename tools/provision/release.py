"""Shared application file boundary for the builder and the Windows updater."""

import json
import re
from pathlib import Path

from lp_trainer.files import UserError, fingerprint, plain_path, sha256
from lp_trainer.pins import LOCKS, pins

from .inventory import reader, relative

PRODUCT = "LP-LatentPilot"
LAUNCHER = PRODUCT + ".exe"
MANIFEST = "suite.json"
KIT = "local/installer/"
REVISION = 3  # Monotonically increasing package revision, independent of API versions.
CARRY = {
    "lp-agent.cmd", "tools/setup.py", "tools/app_update.py", "docs/Windows安装.md",
    "tools/provision/windows-wheels.json",
    "LP-Canvas/Start-Canvas.ps1", "LP-Canvas/THIRD_PARTY.md", "LP-Canvas/docs/用户节点手册.md",
    "LP-Trainer/pyproject.toml", "LP-Trainer/THIRD_PARTY.md", "LP-Trainer/requirements-mcp.txt",
    "LP-Trainer/tools/serve_mcp.py", "LP-Trainer/docs/19-Agent接入.md", "LP-Trainer/docs/20-Slider-LoRA.md",
    "LP-Trainer/examples/config.loha.toml", "LP-Trainer/examples/config.boft.toml",
    "LP-Trainer/tools/compare_runs.py", "LP-Trainer/README.md", "LP-Trainer/CHANGELOG.md",
    "LP-Canvas/README.md", "LP-Canvas/CHANGELOG.md",
    *("LP-Trainer/requirements-" + key + ".txt" for key in LOCKS),
}
_REQUIRED = {"tools/setup.py", "LP-Trainer/pyproject.toml", "LP-Canvas/dist/index.html",
             "LP-Canvas/dist/monitor.html", LAUNCHER,
             *("LP-Trainer/requirements-" + key + ".txt" for key in LOCKS)}
_UPDATER = {"tools/app_update.py", "tools/provision/windows-wheels.json",
            "tools/provision/updates.py", "tools/provision/update_zip.py", "tools/provision/deploy.py",
            "tools/provision/switch.py", "tools/provision/release.py"}
IDENTITY = ("product", "trainer", "canvas", "revision", "lock")


def include(name):
    return (name in CARRY
            or name.startswith(("LP-Canvas/docs/", "LP-Trainer/docs/", "LP-Trainer/experiments/"))
            and name.count("/") == 2 and name.endswith(".md")
            or name.startswith(("LP-Trainer/licenses/", "tools/launcher/licenses/")) and name.endswith(".txt")
            or name.startswith("tools/provision/") and name.endswith(".py")
            or name.startswith(("LP-Trainer/src/lp_service/", "LP-Trainer/src/lp_trainer/"))
            and name.endswith((".py", ".json")))


def application(name):
    return (include(name) or name in {LAUNCHER, "README.md", "LP-Canvas/dist/index.html",
            "LP-Canvas/dist/monitor.html", "LP-Canvas/dist/mark.svg", "LP-Canvas/dist/inspector-idle.png"}
            or bool(re.fullmatch(r"LP-Canvas/dist/assets/[\w.-]+\.js", name)))


def identity(info):
    if (not isinstance(info, dict) or info.get("product") != PRODUCT
            or type(info.get("revision")) is not int or not 0 <= info["revision"] < 2**31
            or any(not re.fullmatch(r"\d{1,5}\.\d{1,5}\.\d{1,5}(?:[.-]dev\.?\d{1,6})?", str(info.get(k)))
                   for k in ("trainer", "canvas"))
            or not re.fullmatch("[a-f0-9]{64}", str(info.get("lock")))):
        raise UserError("不是可识别的 LP-LatentPilot Windows 版本清单")
    return {k: info[k] for k in IDENTITY}


def version(label):
    nums = list(map(int, re.findall(r"\d+", label)))
    return (*nums[:3], nums[3] if len(nums) == 4 else 10**6)


def compare(current, new):
    identity(current)
    identity(new)
    if (new["revision"] < current["revision"]
            or any(version(new[k]) < version(current[k]) for k in ("trainer", "canvas"))):
        raise UserError("所选包比安装版本旧，已阻止降级")
    if new["revision"] == current["revision"] and identity(current) != identity(new):
        raise UserError("安装包修订号冲突，请使用更新的修订版")
    return new["revision"] > current["revision"]


def describe(info):
    from .language import Text

    return Text("引擎 {0}    ·    画布 {1}    ·    安装版 r{2}", info["trainer"], info["canvas"], info["revision"])


def manifest(info, *, kit=False):
    identity(info)
    records = info.get("sha256")
    required = _REQUIRED | _UPDATER if info["revision"] else _REQUIRED
    if not isinstance(records, dict) or not required <= records.keys() or len(records) > 15000:
        raise UserError("应用文件清单缺失或超出范围")
    known = set()
    for name, digest in records.items():
        relative(name)
        installer = name.startswith(KIT + "python/") or name in {
            KIT + "kit.json", KIT + "dependencies.zip", KIT + "dependencies.json"}
        if ((not application(name) and not (kit and installer)) or name.casefold() in known
                or not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest)):
            raise UserError(f"应用清单中存在范围外的文件或重名项 {name}")
        known.add(name.casefold())
    return info


def read(project: Path):
    path = plain_path(project / MANIFEST)
    if not path.is_file() or path.stat().st_size > 4 << 20:
        raise UserError("请选择已安装的 LP-LatentPilot 目录。源码或用户数据目录不能直接覆盖。")
    info = json.loads(path.read_bytes())
    if not isinstance(info, dict):
        raise UserError("应用清单损坏")
    lock = fingerprint(pins(project / "LP-Trainer"))
    # Legacy 0.5.0 ZIPs shipped without a package revision or dependency fingerprint.
    info.setdefault("revision", 0)
    info.setdefault("lock", lock)
    if info["lock"] != lock:
        raise UserError("已安装的固定依赖文件有改动，请先还原")
    return manifest(info, kit=True)


def verify(project, info, *, installer=True):
    source = reader(project)
    for name, expected in info["sha256"].items():
        if (installer or not name.startswith(KIT)) and sha256(source(name)) != expected:
            raise UserError(f"文件校验失败，未覆盖已有内容 {name}")
