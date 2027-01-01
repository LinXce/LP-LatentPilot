"""Build a verified independent runtime, then switch it into place under an exclusive lock."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from lp_service.paths import is_suite, workspace
from lp_trainer import __version__
from lp_trainer.files import (
    UserError,
    exclusive_lock,
    fingerprint,
    lock_held,
    plain_path,
    read_json,
    sha256,
    write_json,
)
from lp_trainer.pins import MANAGED, managed, pins, runtime_busy

from . import bundle
from .language import Text
from .inventory import (
    PTH,
    RUNTIME_PATH,
    checked,
    copy_files,
    platform_check,
    python_index,
    validate_index,
    verify_files,
    wheel_index,
)

CONTENTS = "lp-content.json"
SITE = "Lib/site-packages"


def available(project):
    kit = project / "local/installer"
    sources = []
    if (kit / bundle.MANIFEST).is_file():
        if (kit / bundle.ARCHIVE).is_file():
            sources.append("offline")
    elif (project / "LP-Trainer/.venv/Lib/site-packages").is_dir():
        sources.append("local")
    return [*sources, "online"]


def runtime(project):
    target = plain_path(project / "local/runtime")
    if managed(target):
        return target / "python.exe"
    return plain_path(project / "LP-Trainer/.venv/Scripts/python.exe")


def child(python, module, *args, request=None, timeout=120):
    """No shell, no inherited package paths and no automatic model access."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1"}
    proc = subprocess.run(
        [plain_path(python), "-I", "-B", "-X", "utf8", "-m", module, *args],
        input=json.dumps(request, ensure_ascii=False) if request is not None else "",
        capture_output=True, timeout=timeout, encoding="utf8", errors="replace",
        cwd=python.parent, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        result = json.loads(proc.stdout)
    except (ValueError, RecursionError):
        result = None
    if proc.returncode or not isinstance(result, dict):
        raise UserError("无法启动独立环境，请核对 Windows 运行库、可用内存和依赖完整性")
    if result.get("error"):
        raise UserError(result["error"])
    return result


@contextmanager
def maintenance(project, *, home=None):
    """Exclude a launch, repair or service write in the same workspace."""
    if not is_suite(project):
        raise UserError("启动器、LP-Trainer 与 LP-Canvas 应在同一项目目录中")
    local = plain_path(project / "local")
    local.mkdir(exist_ok=True)
    with exclusive_lock(local / "setup.lock"), ExitStack() as stack:
        if runtime_busy(project):
            raise UserError("独立环境仍在使用，暂不能安装或修复。请先正常退出训练与服务。")
        selected = home or workspace(project)
        if selected.is_dir():
            for name in ("launcher.lock", "service.lock"):
                if lock_held(selected / name):
                    raise UserError("服务或训练仍在运行。请先正常退出桌面端，确认服务结束后重试。")
                stack.enter_context(exclusive_lock(selected / name))
        yield


def verify_runtime(folder, notify=None):
    """Explicit integrity check. Never scan the installation on an ordinary launch."""
    record = managed(folder)
    if not record:
        raise UserError("此目录不是独立安装的运行环境")
    file = checked(folder, CONTENTS)
    if file.stat().st_size > 40 << 20 or sha256(file) != record.get("content"):
        raise UserError("运行环境文件清单已改变，请重新安装")
    rows = read_json(file)

    def progress(done, total):
        notify(Text("核验已安装文件 {0} / {1}", f"{done:,}", f"{total:,}"))

    size = verify_files(folder, rows, progress if notify else None)
    return {"checked": len(rows), "bytes": size}


def _write_index(stage, boot, wheels, lock, source, engine=__version__):
    rows = {**boot, **{SITE + "/" + name: row for name, row in wheels.items()}}
    file = stage / PTH
    file.write_text(RUNTIME_PATH, encoding="ascii", newline="\n")
    rows[PTH] = [file.stat().st_size, sha256(file)]
    validate_index(rows)
    index = stage / CONTENTS
    write_json(index, rows, replace=False)
    write_json(stage / MANAGED, {"product": "LP-LatentPilot", "format": 1, "engine": engine,
                                 "lock": fingerprint(lock), "content": sha256(index), "source": source},
               replace=False)


def _populate(project, stage, source, notify, *, archive=None, cache=None, engine=__version__, use_mirrors=True):
    receipt = {}
    trainer = project / "LP-Trainer"
    lock = pins(trainer)
    kit = plain_path(project / "local/installer")
    notify("核对 Python 与依赖清单")
    if source == "offline" or (kit / bundle.MANIFEST).exists():
        boot, wheels = bundle.indexes(kit, lock, offline=source == "offline")
        base = kit / "python"
    else:
        base = plain_path(Path(sys.base_prefix))
        boot = python_index(base)
        wheels = {}
    verify_bytes = validate_index(boot, limit=256 << 20)
    if source == "local":
        site = plain_path(trainer / ".venv" / SITE)
        wheels = wheel_index(site, lock)
    required = verify_bytes + (validate_index(wheels) if wheels else 9 << 30) + (256 << 20)
    if shutil.disk_usage(stage).free < required:
        raise UserError(f"项目盘剩余空间不足，安装至少需要 {required / 2**30:.1f} GiB")
    notify("安装独立 Python 3.12")
    copy_files(base, stage, boot)
    if source == "archive":
        wheels = bundle.reuse_archive(archive, stage / SITE, lock, notify)
    elif source == "offline":
        bundle.unpack(kit, stage / SITE, wheels, notify)
    elif source == "local":
        notify("从开发环境复制并校验固定依赖")
        copy_files(site, stage / SITE, wheels)
    elif source == "online":
        from .online import download

        with tempfile.TemporaryDirectory(dir=stage.parent, prefix="wheels-") as scratch:
            site = download(lock, Path(scratch), notify, cache=cache, use_mirrors=use_mirrors,
                            manifest=project / "tools/provision/windows-wheels.json", receipt=receipt)
            if site != Path(scratch) / "packages":
                raise UserError("无法核验安装临时目录")
            wheels = wheel_index(site, lock)
            validate_index(wheels)
            notify("校验下载的固定依赖")
            copy_files(site, stage / SITE, wheels, from_scratch=True)
    else:
        raise UserError("未知安装来源")
    _write_index(stage, boot, wheels, lock, source, engine)
    notify("在独立进程中验证训练与服务组件")
    result = child(stage / "python.exe", "lp_service.environment", "--verify", timeout=240)
    if (not result.get("ok") or result.get("engine_version") != engine
            or not (result.get("lock") or {}).get("managed")):
        raise UserError("试运行环境与当前源码不匹配，保留原安装")
    return receipt


def _switch(stage, target):
    # Never delete an existing installation. Recover the original name even if
    # moving a DLL fails due to a running external interpreter or a file lock.
    backup = None
    if target.exists():
        if not managed(target):
            raise UserError("local/runtime 中有其他文件，未覆盖")
        backup = target.with_name("runtime-backup-" + uuid.uuid4().hex[:12])
        target.rename(backup)
    try:
        stage.rename(target)
    except OSError:
        if backup:
            backup.rename(target)
        raise
    return backup


def install(project, source, notify=print, *, archive=None, cache=None, engine=__version__, use_mirrors=True):
    project = plain_path(project)
    platform_check()
    if source not in available(project) and not (source == "archive" and archive):
        raise UserError("缺少所选安装来源。请核对安装包，或手动选择其他来源。")
    local = project / "local"
    target = plain_path(local / "runtime")
    with maintenance(project):
        if target.exists() and not managed(target):
            raise UserError("local/runtime 中有其他文件，未覆盖")
        if Path(sys.executable).is_relative_to(target):
            raise UserError("不能用正在运行的环境替换自身，请使用原安装包的启动器")
        if source == "online":
            cache = plain_path(cache or local / "setup-downloads")
        with tempfile.TemporaryDirectory(dir=local, prefix="setup-") as work:
            stage = plain_path(Path(work))
            if stage.parent != local:
                raise UserError("无法核验安装临时目录")
            receipt = _populate(project, stage, source, notify, archive=archive, cache=cache, engine=engine,
                                use_mirrors=use_mirrors)
            notify("切换至已校验的运行环境")
            backup = _switch(stage, target)
        if source == "online":
            from .online import clear_downloads

            clear_downloads(cache, receipt, notify)
        return {"engine": engine, "source": source, "previous": backup.name if backup else None}
