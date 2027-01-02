"""Install into a clean folder or upgrade a managed ZIP/EXE installation under its own locks."""

import shutil
import sys
import tempfile
from pathlib import Path

from lp_trainer.files import UserError, empty_directory, plain_path, read_json, sha256, write_json
from lp_trainer.pins import managed

from . import install, language, release, switch
from .inventory import checked, platform_check, relative


def location(path):
    path = Path(path)
    if (not path.is_absolute() or path.parent == path or path.drive.startswith("\\\\")
            or ".." in path.parts or path.name.strip() != path.name):
        raise UserError("请选择本地磁盘上的独立安装目录，不要使用盘符根目录或网络路径")
    path = plain_path(path)
    if path.exists() and not path.is_dir():
        raise UserError("安装位置必须是目录")
    return path


def _require_installation(path):
    if (not (path / release.MANIFEST).is_file() or any((path / leaf).exists() for leaf in (
            ".git", "tools/maintain.py", "tools/source.py", "LP-Canvas/src", "LP-Trainer/.venv"))):
        raise UserError("请选择空目录或已有的 LP-LatentPilot 安装目录。不会覆盖源码、工作区或其他文件。")


def inspect(path):
    path = location(path)
    if not path.exists() or empty_directory(path):
        return None
    _require_installation(path)
    if (path / switch.PENDING).exists():
        raise UserError("上次更新未完成，请先恢复原程序")
    return release.read(path)


def _copy(source, stage, info, *, kit):
    for name in info["sha256"]:
        if kit or not name.startswith(release.KIT):
            target = stage / relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checked(source, name), target)
    release.verify(stage, info, installer=kit)


def fresh(source, target, notify):
    """Only the new application is moved into place. The dependency wizard can be resumed."""
    platform_check()
    target = location(target)
    if inspect(target) is not None:
        raise UserError("目录已安装，请选择更新")
    info = release.read(source)
    if release.KIT + "python/python.exe" not in info["sha256"] or info.get("offline"):
        raise UserError("需要完整的轻量安装器")
    target.parent.mkdir(parents=True, exist_ok=True)
    notify("正在安装程序与独立 Python，尚未下载训练依赖")
    with tempfile.TemporaryDirectory(prefix="lp-setup-", dir=target.parent) as tmp:
        stage = plain_path(Path(tmp) / "app")
        _copy(source, stage, info, kit=True)
        write_json(stage / release.MANIFEST, info, replace=False)
        (stage / "local/setup-pending").touch(exist_ok=False)
        language.remember(stage)
        if target.exists():
            if not empty_directory(target):
                raise UserError("目录已有内容，未覆盖")
            # Preserve ACLs and identity of an empty folder explicitly selected by the user.
            added = []
            try:
                for item in stage.iterdir():
                    item.rename(target / item.name)
                    added.append(item.name)
            except OSError:
                for name in reversed(added):
                    (target / name).rename(stage / name)
                raise
        else:
            stage.rename(target)
    return {"revision": info["revision"], "installed": True}


def restore(target):
    target = location(target)
    _require_installation(target)
    if not (target / switch.PENDING).is_file():
        raise UserError("找不到未完成的安装记录")
    with install.maintenance(target):
        _require_installation(target)
        return switch.recover(target)


def _validate(target, info, has_runtime):
    release.verify(target, info, installer=False)
    if release.identity(release.read(target)) != release.identity(info):
        raise UserError("更新后的程序清单与目标版本不匹配")
    if has_runtime:
        result = install.child(target / "local/runtime/python.exe", "lp_service.environment", "--verify", timeout=240)
        if (not result.get("ok") or result.get("engine_version") != info["trainer"]
                or not (result.get("lock") or {}).get("managed")):
            raise UserError("新版本与运行环境不匹配")


def _upgrade(target, source, current, incoming, notify, *, online=False, archive=None, prepared=None,
             use_mirrors=True):
    """Use the existing interpreter for in-app updates. Swap a new runtime only after verification."""
    if not release.compare(current, incoming):
        return {"current": True, "revision": current["revision"]}
    replacing = current["lock"] != incoming["lock"]
    runtime = plain_path(target / "local/runtime")
    installed = bool(managed(runtime))
    if runtime.exists() and not installed:
        raise UserError("local/runtime 含有未识别的文件，未覆盖")
    if replacing and prepared is not None:
        record = managed(prepared)
        if not installed or not record or record["lock"] != incoming["lock"]:
            raise UserError("新版训练环境尚未准备好")
        install.verify_runtime(prepared, notify)
    elif replacing:
        if (release.KIT + "python/python.exe" not in incoming["sha256"]
                or Path(sys.executable).is_relative_to(target)):
            raise UserError("训练依赖有变化，请双击新版轻量安装 EXE 更新")
        if installed and not (online or archive):
            raise UserError("此版本需要更换训练依赖，请确认联网或提供配套离线包")
        if installed:
            switch.check_changes(target, current, incoming)
    elif installed and managed(runtime)["lock"] != incoming["lock"]:
        raise UserError("独立运行环境与原安装不一致，请先使用安装向导修复")
    notify("核验现有安装与更新文件")
    with tempfile.TemporaryDirectory(prefix="lp-update-", dir=target / "local") as tmp:
        staged = plain_path(Path(tmp))
        _copy(source, staged, incoming, kit=replacing and prepared is None)
        updated = dict(incoming)
        groups = []
        if replacing and prepared is not None:
            # The running updater uses local/installer/python. Retain that verified
            # CPython and rebind its kit to the new lock, archiving stale offline data.
            kit_name = release.KIT + "kit.json"
            kit = read_json(checked(target, kit_name))
            kit = {k: kit[k] for k in ("format", "target", "python")}
            kit["lock"] = incoming["lock"]
            (staged / release.KIT).mkdir(parents=True)
            write_json(staged / kit_name, kit, replace=False)
            updated["offline"] = False
            updated["sha256"] = {**incoming["sha256"], kit_name: sha256(staged / kit_name),
                                 **{k: v for k, v in current["sha256"].items()
                                    if k.startswith(release.KIT + "python/")}}
            groups.append("local/runtime")
        elif replacing:
            groups.append("local/installer")
            if installed:
                install.install(staged, "archive" if archive else "online", notify, archive=archive,
                                cache=target / "local/setup-downloads", engine=incoming["trainer"],
                                use_mirrors=use_mirrors)
                groups.append("local/runtime")
        else:
            # Keep the old bootstrap (including any original full offline ZIP) and runtime in place.
            updated["offline"] = current["offline"]
            updated["sha256"] = {**{k: v for k, v in incoming["sha256"].items() if not k.startswith(release.KIT)},
                                 **{k: v for k, v in current["sha256"].items() if k.startswith(release.KIT)}}
        write_json(staged / release.MANIFEST, updated, replace=False)
        result = switch.commit(target, staged, current, updated, groups,
                               lambda: _validate(target, updated, installed), notify, prepared=prepared)
    return {**result, "reused": installed and not replacing}


def from_installer(source, target, notify, *, online=False, archive=None, use_mirrors=True):
    platform_check()
    target = location(target)
    incoming = release.read(source)
    if target.is_relative_to(source) or (source.parent.name.startswith("LP-Install-")
                                         and target.is_relative_to(source.parent)):
        raise UserError("不能将应用安装到临时解包目录，请重新选择")
    if inspect(target) is not None:
        with install.maintenance(target):
            current = inspect(target)
            release.compare(current, incoming)
            if not plain_path(target / release.KIT).exists() and current["lock"] == incoming["lock"]:
                current = _restore_bootstrap(source, target, current, incoming, notify)
            result = _upgrade(target, source, current, incoming, notify, online=online, archive=archive,
                              use_mirrors=use_mirrors)
    else:
        result = fresh(source, target, notify)
    if (online or archive) and not managed(target / "local/runtime"):
        result["runtime"] = install.install(target, "archive" if archive else "online", notify, archive=archive,
                                            use_mirrors=use_mirrors)
    return result


def _restore_bootstrap(source, target, current, incoming, notify):
    """Restore a fully removed installer directory from the matching light EXE, never merge it."""
    notify("正在找回独立安装组件")
    release.verify(target, current, installer=False)
    entries = {k: v for k, v in incoming["sha256"].items() if k.startswith(release.KIT)}
    if release.KIT + "python/python.exe" not in entries:
        raise UserError("缺少用于恢复的安装组件")
    with tempfile.TemporaryDirectory(dir=target / "local", prefix="kit-") as tmp:
        stage = plain_path(Path(tmp))
        _copy(source, stage, {"sha256": entries}, kit=True)
        updated = {**current, "offline": False}
        updated["sha256"] = {**{k: v for k, v in current["sha256"].items()
                                if not k.startswith(release.KIT)}, **entries}
        dest = plain_path(target / release.KIT)
        (stage / release.KIT).rename(dest)
        try:
            write_json(target / release.MANIFEST, updated)
        except OSError:
            dest.rename(stage / release.KIT)
            raise
    return updated


def apply_staged(project, app, incoming, prepared, notify):
    with install.maintenance(project):
        return _upgrade(project, app, inspect(project), incoming, notify, prepared=prepared)
