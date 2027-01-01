"""Actions shared by Windows first-run setup and its non-interactive CLI."""

import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from lp_service.devices import Monitor
from lp_service.paths import choose_workspace, local_directory, workspace
from lp_trainer import __version__
from lp_trainer.files import UserError, exclusive_lock, lock_held, plain_path, write_json
from lp_trainer.pins import pins, runtime_busy

from . import online
from .install import available, child, maintenance, runtime, verify_runtime


def webview():
    if sys.platform != "win32":
        return None
    import winreg

    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\EdgeUpdate\Clients",
                                    0, winreg.KEY_READ | view) as clients:
                    for i in range(winreg.QueryInfoKey(clients)[0]):
                        try:
                            with winreg.OpenKey(clients, winreg.EnumKey(clients, i)) as item:
                                name = winreg.QueryValueEx(item, "name")[0]
                                version = winreg.QueryValueEx(item, "pv")[0]
                                if ("webview2" in str(name).lower() and re.fullmatch(r"\d+(\.\d+){1,4}", str(version))
                                        and str(version) != "0.0.0.0"):
                                    return str(version)
                        except OSError:
                            continue
            except OSError:
                pass
    return None


def inspect(project, *, cuda=False):
    """Probe once. Do not expose computer name, paths, exception details, or user data."""
    result = {"engine": __version__, "system": sys.platform, "python": platform.python_version(),
              "webview": webview(), "canvas": (project / "LP-Canvas/dist/index.html").is_file(),
              "sources": available(project), "space_gib": int(shutil.disk_usage(project).free / 2**30)}
    try:
        rows = online.packages(pins(project / "LP-Trainer"), project / "tools/provision/windows-wheels.json")
        result["download"] = online.estimate(rows, project / "local/setup-downloads")
    except (OSError, ValueError):
        # A broken online cache or lock must not disable an independent offline repair.
        result["sources"].remove("online")
    monitor = Monitor()
    try:
        host = monitor.sample()
        result["ram_mib"] = (host["memory"] or {}).get("total", 0) >> 20
        result["gpus"] = [
            {"name": card.get("name", "NVIDIA"), "memory_mib": card.get("memory", {}).get("total", 0) >> 20}
            for card in host["gpus"]
        ]
    finally:
        monitor.close()
    try:
        current = workspace(project)
        result["storage"] = "project" if current == project / "user" else "custom"
        result["busy"] = runtime_busy(project) or any(
            lock_held(current / name) for name in ("service.lock", "launcher.lock"))
    except (OSError, ValueError):
        result["storage"], result["busy"] = "missing", None
    try:
        py = runtime(project)
        if not py.is_file():
            result["state"] = "missing"
        else:
            if cuda:
                with maintenance(project):
                    env = child(py, "lp_service.environment", "--cuda")
            else:
                env = child(py, "lp_service.environment")
            lock = env.get("lock") or {}
            ready = (env.get("ok") and all(env.get("service", {}).values())
                     and not (lock.get("managed") and (lock.get("differences") or lock.get("lock_changed"))))
            result.update(state="ready" if ready else "attention", environment=env)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        if cuda:
            raise UserError("无法单独验证 CUDA。请先退出服务，确认环境与工作区可用。") from None
        result["state"] = "broken"
    return result


def audit(project, *, cuda=False, files=False, notify=None):
    result = inspect(project, cuda=cuda)
    if files:
        with maintenance(project):
            result["files"] = verify_runtime(plain_path(project / "local/runtime"), notify)
    return result


def export_report(path, result):
    if path.suffix.lower() != ".json" or not path.is_absolute():
        raise UserError("请选择诊断报告的 JSON 文件名")
    write_json(plain_path(path), result, replace=False)


def storage(project, directory):
    local = plain_path(project / "local")
    local.mkdir(exist_ok=True)
    with exclusive_lock(local / "setup.lock"):
        target = local_directory(Path(directory))
        if runtime_busy(project) or any(lock_held(target / name) for name in ("service.lock", "launcher.lock")):
            raise UserError("原服务尚未退出，暂不能重新定位存储目录")
        return choose_workspace(project, target)


def models(project, directory, encoder="", selected=None):
    action = "scan" if selected is None else "register"
    body = {"directory": str(directory), "encoder": str(encoder)}
    if selected is not None:
        body["selected"] = selected
    return child(runtime(project), "lp_service.onboarding", action, request=body)
