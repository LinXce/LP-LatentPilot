"""One local layout for the desktop, server, Agent and its isolated workers."""

import re
import sys
import uuid
from pathlib import Path

from lp_trainer.files import UserError, empty_directory, lock_held, plain_path, read_json, write_json

_MARKER = ".latentpilot-home.json"


def is_suite(folder: Path) -> bool:
    return (folder / "LP-Trainer" / "pyproject.toml").is_file() and (folder / "LP-Canvas").is_dir()


def installation_kind(project: Path | None) -> str:
    """A display hint only. Never expose local paths or execute Git on a session request."""
    if project is not None:
        if (project / "tools/source.py").is_file():
            return "git" if (project / ".git").exists() else "source"
        if (project / "suite.json").is_file():
            return "windows"
        if (project / "local/runtime/lp-runtime.json").is_file() and sys.platform == "linux":
            return "linux"
    return "unknown"


def installation_language(project: Path | None) -> str | None:
    """Optional bootstrap preference. Ignore missing, invalid and unrelated local files."""
    if project is None:
        return None
    try:
        path = plain_path(project / "local/setup-language.json")
        if path.is_file() and path.stat().st_size <= 128:
            info = read_json(path)
            if set(info) == {"locale"} and info["locale"] in ("en", "zh-CN"):
                return info["locale"]
    except (ValueError, OSError):
        pass
    return None


def canvas_english(folder: Path) -> bool:
    """The first-run preference belongs only to this suite's bundled canvas."""
    project = folder.parent.parent
    return (folder == project / "LP-Canvas/dist" and is_suite(project)
            and installation_language(project) == "en")


def suite_root() -> Path | None:
    # Editable source, a wheel in the suite venv, or the isolated MCP bridge.
    # Never infer a workspace from the shell's current working directory.
    for origin in (Path(__file__), Path(sys.executable)):
        for parent in origin.absolute().parents:
            if parent == parent.parent / "LP-Trainer" and is_suite(parent.parent):
                return parent.parent
    return None


def local_directory(folder: Path) -> Path:
    if (not folder.is_absolute() or folder == folder.parent or folder.drive.startswith("\\\\")
            or ".." in folder.parts or not folder.is_dir()):
        raise UserError("请选择已存在的独立本地目录")
    return plain_path(folder)


def workspace(project: Path) -> Path:
    """An unplugged volume or a replacement at the same path is never a new home."""
    file = plain_path(project / "local" / "workspace.json")
    if not file.exists():
        return project / "user"
    try:
        choice = read_json(file)
        key = choice.get("id")
        if (choice.get("format") == 1 and isinstance(key, str) and re.fullmatch("[a-f0-9]{32}", key)
                and isinstance(choice.get("home"), str)):
            folder = local_directory(Path(choice["home"]))
            if read_json(plain_path(folder / _MARKER)) == {"format": 1, "id": key}:
                return folder
    except (OSError, ValueError):
        pass
    raise UserError("自定义存储目录不可用或标识不符。请接回原目录，或在安装向导中重新定位。")


def choose_workspace(project: Path, folder: Path) -> Path:
    """Called by setup under its exclusive lock. Never move or merge user files."""
    project, folder = plain_path(project), local_directory(folder)
    if not is_suite(project):
        raise UserError("找不到完整的 LP-LatentPilot 项目")
    if data_root(folder) != folder or folder.is_relative_to(project):
        raise UserError("请选择项目外的独立目录，避免与其他项目的工作区重叠")
    file = plain_path(project / "local" / "workspace.json")
    if file.exists():
        try:
            current = workspace(project)
        except UserError:
            # Only the original marker may repair a broken reference.
            try:
                choice = read_json(file)
                key = choice.get("id")
                original = read_json(plain_path(folder / _MARKER))
            except (ValueError, OSError):
                raise UserError("未找到有效的工作区标识，请选择原存储目录") from None
            if (choice.get("format") != 1 or not isinstance(key, str)
                    or not re.fullmatch("[a-f0-9]{32}", key)
                    or original != {"format": 1, "id": key}):
                raise UserError("请选择含原存储标识的目录，不能改绑到其他工作区") from None
            write_json(file, {"format": 1, "id": key, "home": str(folder)})
            return folder
        if current != folder:
            raise UserError("已配置存储目录，安装向导不会迁移或切换已有工作区")
        return current
    if any((project / d).exists() for d in ("user", "cache", "workflows", "output")):
        raise UserError("项目已经使用默认存储，安装向导不会迁移或隐藏已有数据")
    if not empty_directory(folder):
        raise UserError("请在项目外选择专用的空目录")
    key = uuid.uuid4().hex
    file.parent.mkdir(exist_ok=True)
    marker = plain_path(folder / _MARKER)
    write_json(marker, {"format": 1, "id": key}, replace=False)
    try:
        write_json(file, {"format": 1, "id": key, "home": str(folder)}, replace=False)
    except OSError:
        if read_json(marker) == {"format": 1, "id": key}:
            marker.unlink()
        raise
    return folder


def default_home() -> Path:
    project = suite_root()
    return workspace(project) if project else Path.home() / ".lp-trainer"


def check_ready():
    project = suite_root()
    if project and lock_held(project / "local/setup.lock"):
        raise UserError("项目正在安装或修复。请完成设置后再启动服务。")


def data_root(home: Path) -> Path:
    """Custom --home directories keep their private output, cache and workflows."""
    return home.parent if home == home.parent / "user" and is_suite(home.parent) else home
