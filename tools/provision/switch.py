"""Journal the small managed file set. Never swap or walk user data directories."""

import re
import shutil
import uuid
from pathlib import Path

from lp_trainer.files import UserError, plain_path, read_json, sha256, write_json

from . import release
from .inventory import checked
from .language import Text

PENDING = "local/update-pending.json"
_GROUPS = {"local/installer", "local/runtime"}
_KIT_FILES = {release.KIT + key for key in ("kit.json", "dependencies.json", "dependencies.zip")}


def _paths(project, name):
    if name not in _GROUPS | _KIT_FILES and name != release.MANIFEST and not release.application(name):
        raise UserError("更新操作超出程序文件范围")
    return plain_path(project / release.relative(name))


def _revert(project, backup, changes, groups):
    for name in reversed(groups):
        dest, saved = _paths(project, name), _paths(backup, name)
        if saved.is_dir():
            if dest.exists():
                # Keep the rejected runtime for diagnosis; never erase an unknown directory.
                dest.rename(backup / ("rejected-" + dest.name))
            saved.rename(dest)
    for name, (old, new) in reversed(list(changes.items())):
        dest = _paths(project, name)
        actual = sha256(dest) if dest.is_file() else None
        if actual == old:
            continue
        if actual != new:
            raise UserError(Text("更新期间有文件被其他程序改动，请核对备份 {0} 中的 {1}", backup.name, name))
        if old is None:
            dest.unlink()
        else:
            saved = checked(backup, name)
            if sha256(saved) != old:
                raise UserError("备份校验失败，请保留更新目录进行恢复")
            saved.replace(dest)


def recover(project: Path):
    """Called only while holding the setup and workspace locks."""
    path = plain_path(project / PENDING)
    if not path.exists():
        return False
    if path.stat().st_size > 4 << 20:
        raise UserError("上次更新的恢复记录无效")
    journal = read_json(path)
    name = journal.get("backup")
    if not isinstance(name, str) or not re.fullmatch(r"update-backup-[a-f0-9]{12}", name):
        raise UserError("上次更新的备份目录无效")
    backup = plain_path(project / "local" / name)
    changes, groups = journal.get("files"), journal.get("groups")
    if (not isinstance(changes, dict) or release.MANIFEST not in changes
            or not isinstance(groups, list) or not set(groups) <= _GROUPS or not backup.is_dir()):
        raise UserError("上次更新的恢复记录不完整")
    for key, pair in changes.items():
        _paths(project, key)
        if (not isinstance(pair, list) or len(pair) != 2
                or any(s is not None and not re.fullmatch("[0-9a-f]{64}", str(s)) for s in pair)):
            raise UserError("恢复记录中的校验值无效")
    _revert(project, backup, changes, groups)
    path.unlink()
    return True


def check_changes(project, current, incoming, *, rebind_kit=False):
    """Check for local edits and collisions before downloading dependencies and before exit."""
    before = {k: v for k, v in current["sha256"].items() if not k.startswith(release.KIT)}
    after = {k: v for k, v in incoming["sha256"].items() if not k.startswith(release.KIT)}
    if rebind_kit:
        before.update({k: v for k, v in current["sha256"].items() if k in _KIT_FILES})
        after.update({k: v for k, v in incoming["sha256"].items() if k in _KIT_FILES})
    names = sorted(before.keys() | after.keys())
    if len(names) != len(set(n.casefold() for n in names)):
        raise UserError("更新涉及仅大小写不同的路径，已停止")
    changes = {}
    for name in names:
        dest = _paths(project, name)
        if name in before:
            if sha256(checked(project, name)) != before[name]:
                raise UserError(f"程序文件有本地改动，已停止更新 {name}")
        elif dest.exists():
            raise UserError(f"目标位置已有未受管理的文件，已停止更新 {name}")
        if before.get(name) != after.get(name):
            changes[name] = [before.get(name), after.get(name)]
    return changes


def commit(project, staged, current, incoming, groups, validate, notify, *, prepared=None):
    """Stage and hash first. Roll back on a failed write, locked EXE, or failed environment probe."""
    if not set(groups) <= _GROUPS:
        raise UserError("更新目录无效")
    rebind = current["lock"] != incoming["lock"] and "local/installer" not in groups
    changes = check_changes(project, current, incoming, rebind_kit=rebind)
    changes[release.MANIFEST] = [sha256(project / release.MANIFEST), sha256(staged / release.MANIFEST)]
    backup = project / "local" / ("update-backup-" + uuid.uuid4().hex[:12])
    backup.mkdir()
    for name, (old, new) in changes.items():
        if new is not None and sha256(checked(staged, name)) != new:
            raise UserError(f"更新文件校验失败 {name}")
        if old is not None:
            saved = backup / name
            saved.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(checked(project, name), saved)
            if sha256(saved) != old:
                raise UserError(f"原程序备份失败 {name}")
    marker = plain_path(project / PENDING)
    write_json(marker, {"backup": backup.name, "files": changes, "groups": groups}, replace=False)
    try:
        notify(f"正在替换 {len(changes)} 个程序文件并验证环境")
        for name in groups:
            saved = _paths(backup, name)
            saved.parent.mkdir(exist_ok=True, parents=True)
            _paths(project, name).rename(saved)
            # Keep an already downloaded runtime in the review area until all checks
            # and backups have finished, so preflight failures cost no second download.
            source = prepared if name == "local/runtime" and prepared is not None else _paths(staged, name)
            source.rename(_paths(project, name))
        for name, (old, new) in changes.items():
            dest = _paths(project, name)
            if old is not None and sha256(dest) != old:
                raise UserError(f"更新期间程序已被改动 {name}")
            if new is None:
                dest.unlink()
            else:
                dest.parent.mkdir(exist_ok=True, parents=True)
                if old is None:
                    _paths(staged, name).rename(dest)
                else:
                    _paths(staged, name).replace(dest)
        validate()
        marker.unlink()
    except BaseException:
        try:
            notify("更新未完成，正在还原上一版程序")
        finally:
            recover(project)
        raise
    return {"changed": len(changes), "backup": backup.name, "revision": incoming["revision"]}
