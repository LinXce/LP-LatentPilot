"""Keep one active directory for the desktop, standalone Agent and file watcher."""

import secrets
import threading
import time
from pathlib import Path

from lp_trainer.files import UserError, plain_path

from . import workflow_files as files
from .errors import require
from .paths import data_root, is_suite
from .resources import safe_root

_TABLE = """CREATE TABLE IF NOT EXISTS workflow_location (
    id INTEGER PRIMARY KEY CHECK (id = 1), directory TEXT NOT NULL, relative TEXT, generation INTEGER NOT NULL
)"""
_STALE = "工作流目录已在其他窗口更改，请刷新后重试"
_OFFLINE = "工作流目录不可用，请在「设置 → 存储空间」检查目录。已有索引已保留"


def default_folder(home, canvas=None):
    # A custom --home remains an isolated workspace, including CLI/test instances.
    # Resolve the installed desktop or editable checkout, never the process cwd.
    if home == Path.home() / ".lp-trainer":
        candidates = [Path(__file__).absolute().parents[3]]
        if canvas and canvas.parent.name == "LP-Canvas":
            candidates.insert(0, canvas.parent.parent)
        for suite in candidates:
            if is_suite(suite):
                return suite / "workflows"
    return data_root(home) / "workflows"


def load(db, fallback):
    # Agents may encounter a pre-upgrade library before the first desktop launch.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='workflow_location'").fetchone():
        return fallback, 0
    row = db.execute("SELECT directory,generation FROM workflow_location WHERE id=1").fetchone()
    if not row:
        return fallback, 0
    path = Path(row["directory"])
    require(path.is_absolute() and path.parent != path, "工作流目录配置无效")
    return path, row["generation"]


def _select(db, default, path):
    base = default.parent
    relative = path.relative_to(base).as_posix() if path.is_relative_to(base) else None
    db.execute("""INSERT INTO workflow_location VALUES(1,?,?,1)
                  ON CONFLICT(id) DO UPDATE SET directory=excluded.directory,
                    relative=excluded.relative,generation=generation+1""", (str(path), relative))
    return load(db, default)


def _verify_files(db, folder):
    for key, digest in db.execute("SELECT file_path,file_hash FROM library "
                                  "WHERE kind='workflow' AND file_path IS NOT NULL"):
        files.checked(files.resolve(folder, key), digest)


def prepare(db, home, default):
    db.execute(_TABLE)
    legacy = home / "workflows"
    current, generation = load(db, legacy)
    if not generation:
        # First upgrade. Finish the old SQLite-to-JSON migration before changing directories.
        current = legacy if legacy.exists() or legacy.is_symlink() else default
        plain_path(current).mkdir(exist_ok=True)
        return (*_select(db, default, current), current != default)
    relative = db.execute("SELECT relative FROM workflow_location WHERE id=1").fetchone()[0]
    if relative and ".." not in Path(relative).parts and not Path(relative).anchor:
        moved = default.parent / relative
        # A move or copy of the project may leave the old installation present.
        # Only adopt a verified copy. A partial copy must not empty the index.
        if moved != current and available(moved):
            try:
                _verify_files(db, moved)
            except (OSError, ValueError):
                pass
            else:
                current, generation = _select(db, default, moved)
    # Generation 1 may be an interrupted first upgrade. Do not override a user's
    # later explicit decision to use the legacy directory.
    return current, generation, generation == 1 and current == legacy and current != default


def available(folder):
    try:
        return plain_path(folder).is_dir()
    except (OSError, UserError):
        return False


def verify(db, index):
    require(load(db, index.store.home / "workflows") == (index.root, index.generation),
            _STALE, code="conflict", status=409)
    require(available(index.root), _OFFLINE, code="directory", status=409)


def _destination(index, path):
    home = index.store.home
    dest = plain_path(path)
    require(dest.is_absolute() and dest != dest.parent, "请选择工作流专用文件夹")
    require(not dest.is_relative_to(index.root) and not index.root.is_relative_to(dest),
            "新旧工作流目录不能相同或相互包含")
    require(dest == index.default or not (dest.is_relative_to(index.default) or index.default.is_relative_to(dest)),
            "新目录不能与默认工作流目录相互包含，否则无法恢复默认位置")
    require(not home.is_relative_to(dest) and not dest.is_relative_to(data_root(home) / "cache") and not any(
        dest.is_relative_to(home / part)
        for part in ("backups", "drafts", "jobs", "agent-history", "desktop-webview")
    ), "请勿将服务数据、缓存、备份或草稿目录作为工作流目录")
    if index.canvas:
        require(not dest.is_relative_to(index.canvas), "工作流不能保存在前端公开目录中")
    return dest


def _copy(source, dest, backup):
    # Pre-check every collision before copying. Identical files are reusable after
    # a crash or when a user has already carried the project to another drive.
    before = dict(files.directory(source))
    for key in before:
        target = files.resolve(dest, key)
        if target.exists():
            require(files.read_bytes(target) == files.read_bytes(files.resolve(source, key)),
                    f"目标已有不同内容的同名文件「{key}」，请先整理文件或选择其他目录",
                    status=409, code="duplicate")
    copied = {}
    for key in before:
        data = files.read_bytes(files.resolve(source, key))
        target = files.resolve(dest, key)
        archive = files.resolve(backup, key)
        files.write(archive, data)
        if not target.exists():
            files.write(target, data)
        digest = files.checksum(data)
        files.checked(archive, digest)
        files.checked(target, digest)
        copied[key] = digest
    require(before == dict(files.directory(source)), "原目录正在变更，已保留原件，请重试", status=409)
    return copied


def change(index, path, generation):
    source = index.root
    backup = index.store.home / "backups" / f"workflow-location-{time.time_ns()}"
    kept = 0
    with index._lock, index.store.connection(True) as db:
        require(not index.store.closing, "服务正在退出", status=409)
        require(generation == index.generation and load(db, source) == (source, generation),
                _STALE, code="conflict", status=409)
        dest = _destination(index, path)
        if dest == index.default:
            dest.mkdir(exist_ok=True)
        safe_root(dest)
        if available(source):
            copied = _copy(source, dest, backup)
        else:
            # Recover a moved/unplugged directory without dropping the old index.
            copied = {}
            _verify_files(db, dest)
        selected = _select(db, index.default, dest)
    # Only retire sources once the new binding is durable. Leave anything
    # modified externally in place. A failure here cannot lose the backup.
    index.root, index.generation = selected
    index.warning = ""
    for key, digest in copied.items():
        try:
            old = files.resolve(source, key)
            files.checked(files.resolve(dest, key), digest)
            files.checked(files.resolve(backup, key), digest)
            files.checked(old, digest)
            old.unlink()
        except (OSError, ValueError):
            kept += 1
    if index.rewatch:
        index.rewatch()
    index.sync()
    return {"moved": len(copied), "kept": kept, "backup": str(backup) if copied else ""}


def register(app, index, roots):
    pending = {}
    changing = threading.Lock()

    @app.get("/api/v1/workflow-storage")
    def status():
        with index.store.connection() as db:
            count = db.execute("SELECT count(*) FROM library WHERE kind='workflow'").fetchone()[0]
        return {"directory": str(index.root), "default": str(index.default),
                "project": index.default.parent != index.store.home, "available": available(index.root),
                "generation": index.generation, "count": count, "warning": index.warning}

    @app.post("/api/v1/workflow-storage/pick")
    def pick(body: dict):
        require(not body, "请用系统目录选择器指定工作流目录")
        require(not index.store.closing, "服务正在退出", status=409)
        selected = roots.choose("workflows")
        if not selected:
            return {"token": None}
        dest = _destination(index, safe_root(selected))
        with changing:
            pending.clear()
            token = secrets.token_urlsafe(24)
            pending[token] = (dest, index.generation, time.monotonic() + 300)
        return {"token": token, "directory": str(dest)}

    @app.post("/api/v1/workflow-storage/change")
    def update(body: dict):
        token, generation = body.get("token"), body.get("generation")
        require(set(body) == {"token", "generation"} and isinstance(token, str) and type(generation) is int,
                "请确认要使用的工作流目录")
        with changing:
            if token == "default":
                path = index.default
            else:
                ticket = pending.pop(token, None)
                require(ticket and ticket[1] == generation and ticket[2] >= time.monotonic(),
                        "目录选择已过期，请重新选择", status=409)
                path = ticket[0]
            result = change(index, path, generation)
            pending.clear()
            return {**status(), **result}
