"""Explicit, offline upgrade of a pre-project desktop workspace. Never merge two libraries."""

import argparse
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from lp_trainer.files import exclusive_lock, plain_path, read_json, write_json

from .errors import require
from .instance import FILENAME
from .paths import data_root, default_home
from .store import Store

_ROOTS = ("output", "cache")
_TRANSIENT = {"launcher.lock", "service.lock", FILENAME, "runs.sqlite3", "runs.sqlite3-wal",
              "runs.sqlite3-shm", "runs.sqlite3-journal", "resources.json"}


def _copy(source, stage):
    # Resolve every directory before walking into it, including junctions on Windows.
    def failed(error):
        raise error

    for folder, dirs, files in os.walk(source, onerror=failed):
        relative = plain_path(Path(folder)).relative_to(source)
        root = stage if relative.parts and relative.parts[0] in _ROOTS else stage / "user"
        target = root / relative
        target.mkdir(parents=True, exist_ok=True)
        for name in dirs:
            plain_path(Path(folder) / name)
        for name in files:
            if not relative.parts and name in _TRANSIENT:
                continue
            src = plain_path(Path(folder) / name)
            require(src.is_file(), f"无法复制特殊文件 {src}")
            shutil.copy2(src, target / name)


def _database(store, destination, project):
    # A separate reader includes committed WAL entries while the caller holds
    # BEGIN IMMEDIATE against concurrent Agent edits. Never update the original.
    with (closing(sqlite3.connect(store.path.as_uri() + "?mode=ro", uri=True)) as src,
          closing(sqlite3.connect(destination)) as db):
        src.backup(db)
        require(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "任务库校验失败")
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='workflow_location'").fetchone():
            row = db.execute("SELECT directory FROM workflow_location WHERE id=1").fetchone()
            if row and Path(row[0]) == store.home / "workflows":
                db.execute("UPDATE workflow_location SET directory=?,relative=? WHERE id=1",
                           (str(project / "user" / "workflows"), "user/workflows"))
        for key, path in db.execute("SELECT id,directory FROM runs WHERE directory != ''").fetchall():
            root = store.home / "output"
            if Path(path).is_relative_to(root):
                moved = project / "output" / Path(path).relative_to(root)
                db.execute("UPDATE runs SET directory=? WHERE id=?", (str(moved), key))
        db.commit()


def migrate(source: Path, home: Path):
    source, home = plain_path(source), plain_path(home)
    project = data_root(home)
    require(project != home and not (project / "local").is_relative_to(source),
            "请从完整套件迁入项目的数据目录")
    require(not any(source.is_relative_to(project / name) for name in (*_ROOTS, "user")),
            "迁移来源不能位于新服务目录内")
    store = Store(source, initialize=False)
    require(store.path.is_file(), "未找到原服务的任务库")
    targets = [plain_path(project / name) for name in (*_ROOTS, "user")]
    require(not any(p.exists() for p in targets), "项目已有 user、output 或 cache，已取消迁移以免覆盖")
    scratch = plain_path(project / "local")
    scratch.mkdir(exist_ok=True)
    with (exclusive_lock(source / "launcher.lock"), exclusive_lock(source / "service.lock"),
          store.connection(True) as db, tempfile.TemporaryDirectory(dir=scratch, prefix="upgrade-") as tmp):
        require(not store.active_count(db), "原任务库还有排队或运行中的任务，请先处理后再迁移")
        stage = plain_path(Path(tmp))
        require(stage.parent == scratch, "迁移临时目录无效")
        items = read_json(plain_path(source / "resources.json"))
        for role in _ROOTS:
            (stage / role).mkdir()
            for entry in items.values():
                if entry["role"] == role and Path(entry["path"]) == source / role:
                    require(plain_path(source / role).is_dir(), f"原服务登记的 {role} 目录不可用")
                    entry.update(path=str(project / role), project=True)
        _copy(source, stage)
        write_json(stage / "user" / "resources.json", items, replace=False)
        _database(store, stage / "user" / "runs.sqlite3", project)
        # Publish only a complete copy. The original remains usable for rollback.
        for path in targets:
            copy = plain_path(stage / path.name)
            require(path.parent == project and copy.parent == stage and not plain_path(path).exists(),
                    f"目标已出现 {path}，请检查是否打开了桌面端")
            copy.rename(path)
    return home


def main():
    parser = argparse.ArgumentParser(description="首次启动前将旧服务目录复制到当前套件，原件保留")
    parser.add_argument("--source", type=Path, default=Path.home() / ".lp-trainer")
    args = parser.parse_args()
    try:
        print("已复制服务数据到", migrate(args.source, default_home()))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
