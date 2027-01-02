"""Explicit local roots. Workflow files cannot grant filesystem permissions."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from lp_trainer.files import fingerprint, plain_path, read_json, write_json

from .errors import Problem, require
from .library_order import initials, name_key, normalized
from .paths import data_root

ROLES = ("models", "data", "output", "cache", "imports", "restore")
LABELS = dict(zip(ROLES, ("模型", "数据集", "训练输出", "缓存", "配置文件", "恢复来源"), strict=True))


INITIAL_INPUTS = ("lora.channel_stats", "lora.channel_mean")


def authorized(roots):
    """Only available model and cache grants can supply base model files."""
    return [
        Path(entry["path"])
        for entry in roots.describe()
        if entry["available"] and entry["role"] in ("models", "cache")
    ]


def required_at_binding(key):
    # New-run checks belong to the engine after it resolves the start mode.
    # All paths must still lie inside a matching authorized root.
    return key not in ("runtime.cache_dir", "model.cache_dir", "output.parent", *INITIAL_INPUTS)


def path_role(key):
    if key in INITIAL_INPUTS:
        return ("models",)
    if key in ("model.cache_dir", "runtime.cache_dir"):
        return ("cache",)
    return {"data": ("data",), "model": ("models",), "output": ("output",), "resume": ("restore", "output")}[
        key.split(".")[0]
    ]


def safe_root(raw):
    root = Path(raw)
    require(
        str(raw).strip() and root.is_absolute() and root.is_dir() and root != Path(root.anchor),
        f"请选择存在的绝对目录，不能直接使用磁盘根目录 {raw}",
        code="root",
    )
    return plain_path(root)


class Roots:
    def __init__(self, home: Path, supplied=(), *, picker=False, existing=False):
        self.home = plain_path(home)
        self.data = data_root(self.home)
        if not existing:
            self.home.mkdir(parents=True, exist_ok=True)
        self.path = self.home / "resources.json"
        self.lock = threading.RLock()
        self.allow_picker = picker
        self.desktop_instance = ""
        self.picking = threading.Lock()
        self.items = read_json(plain_path(self.path)) if self.path.is_file() else {}
        # Resource IDs are part of saved graphs. Rebase only built-in roots on
        # a project move. All explicitly granted paths stay exactly as chosen.
        changed = False
        for entry in self.items.values():
            if entry.get("project") is True and entry["role"] in ("output", "cache", "models"):
                base = plain_path(self.data / entry["role"])
                if Path(entry["path"]) != base:
                    entry["path"] = str(base)
                    changed = True
        if existing:
            require(self.path.is_file(), "资源登记信息已丢失")
            require(not changed, "项目位置已改变，请先启动一次桌面端核对工作流目录", code="workspace")
            return
        if changed:
            write_json(self.path, self.items)
        for key in ("output", "cache"):
            base = plain_path(self.data / key)
            registered = self._registered(key, base)
            if not registered:
                base.mkdir(exist_ok=True)
                self.add(key, base)
            elif (key == "cache" and self.data != self.home
                  and self.items[registered].get("project") is True and not base.exists()):
                # The project's disposable cache can be omitted when copying
                # the suite. Never recreate a lost output or external grant.
                base.mkdir(exist_ok=True)
        for role, raw in supplied:
            self.add(role, raw)

    def _registered(self, role, folder):
        return next((item["id"] for item in self.items.values()
                     if item["role"] == role and Path(item["path"]) == folder), None)

    def add(self, role, raw):
        require(role in ROLES, "不支持的目录类型")
        folder = safe_root(raw)
        with self.lock:
            if registered := self._registered(role, folder):
                return "@" + registered
            project = self.data != self.home and role in ("output", "cache", "models") and folder == self.data / role
            key = ["project", role] if project else os.path.normcase(str(folder))
            rid = role + "_" + fingerprint(key)[:16]
            # A migrated default may still own the hash of its original path.
            if rid in self.items:
                rid = role + "_" + fingerprint(["external", key])[:16]
            require(rid not in self.items, "资源编号冲突，请检查目录登记信息")
            entry = {"id": rid, "role": role, "name": folder.name, "path": str(folder)}
            if project:
                entry["project"] = True
            items = {**self.items, rid: entry}
            write_json(self.path, items)
            self.items = items
        return "@" + rid

    def describe(self):
        result = []
        for item in self.items.values():
            try:
                safe_root(item["path"])
                available = True
            except (OSError, ValueError):
                available = False
            result.append({**item, "ref": "@" + item["id"], "available": available})
        return result

    def default_cache(self, kind):
        base = self.data / "cache"
        ref = self.reference(base, ("cache",))
        return self.resolve(ref + "/" + kind, ("cache",), must_exist=False)

    def relocated(self, value):
        """Follow only confirmed model-file relocations, preserving every old graph reference."""
        items = self.items
        visited = set()
        while isinstance(value, str) and value.startswith("@models_"):
            require(value not in visited and len(visited) < 64, "模型路径映射存在循环，请重新关联")
            visited.add(value)
            rid, _, relative = value[1:].partition("/")
            target = items.get(rid, {}).get("relocated", {}).get(relative)
            if not target:
                break
            require(isinstance(target, str) and target.startswith("@models_"), "模型路径映射无效")
            value = target
        return value

    def resolve(self, value, roles, *, must_exist=True):
        value = self.relocated(value)
        require(
            isinstance(value, str) and value.startswith("@") and "\\" not in value and "\0" not in value,
            "请先绑定本机资源",
            code="resource",
        )
        rid, _, relative = value[1:].partition("/")
        entry = self.items.get(rid)
        require(entry and entry["role"] in roles, "资源未绑定或类型不匹配，请重新选择", code="resource")
        base = safe_root(entry["path"])
        if relative:
            require(
                not Path(relative).anchor
                and ":" not in relative
                and all(
                    s not in (".", "..", "") and s == s.strip() and not s.endswith(".")
                    for s in relative.split("/")
                ),
                "资源相对路径无效",
                code="path",
            )
        file = plain_path(base / relative)
        require(file.resolve().is_relative_to(base.resolve()), "资源目录越界", code="path")
        if must_exist:
            require(file.exists(), f"已绑定的文件或目录丢失 {file.name}", code="missing")
        return file

    def reference(self, file, roles, *, exists=True):
        require(
            isinstance(file, (str, Path)) and str(file).strip() and Path(file).is_absolute(),
            "请提供已授权根目录中的绝对路径",
        )
        path = Path(os.path.abspath(file))
        candidates = sorted(
            (x for x in self.items.values() if x["role"] in roles), key=lambda x: len(x["path"]), reverse=True
        )
        for entry in candidates:
            base = Path(entry["path"])
            if path.is_relative_to(base):
                ref = "@" + entry["id"] + ("/" + path.relative_to(base).as_posix() if path != base else "")
                if self.resolve(ref, roles, must_exist=exists) == path:
                    return ref
        names = "、".join(LABELS[k] for k in roles)
        raise Problem(f"请先在本机绑定{names}目录，未授权的位置 {path}", code="unbound")

    def browse(self, ref, offset, *, q="", extension="", direction=""):
        require(extension in ("", "dir", ".safetensors", ".csv"), "不支持的文件筛选方式")
        require(direction in ("", "asc", "desc"), "不支持的名称排序方式")
        words = normalized(q).split()
        path = self.resolve(ref, ROLES)
        require(path.is_dir(), "只能浏览目录")
        role = self.items[ref[1:].partition("/")[0]]["role"]
        rows = []
        # DirEntry exposes cached directory attributes on Windows. Avoid a
        # separate stat call per link/type check on large model directories.
        with os.scandir(path) as scan:
            for child in scan:
                if child.name.startswith(".") or child.is_symlink() or (os.name == "nt" and child.is_junction()):
                    continue
                folder = child.is_dir(follow_symlinks=False)
                if not folder:
                    if extension == "dir":
                        continue
                    suffix = os.path.splitext(child.name)[1].lower()
                    if suffix not in (".safetensors", ".toml", ".csv", ".json", ".txt"):
                        continue
                    if extension and suffix != extension:
                        continue
                if words:
                    name = normalized(child.name)
                    text = name if name.isascii() else name + "\n" + initials(name)
                    if not all(word in text for word in words):
                        continue
                rows.append(dict(name=child.name, ref=ref + "/" + child.name, folder=folder, role=role))
        # Filter the whole authorized directory before slicing. No recursive scan.
        if direction:
            rows.sort(key=lambda row: (name_key(row["name"]), row["name"]), reverse=direction == "desc")
            rows.sort(key=lambda row: not row["folder"])
        else:
            rows.sort(key=lambda row: (not row["folder"], row["name"].casefold()))
        return dict(entries=rows[offset : offset + 200], total=len(rows))

    def pick(self, role):
        require(
            self.allow_picker and role in ROLES, "本机选目录功能未启用，请使用启动参数指定目录", status=403
        )
        folder = self.choose(role)
        return {"ref": self.add(role, folder) if folder else None}

    def choose(self, role, *, details=None):
        from .winfolders import picker_owner

        require(self.allow_picker and (role in ("workflows", "models_many", "confirm_models") or role in ROLES),
                "本机目录选择器未启用", status=403)
        require(self.picking.acquire(False), "已有目录选择器打开", status=409)
        try:
            instance = self.desktop_instance if sys.platform == "win32" and role != "confirm_models" else ""
            with picker_owner(instance) as owner:
                result = subprocess.run(
                    [sys.executable, "-I", "-B", "-X", "utf8", "-m", "lp_service.picker", role, *owner],
                    input=json.dumps(details) if details else None,
                    capture_output=True,
                    timeout=180,
                    encoding="utf8",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                require(not result.returncode, "无法打开系统目录选择器，请用启动参数绑定目录")
                return result.stdout.strip()
        except subprocess.TimeoutExpired as exc:
            raise Problem("目录选择已超时") from exc
        finally:
            self.picking.release()
