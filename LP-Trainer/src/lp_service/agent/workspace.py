"""Attach to a previously initialized library. Never initialize a worker or expand access."""

import json
from copy import deepcopy
from functools import cache

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import plain_path, read_json, write_json

from ..catalog import catalog
from ..errors import require
from ..library import Library
from ..library_content import validate
from ..library_sets import pack
from ..resources import Roots, path_role, required_at_binding
from ..store import Store


@cache
def path_fields():
    return {k for pair in REGISTRY.matrix for k, field in catalog(*pair)["fields"].items() if field["path"]}


def select(item, group):
    if "collection" not in item:
        require(group is None or group == 0, "此资源没有指定的路径组")
        return item["payload"]
    parts = item["collection"]
    index = parts["primary"] if group is None else group
    require(0 <= index < len(parts["entries"]), "路径组下标越界")
    return parts["entries"][index]["params"]


def document(item):
    """Return the canonical editable content, excluding usage stats and search projections."""
    field = "collection" if "collection" in item else "payload"
    return {"kind": item["kind"], "name": item["name"], field: deepcopy(item[field])}


class Workspace:
    def __init__(self, home):
        require(home.is_absolute() and home.parent != home, "请指定套件数据目录的完整路径")
        self.home = plain_path(home)
        self.roots = Roots(self.home, existing=True)
        self.library = Library(Store(self.home, initialize=False), self.roots, initialize=False)

    def read(self, key, revision=None, kind=None):
        item = self.library.read(key)
        require(kind is None or item["kind"] == kind, "条目类型不匹配")
        require(
            revision is None or item["revision"] == revision,
            "资源已更新，请重新读取后再预览",
            code="conflict",
            status=409,
        )
        return item

    def roots_view(self):
        # Agents can navigate by opaque references. Do not export home directories.
        return {
            "roots": [
                {k: item[k] for k in ("role", "name", "ref", "available")}
                for item in self.roots.describe()
                if item["role"] in ("models", "data", "output", "cache")
            ]
        }

    def browse(self, request):
        ref = request.ref
        root = self.roots.items.get(ref[1:].split("/", 1)[0])
        require(root and root["role"] in ("models", "data"), "仅浏览已授权的模型、数据集目录")
        extension = ".safetensors" if root["role"] == "models" else "dir"
        return self.roots.browse(ref, request.offset, q=request.q, extension=extension)

    def ref(self, field, path):
        require(isinstance(path, str) and path.strip(), f"{field} 需要资源引用或已授权的绝对路径")
        roles = path_role(field)
        exists = required_at_binding(field)
        if path.startswith("@"):
            self.roots.resolve(path, roles, must_exist=exists)
            return path
        return self.roots.reference(path, roles, exists=exists)

    def merge(self, params, changes):
        for name, value in changes.items():
            if value is None:
                require(name in params, f"没有显式设置 {name}，无法清除")
                del params[name]
                continue
            if name == "model.search_dirs":
                require(isinstance(value, list) and len(value) <= 256, "附加搜索目录应为列表")
                value = [self.ref(name, v) for v in value]
            elif name in path_fields():
                value = self.ref(name, value)
            params[name] = value
        return params

    def preset(self, node_kind, binding):
        require(node_kind in ("model", "subset", "slider"), "仅 model、subset 和 slider 节点可套用资源")
        kind = "model" if node_kind == "model" else "dataset"
        item = self.read(binding.id, binding.revision, kind)
        pair = item.get("collection", {}).get("paired", False)
        require(pair == (node_kind == "slider"), "配对图片仅用于 Slider LoRA，普通数据集请接入 subset")
        if pair:
            require(binding.group is None, "请同时填入配对图片的两个目录，无需指定 group")
            pack(self.roots, kind, item["collection"])
            return {"data.slider_mode": "paired",
                    **({"data.slider_target": item["collection"]["caption"]} if item["collection"].get("caption") else {}),
                    "data.slider_negative_dir": select(item, 0)["data.directory"],
                    "data.slider_positive_dir": select(item, 1)["data.directory"]}
        data = select(item, binding.group)
        # A saved preset can outlive its directory. Validate again before use.
        validate(self.roots, kind, data)
        return data

    def archive(self, key, revision):
        return plain_path(self.home / "agent-history" / key / f"{revision}.json")

    def backup(self, item):
        path = self.archive(item["id"], item["revision"])
        data = document(item)
        try:
            write_json(path, data, replace=False)
        except FileExistsError:
            require(read_json(path) == data, "同版本备份内容不一致，操作已取消", code="conflict")

    def history(self, key):
        folder = self.archive(key, 1).parent
        if not folder.is_dir():
            return []
        return sorted(
            (
                int(p.stem)
                for p in folder.glob("*.json")
                if p.stem.isascii() and p.stem.isdecimal() and len(p.stem) <= 16
            ),
            reverse=True,
        )

    def restore(self, request):
        path = self.archive(request.id, request.restore_revision)
        require(path.is_file() and path.stat().st_size <= 16 * 2**20, "找不到该版本的本机备份")
        raw = json.loads(path.read_text(encoding="utf-8"))
        require(
            isinstance(raw, dict)
            and raw.get("kind") == request.kind
            and set(raw) in ({"name", "kind", "payload"}, {"name", "kind", "collection"}),
            "此备份内容不符合资源格式",
        )
        return raw
