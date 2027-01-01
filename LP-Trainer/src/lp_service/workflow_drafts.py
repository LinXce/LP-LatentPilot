"""Small, bounded recovery copies. These are never indexed, submitted or bound as saved files."""

import re
import threading

from lp_trainer.files import UserError, atomic_file, plain_path

from .errors import Problem, require
from .library_content import validate
from .workflow_files import SUFFIX, decode, encode, read_bytes

_SLOT = re.compile(r"[0-9a-f]{32}")
_RETAIN = 8


def register(app, store):
    folder = store.home / "drafts"
    lock = threading.Lock()

    def path(key):
        require(isinstance(key, str) and _SLOT.fullmatch(key), "草稿编号无效")
        return plain_path(folder / ("page-" + key + SUFFIX))

    def slots():
        entries = []
        for file in plain_path(folder).glob("page-*" + SUFFIX):
            key = file.name[5:-len(SUFFIX)]
            if _SLOT.fullmatch(key) and not file.is_symlink() and file.is_file():
                entries.append((file.stat().st_mtime_ns, key))
        return sorted(entries, reverse=True)

    @app.post("/api/v1/workflow-drafts")
    def save(body: dict):
        require(not store.closing, "服务正在退出", status=409)
        file = path(body.get("key"))
        flow = body.get("flow")
        validate(None, "workflow", flow)
        data = encode(flow)
        with lock:
            with atomic_file(file) as temp:
                temp.write_bytes(data)
            previous = [key for _, key in slots() if key != body["key"]]
            for key in previous[_RETAIN - 1:]:
                path(key).unlink(missing_ok=True)
        return {"saved": True}

    @app.get("/api/v1/workflow-drafts")
    def listing():
        items = []
        with lock:
            for stamp, key in slots()[:_RETAIN]:
                try:
                    flow, _ = decode(read_bytes(path(key)))
                    items.append({"key": key, "name": flow["name"], "updated": stamp // 1_000_000})
                except (Problem, OSError, UserError):
                    continue
        return {"items": items}

    @app.get("/api/v1/workflow-drafts/{key}")
    def read(key: str):
        with lock:
            file = path(key)
            require(file.is_file(), "该草稿已轮换，请刷新后重试", status=404)
            return decode(read_bytes(file))[0]
