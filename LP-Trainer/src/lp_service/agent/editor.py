"""One change path for CLI and MCP. A plan is a preview, never an authorization grant."""

import secrets
import uuid
from copy import deepcopy

from lp_trainer.files import fingerprint

from ..catalog import BASE, MODEL_PATHS, has_model_source
from ..errors import require
from ..library_content import validate
from ..library_order import normalized
from ..library_sets import pack
from ..store import dump
from . import VERSION
from .workflow import edit_flow, starter, validate_flow
from .workspace import document, select

_LIMIT = 2**21


def _resource(ws, change, data):
    if change.collection is not None:
        require(not change.params and change.group is None, "替换整个路径组时不能同时修改单组参数")
        group = change.collection.model_dump()
        if not group["paired"]:
            group.pop("paired")
        if not group["caption"]:
            group.pop("caption")
        for item in group["entries"]:
            item["params"] = ws.merge({}, item["params"])
        data.pop("payload", None)
        data["collection"] = group
    else:
        params = select(data, change.group)
        if (
            change.kind == "model"
            and BASE in params
            and change.params.get(BASE, params[BASE]) != params[BASE]
        ):
            # A preset has no Canvas drafts. Require a new path selection and
            # never silently mix explicit weights from different model families.
            require(has_model_source(change.params), "切换模型类型时请指定新底模路径", field=BASE)
            for key in MODEL_PATHS:
                if key not in change.params:
                    params.pop(key, None)
        ws.merge(params, change.params)


def _build(ws, change, old):
    if change.restore_revision is not None:
        require(
            old and change.model_fields_set <= {"id", "kind", "revision", "restore_revision"},
            "恢复操作只接受 kind、id、revision 和 restore_revision",
        )
        return ws.restore(change)
    name = change.name.strip() if change.name is not None else old["name"] if old else ""
    require(0 < len(name) <= 120 and name.isprintable() and normalized(name), "请输入有效名称")
    require(
        not change.as_copy or (old and normalized(old["name"]) != normalized(name)),
        "另存副本需要现有条目和新名称",
    )
    data = document(old) if old else {"kind": change.kind, "payload": {}}
    data["name"] = name
    if change.kind == "workflow":
        require(
            change.collection is None and change.group is None and not change.params,
            "工作流通过 nodes 修改参数",
        )
        flow = data["payload"] if old else starter()
        flow["name"] = name
        data["payload"] = edit_flow(ws, flow, change)
    else:
        require(
            not (change.nodes or change.connect or change.disconnect or change.remove_nodes or change.target),
            "仅工作流支持节点和连线",
        )
        _resource(ws, change, data)
    return data


def _diff(before, after, path=""):
    if before == after and type(before) is type(after):
        return
    if path in ("/payload", "/collection") and before is None and isinstance(after, dict):
        before = {}
    if path in ("/payload/nodes", "/collection/entries") and before is None and isinstance(after, list):
        before = []
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            yield from _diff(before.get(key), after.get(key), f"{path}/{key}")
    elif path == "/payload/nodes" and isinstance(before, list) and isinstance(after, list):
        yield from _diff({n["id"]: n for n in before}, {n["id"]: n for n in after}, path)
    elif path == "/collection/entries" and isinstance(before, list) and isinstance(after, list):
        yield from _diff(dict(enumerate(before)), dict(enumerate(after)), path)
    else:

        def short(value):
            text = dump(value)
            return value if len(text) <= 512 else {"excerpt": text[:512], "length": len(text)}

        yield {"path": path, "before": short(before), "after": short(after)}


def _validate(ws, data):
    kind = data["kind"]
    if kind == "workflow":
        stored = data["payload"]
        info, _ = validate_flow(ws.roots, stored)
    elif "collection" in data:
        stored, info = pack(ws.roots, kind, data["collection"])
        info.pop("_keywords", None)
    else:
        stored = data["payload"]
        info = validate(ws.roots, kind, stored)
    require(len(dump(stored).encode()) <= _LIMIT, "条目内容超过 2 MiB")
    return info


def change_record(ws, change, *, digest=None):
    require((change.id is None) == (change.revision is None), "修改已有条目必须同时提供 id 和 revision")
    old = ws.read(change.id, change.revision, change.kind) if change.id else None
    before = document(old) if old else {}
    data = _build(ws, change, old)
    updating = old is not None and not change.as_copy
    if not updating or data["name"] != old["name"]:
        ws.library.check_name(change.kind, data["name"], old["id"] if updating else "")
    require(not updating or data != before, "这次修改没有变化", code="unchanged")
    if change.kind == "workflow":
        # The document has its own identity, distinct from the library row and its revision.
        flow = data["payload"]
        flow["id"] = before["payload"]["id"] if updating else "new"
        flow["revision"] = before["payload"]["revision"] + 1 if updating else 1
    info = _validate(ws, data)
    token = fingerprint([VERSION, str(ws.home), change.model_dump(), before, data, info])
    if digest is None:
        differences = []
        for delta in _diff(before, data):
            differences.append(delta)
            if len(differences) > 64:
                break
        return {
            "action": "update" if updating else "copy" if old else "create",
            "kind": change.kind,
            "name": data["name"],
            "revision": change.revision,
            "digest": token,
            "changes": differences[:64],
            "truncated": len(differences) > 64,
            "info": info,
        }
    require(
        isinstance(digest, str) and digest.isascii() and secrets.compare_digest(token, digest),
        "变更与预览不符，请重新 plan",
        code="conflict",
        status=409,
    )
    body = deepcopy(data)
    if updating:
        # The existing service still checks the revision inside its write transaction.
        ws.backup(old)
        body.update(id=old["id"], revision=old["revision"])
    elif change.kind == "workflow":
        body["payload"]["id"] = uuid.uuid4().hex
    saved = ws.library.save(body, restoring=change.restore_revision is not None)
    return {"saved": saved, "backup_revision": old["revision"] if updating else None}
