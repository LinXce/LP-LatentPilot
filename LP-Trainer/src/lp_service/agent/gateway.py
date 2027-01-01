"""Agent-facing views over the same library, field catalogs and compiler used by Canvas."""

from copy import deepcopy

from lp_trainer import __version__

from ..catalog import NODES, accepts, capabilities, catalog, shareable
from ..compiler import compile_branch
from ..errors import require
from ..inspection import inspect_branch
from ..library_content import validate
from ..store import dump
from . import VERSION
from .contract import REQUESTS
from .editor import change_record
from .workflow import validate_flow
from .workspace import Workspace, select


def describe():
    components = capabilities()["components"]
    return {
        "agent_version": VERSION,
        "engine_version": __version__,
        "workflow_format": 1,
        "actions": list(REQUESTS),
        "kinds": ["model", "dataset", "workflow"],
        "base_models": [{k: m[k] for k in ("id", "label", "adapters")} for m in components["base_models"]],
        "nodes": {key: value["title"] for key, value in NODES.items()},
        "guide": "先 list 和 get，已有条目需 id 和 revision。plan 预览后把原请求和 digest 交给 apply。"
        "仅操作资源库，未保存的画布草稿不参与同步。目录授权需在桌面端完成。",
    }


def fields(query):
    meta = catalog(query.base_model, query.adapter)
    require(not query.node or query.node in NODES, "未知节点类型")
    if not query.node:
        return {
            "base_model": query.base_model,
            "adapter": query.adapter,
            "nodes": {kind: node["title"] for kind, node in NODES.items()},
            "fields": {key: field["owner"] for key, field in meta["fields"].items()},
        }
    return {
        "node": NODES[query.node],
        "base_model": query.base_model,
        "adapter": query.adapter,
        "fields": {
            key: field
            for key, field in meta["fields"].items()
            if key not in ("data.subsets", "output.directory")
            and (shareable(key, field) if query.node == "value" else accepts(query.node, key, field))
        },
    }


def check(ws, query):
    item = ws.read(query.id, query.revision)
    kind = item["kind"]
    require(kind == "workflow" or query.target is None, "仅工作流支持指定训练目标")
    if kind == "workflow":
        require(query.group is None, "工作流没有路径组")
        flow = deepcopy(item["payload"])
        target, scope = query.target or flow["target"], "train"
        info, flow = validate_flow(ws.roots, flow)
        require(
            not query.target or any(n["id"] == query.target and n["kind"] == "train" for n in flow["nodes"]),
            "找不到指定训练目标",
        )
        if not query.full:
            return {"scope": "graph", **info}
        for node in flow["nodes"]:
            if node["kind"] == "model":
                node["params"]["model.offline"] = True
    else:
        if item.get("collection", {}).get("paired") and query.group is None:
            from ..dataset_gallery import scan
            from ..dataset_pairs import PairIndex

            match = PairIndex(*(scan(ws.roots, {**select(item, side), "data.caption_format": "fixed"})
                                for side in (0, 1)))
            return {"scope": "paired_names", "pairs": match.pairs, "missing": match.missing,
                    "conflicts": match.conflicts}
        params = select(item, query.group)
        validate(ws.roots, kind, params)
        if kind == "dataset" or not query.full:
            result = ws.library.inspect({"kind": kind, "payload": params})
            result.pop("files", None)
            return {"scope": "inventory", **result}
        target, scope = "model", "model"
        node = dict(
            id=target,
            kind="model",
            version=NODES["model"]["version"],
            params={**params, "model.offline": True},
        )
        flow = {"format": 1, "nodes": [node], "edges": []}
    compiled = compile_branch(ws.roots, flow, target, scope)
    view, _ = inspect_branch(ws.roots, compiled, scope)
    summary = {key: view[key] for key in ("state", "scope", "reason", "plan", "targets") if key in view}
    summary.update(offline=True, missing=list(view.get("models", {}).get("sizes", {})))
    return summary


def call(home, action, request, *, digest=None):
    require(action in REQUESTS and isinstance(request, REQUESTS[action]), "命令与参数不匹配")
    require(len(dump(request.model_dump()).encode()) <= 2**21, "请求不能超过 2 MiB")
    if action == "about":
        return describe()
    if action == "schema":
        return {name: model.model_json_schema() for name, model in REQUESTS.items() if name != "apply"}
    if action == "catalog":
        return fields(request)
    ws = Workspace(home)
    if action == "roots":
        return ws.roots_view()
    if action == "browse":
        return ws.browse(request)
    if action == "list":
        return ws.library.listing(**request.model_dump())
    if action == "get":
        return {**ws.read(request.id), "backups": ws.history(request.id)}
    if action == "check":
        return check(ws, request)
    if action == "apply":
        require(bool(digest), "apply 必须提供 plan 返回的 digest")
        return change_record(ws, request, digest=digest)
    require(action == "plan", "未知操作")
    return change_record(ws, request)
