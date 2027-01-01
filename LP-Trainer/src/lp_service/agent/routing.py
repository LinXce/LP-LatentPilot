"""Route Canvas parameter edits to their actual source after applying topology changes."""

from collections import Counter, defaultdict

from lp_trainer.data.size import SIZE_FIELDS, inactive_size

from ..errors import require
from ..graph import Graph
from ..library_content import BASE, DATA_FIELDS, MODEL_PATHS
from ..modules import MODULES


def _owner(graph, start, field):
    path = []
    while True:
        for edge in graph.incoming[start]:
            source = graph.index[edge["source"]]
            part = MODULES.get(source["kind"])
            if (part and field in part.fields) or (source["kind"] == "value" and field in source["params"]):
                start = source["id"]
                path.append(start)
                break
        else:
            return start, path


def _switch(node, changes):
    params = node["params"]
    if node["kind"] == "model":
        base = params.get(BASE, "moss_image_base")
        if changes.get(BASE, base) != base:
            node.setdefault("drafts", {})[base] = {
                k: v for k, v in params.items() if k == BASE or k in MODEL_PATHS
            }
    if node["kind"] == "adapter":
        key = "components.adapter"
        current = params.get(key, "lora")
        method = changes.get(key, current)
        if method and method != current:
            drafts = node.setdefault("drafts", {})
            drafts[current] = params.copy()
            drafts["hidden_" + current] = node.get("inactive", {})
            node["params"] = drafts.get(method, {}).copy()
            node["inactive"] = drafts.get("hidden_" + method, {}).copy()
    if node["kind"] in ("dataset", "buckets"):
        for key, other in (SIZE_FIELDS, SIZE_FIELDS[::-1]):
            if changes.get(key) is not None and other in params and other not in changes:
                node.setdefault("inactive", {})[other] = params.pop(other)


def apply_edits(ws, flow, edits):
    graph = Graph(flow)
    graph.validate_draft()
    fanout = Counter(edge["source"] for edge in flow["edges"])
    pending = defaultdict(dict)
    for key, edit in edits.items():
        node = graph.index[key]
        require(edit.kind is None or edit.kind == node["kind"], "已有节点不能更改类型", node=key)
        require("origin" not in node or not edit.params, "从历史记录选取的恢复来源不能直接改写")
        for attr in ("x", "y", "label"):
            value = getattr(edit, attr)
            if value is not None:
                node[attr] = value
        preset = ws.preset(node["kind"], edit.use) if edit.use else {}
        changes = {**preset, **edit.params}
        # Never reuse explicit weights of a different base. Keep the previous
        # local bindings in the Canvas draft and clear unprovided path fields.
        current = node["params"].get(BASE, "moss_image_base")
        switching = node["kind"] == "model" and changes.get(BASE, current) != current
        if edit.use or switching:
            for field in MODEL_PATHS if node["kind"] == "model" else DATA_FIELDS:
                owner, _ = _owner(graph, key, field)
                if field in graph.index[owner]["params"]:
                    changes.setdefault(field, None)
        for field, value in changes.items():
            owner, path = _owner(graph, key, field)
            previous = graph.index[owner]["params"].get(field)
            if owner != key and previous == value and type(previous) is type(value) and value is not None:
                continue
            shared = next((s for s in path if fanout[s] > 1), None)
            require(
                not shared,
                f"{field} 由共享节点 {shared} 提供。请明确修改来源，或先为当前分支拆分连线",
                code="shared",
                node=owner,
                field=field,
            )
            require(field not in pending[owner], f"{field} 同时指定了多个值", node=owner, field=field)
            pending[owner][field] = value
    for key, changes in pending.items():
        node = graph.index[key]
        _switch(node, changes)
        params = ws.merge(node["params"], changes)
        if node["kind"] in ("dataset", "buckets"):
            inactive_size(params)
        for field in changes:
            if field in params:
                node.get("inactive", {}).pop(field, None)
