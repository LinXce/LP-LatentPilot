"""Route Canvas parameter edits to their actual source after applying topology changes."""

from collections import Counter, defaultdict

from lp_trainer.data.size import SIZE_FIELDS, active_size
from lp_trainer.data.slider_options import PAIR_FIELDS, SLIDER_REQUIRED, TEXT_FIELDS

from ..catalog import BASE, DATA_FIELDS, MODEL_PATHS
from ..errors import require
from ..graph import Graph

_DURATION = ("training.max_steps", "training.max_epochs")


def active_node(graph, node):
    """Match Canvas submission without changing the local values saved in the workflow."""
    # Canvas retains a compact node's settings for when a component is
    # disconnected. Only its connected provider participates in compilation,
    # including when the provider delegates again or uses engine defaults.
    delegated = graph.delegated_fields(node["id"])
    if delegated.intersection(node["params"]):
        node = {**node, "params": {k: v for k, v in node["params"].items() if k not in delegated}}
    if node["kind"] not in ("train", "train_stage"):
        return node
    linked = sum(
        any(key in graph.index[edge["source"]]["params"] for key in _DURATION)
        for edge in graph.incoming[node["id"]] if edge["port"] == "value"
    )
    require(linked <= 1, "训练总量只能连接一个共享参数", node=node["id"], port="value")
    params = node["params"]
    if linked:
        return {**node, "params": {k: v for k, v in params.items() if k not in _DURATION}}
    steps, epochs = _DURATION
    if type(params.get(epochs)) is int and params[epochs] == 0:
        return {**node, "params": {k: v for k, v in params.items() if k != epochs}}
    require(epochs not in params or steps not in params, "训练总量只能选择轮次或步数", node=node["id"])
    return node


def _owner(graph, start, field):
    path = []
    while True:
        if source_id := graph.module_source(start, field):
            start = source_id
            path.append(start)
            continue
        for edge in graph.incoming[start]:
            source = graph.index[edge["source"]]
            shared = source["kind"] == "value" and (
                field in source["params"] or (field in _DURATION and any(k in source["params"] for k in _DURATION))
            )
            if shared:
                start = source["id"]
                path.append(start)
                break
        else:
            return start, path


def _switch(node, changes):
    params = node["params"]
    if node["kind"] == "slider":
        key = "data.slider_mode"
        mode = changes.get(key, params.get(key)) or "paired"
        require(isinstance(mode, str) and mode in SLIDER_REQUIRED, "请选择配对图片或文本方向", node=node["id"], field=key)
        if changes.get(key) is None and key in changes:
            changes[key] = mode
        active, parked = (PAIR_FIELDS, TEXT_FIELDS) if mode == "paired" else (TEXT_FIELDS, PAIR_FIELDS)
        for field in parked:
            name = "data." + field
            require(changes.get(name) is None, "请先切换 Slider LoRA 训练来源", node=node["id"], field=name)
            if name in params and name not in changes:
                node.setdefault("inactive", {})[name] = params.pop(name)
        for field in active:
            name = "data." + field
            if name in node.get("inactive", {}) and name not in changes and name not in params:
                changes[name] = node["inactive"][name]
    if node["kind"] in ("train", "train_stage", "value") and any(k in changes for k in _DURATION):
        steps, epochs = _DURATION
        if changes.get(epochs) == 0 and type(changes[epochs]) is int:
            if epochs in params:
                changes[epochs] = None
                if steps not in changes and steps in node.get("inactive", {}):
                    changes[steps] = node["inactive"][steps]
            else:
                del changes[epochs]
        require(not all(changes.get(k) is not None for k in _DURATION),
                "训练总量只能选择轮次或步数", node=node["id"])
        for key, other in (_DURATION, _DURATION[::-1]):
            if changes.get(key) is not None and other in params and other not in changes:
                node.setdefault("inactive", {})[other] = params.pop(other)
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
        if any(changes.get(key) is not None for key in SIZE_FIELDS):
            for key in SIZE_FIELDS:
                if key in params and key not in changes:
                    node.setdefault("inactive", {})[key] = params.pop(key)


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
        if "data.slider_target" in preset:
            field = "data.slider_target"
            owner, _ = _owner(graph, key, field)
            if owner != key or node["params"].get(field):
                del preset[field]
        changes = {**preset, **edit.params}
        if node["kind"] == "train" and any(k in changes for k in _DURATION):
            require(not any(e["port"] == "adapted" and graph.index[e["source"]]["kind"] == "train_stage"
                            for e in graph.incoming[key]), "请在对应训练阶段设置时长", node=key)
        # Never reuse explicit weights of a different base. Keep the previous
        # local bindings in the Canvas draft and clear unprovided path fields.
        current = node["params"].get(BASE, "moss_image_base")
        switching = node["kind"] == "model" and changes.get(BASE, current) != current
        if (edit.use and node["kind"] != "slider") or switching:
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
            active_size(params)
        for field in changes:
            if field in params:
                node.get("inactive", {}).pop(field, None)
