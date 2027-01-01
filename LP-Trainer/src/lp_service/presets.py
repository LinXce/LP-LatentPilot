"""Portable, inert node presets. Only branches in a user's workflow can run."""

import json
import math
import re
from functools import lru_cache

from lp_trainer.components.registry import REGISTRY

from .catalog import NODES, accepts, catalog, shareable
from .errors import require
from .graph import Graph, identifier
from .library_order import normalized

_NODE = {"kind", "id", "version", "x", "y", "params", "group", "bundle", "label", "acceleration"}
_FLOW = {"format", "id", "revision", "name", "target", "nodes", "edges"}
_PRIVATE = {"data.subsets", "model.search_dirs", "training.extra_steps", "lora.groups"}


def bundle_settings(node):
    """Validate display metadata without making it a training parameter."""
    block = node["bundle"]
    require(identifier(node.get("group")) and isinstance(block, dict)
            and block.keys() == {"name", "compact", "fields"}, "子工作流分组信息无效")
    name, keys = block["name"], block["fields"]
    require(isinstance(name, str) and name.strip() and len(name) <= 120 and name.isprintable()
            and type(block["compact"]) is bool and isinstance(keys, list) and len(keys) <= 512
            and all(isinstance(k, str) and re.fullmatch(r"[a-z][a-z0-9_.]{0,127}", k) for k in keys)
            and len(keys) == len(set(keys)), "子工作流名称或常用参数无效")


@lru_cache(maxsize=1)
def _fields():
    # A fragment may not contain its model/adapter. Check ownership against
    # known catalogs, leaving the actual target to the usual preflight.
    result = {}
    for pair in REGISTRY.matrix:
        for key, field in catalog(*pair)["fields"].items():
            result.setdefault(key, field)
    return result


def _scalar(value):
    return type(value) in (str, bool) or (type(value) in (int, float) and math.isfinite(value))


def _value(value, key):
    if key.endswith(".block_lr"):
        from lp_trainer.components.rates import ranges

        try:
            ranges(value)
            return True
        except ValueError:
            return False
    if key == "data.edits":
        from lp_trainer.data.adjustments import changes

        try:
            changes(value)
            return True
        except ValueError:
            return False
    if not isinstance(value, list):
        return _scalar(value)
    return all(_scalar(v) or (
        key == "sample.prompts" and isinstance(v, dict) and v.keys() == {"prompt", "width", "height"}
        and isinstance(v["prompt"], str) and type(v["width"]) is int and type(v["height"]) is int
    ) for v in value)


def prompt_filter(query):
    """Search named prompt presets without persisting their text in the library index."""
    words = tuple(dict.fromkeys(normalized(query).split()))

    def matches(terms, payload):
        missing = [word for word in words if word not in terms]
        if not missing:
            return True
        try:
            params = json.loads(payload)["nodes"][0]["params"]
            rows = params.get("sample.prompts", [])
            texts = [row.get("prompt") if isinstance(row, dict) else row for row in rows]
            texts.append(params.get("sample.negative_prompt"))
            content = normalized("\n".join(t for t in texts if isinstance(t, str)))
        except (TypeError, ValueError, AttributeError, IndexError, KeyError):
            return False
        return all(word in content for word in missing)

    return matches


def preset_info(flow, info):
    require(flow.keys() == _FLOW and flow["nodes"] and flow["target"] == ""
            and all(e.keys() == {"source", "target", "out", "port"} for e in flow["edges"]),
            "预设只能包含节点和内部连线，不可携带历史任务或启动目标")
    Graph(flow).validate_draft()
    multiple = len(flow["nodes"]) > 1
    group = flow["nodes"][0].get("group")
    fields, kinds, count = _fields(), {}, 0
    for node in flow["nodes"]:
        kind, params = node["kind"], node["params"]
        kinds[kind] = NODES[kind]['title']
        require(node.keys() <= _NODE and isinstance(node.get("label", ""), str)
                and len(node.get("label", "")) <= 120, "预设不可携带历史来源、隐藏草稿或其他设置")
        if multiple:
            require(node.get("group") == group and node.get("bundle", {}).get("name") == flow["name"]
                    and node["bundle"]["compact"], "组合预设需要同一组已封装的节点")
        else:
            require("group" not in node and "bundle" not in node and params, "请至少保存一项节点参数")
        if kind == "value":
            require(len(params) == 1, "参数值节点只能保留一个参数")
        for key in (*params, *node.get("bundle", {}).get("fields", [])):
            field = fields.get(key)
            require(field and (shareable(key, field) if kind == "value" else accepts(kind, key, field)),
                    f"「{NODES[kind]['title']}」没有参数 {key}")
        for key, value in params.items():
            require(key not in _PRIVATE and not fields[key]["path"] and not key.startswith("resume."),
                    "预设不能保存本地路径、续训来源或追加训练量")
            require(_value(value, key), f"参数 {key} 的结构不正确")
        count += len(params)
    return {**info, "node_kind": "bundle" if multiple else flow["nodes"][0]["kind"], "parameters": count,
            "titles": list(kinds.values()), "_keywords": normalized(" ".join([*kinds, *kinds.values()]))}
