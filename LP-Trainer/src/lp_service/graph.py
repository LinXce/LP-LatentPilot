"""Deterministic traversal of a selected training branch. No file or GPU access."""

import re
from collections import defaultdict

from .catalog import DEPENDENCIES, NODES, catalog
from .errors import Problem, require


def identifier(key):
    return isinstance(key, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", key) is not None


def orient_output(edge, index, *, downstream):
    """v1 accepts both directions. Reverse only the known pair, never mutate a stored workflow."""
    if edge.get("out") != "output" or edge.get("port") != "output":
        return edge
    source, target = edge.get("source"), edge.get("target")
    if not identifier(source) or not identifier(target):
        return edge
    kinds = index.get(source, {}).get("kind"), index.get(target, {}).get("kind")
    if kinds == (("output", "train") if downstream else ("train", "output")):
        return {**edge, "source": target, "target": source}
    return edge


class Graph:
    """Shared edge and node validation for runnable branches and editable drafts."""

    def __init__(self, flow):
        require(
            isinstance(flow, dict) and type(flow.get("format")) is int and flow["format"] == 1,
            "无法执行此工作流版本",
            code="version",
        )
        nodes, edges = flow.get("nodes"), flow.get("edges")
        require(
            isinstance(nodes, list) and len(nodes) <= 1000 and isinstance(edges, list) and len(edges) <= 4000,
            "工作流过大或结构无效",
        )
        self.index = {}
        self.incoming = defaultdict(list)
        self.invalid_saves = set()
        self.visited = set()
        self.order = []
        for n in nodes:
            require(
                isinstance(n, dict) and identifier(n.get("id")) and n["id"] not in self.index,
                "节点编号无效或重复",
            )
            self.index[n["id"]] = n
        for link in edges:
            require(isinstance(link, dict) and identifier(link.get("target")), "无效的端口连接")
            # A save node is downstream on the canvas but must be resolved for
            # preflight, including its parameter inputs. Do not traverse other jobs
            # that share this policy or observers that consume training results.
            dependency = orient_output(link, self.index, downstream=False)
            if dependency is link and "output" in (link.get("out"), link.get("port")):
                source = link.get("source")
                if identifier(source) and self.index.get(source, {}).get("kind") == "train":
                    self.invalid_saves.add(source)
            self.incoming[dependency["target"]].append(dependency)

    def validate_draft(self):
        for key in self.index:
            self._visit(key, set(), draft=True)

    def _visit(self, key, pending, *, draft=False):
        require(key not in pending and len(pending) < 30, "发现循环依赖或依赖过深", node=key)
        if key in self.visited:
            return
        n = self.index.get(key)
        require(n and identifier(n.get("kind")) and n["kind"] in NODES, "缺失节点或未知节点", node=key)
        require(key not in self.invalid_saves, "「保存」端口必须连接到「保存与输出」", node=key, port="output")
        spec = DEPENDENCIES[n["kind"]]
        require(
            type(n.get("version")) is int and n["version"] == spec["version"],
            "该节点版本需要迁移",
            code="version",
            node=key,
        )
        require(isinstance(n.get("params"), dict), "节点参数无效", node=key)
        pins = {p["id"]: p for p in spec["inputs"]}
        attached = defaultdict(set)
        pending.add(key)
        for e in self.incoming[key]:
            port, source = e.get("port"), e.get("source")
            require(identifier(port) and port in pins and identifier(source), "未知端口", node=key)
            detail = dict(node=key, port=port)
            pin = pins[port]
            require(source not in attached[port], "同一端口存在重复连线", **detail)
            if port == "output" and attached[port]:
                raise Problem("每个训练任务只能连接一个「保存与输出」", **detail)
            require(not attached[port] or pin["many"], "输入端口只能连接一个来源", **detail)
            self._visit(source, pending, draft=draft)
            origin = self.index[source]["kind"]
            require(
                e.get("out") in pin["types"] and any(p["id"] == e["out"] for p in DEPENDENCIES[origin]["outputs"]),
                "端口类型不匹配",
                **detail,
            )
            attached[port].add(source)
        for name, pin in pins.items():
            if not draft and pin["required"] and not attached[name]:
                message = ("请从右侧「保存」连接到「保存与输出」" if name == "output"
                           else f"请连接{pin['label']}")
                raise Problem(message, node=key, port=name)
        pending.remove(key)
        self.visited.add(key)
        self.order.append(key)


class Branch(Graph):
    """Verify only the requested upstream DAG, preserving incoming edge order."""

    def __init__(self, flow, target, scope="train"):
        require(scope in ("train", "model", "dataset", "preview", "statistics", "plan_preview"), "未知检查范围")
        super().__init__(flow)
        require(identifier(target), "请选择目标节点")
        self.target = target
        seed = self.index.get(target)
        require(seed and seed.get("kind") == scope, f"请选择{NODES[scope]['title']}节点")
        self._visit(target, set())
        self.groups = defaultdict(list)
        for key in self.order:
            n = self.index[key]
            self.groups[n["kind"]].append(n)
        self.model = self._selector("model", "components.base_model", "moss_image_base")
        self.method = self._selector("adapter", "components.adapter", "lora")
        self.fields = catalog(self.model, self.method)["fields"]

    def _selector(self, kind, field, default):
        if not self.groups[kind]:
            return default
        block = self.groups[kind][0]
        value = block["params"].get(field, default)
        require(isinstance(value, str), "组件编号无效", node=block["id"], field=field)
        return value
