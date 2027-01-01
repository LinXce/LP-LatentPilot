"""Edit a saved graph without touching the Canvas browser draft or any task snapshots."""

from lp_trainer import __version__
from lp_trainer.components.registry import REGISTRY
from lp_trainer.data.size import inactive_size
from lp_trainer.data.slider_options import SLIDER_REQUIRED
from lp_trainer.files import validate_name

from ..bindings import assemble, bind_block
from ..catalog import BASE, NODES, accepts, catalog, has_model_source, shareable
from ..compiler import compile_branch
from ..errors import require
from ..graph import Branch, Graph, orient_output
from ..library_content import validate
from .routing import active_node, apply_edits


def block(key, kind, x, y, **params):
    require(kind in NODES, f"未知节点类型 {kind}", node=key)
    if kind == "output":
        params.setdefault("output.export_ema", False)
    if kind == "slider":
        params.setdefault("data.slider_mode", "paired")
    result = dict(id=key, kind=kind, version=NODES[kind]["version"], x=x, y=y, params=params)
    if kind == "runtime":
        result["acceleration"] = "auto"
    return result


def starter():
    # Same six positions and port names as LP-Canvas example(). Never select a data directory.
    nodes = [
        block("model", "model", 0, 0, **{BASE: "moss_image_base", "model.offline": True}),
        block("adapter", "adapter", 310, 0, **{"components.adapter": "lora"}),
        block("subset", "subset", 0, 230),
        block("dataset", "dataset", 310, 230),
        block("train", "train", 640, 110),
        block("output", "output", 1000, 110, **{"output.name": "study"}),
    ]
    links = [
        ("model", "adapter", "base"),
        ("adapter", "train", "adapted"),
        ("subset", "dataset", "subset"),
        ("dataset", "train", "data"),
        ("train", "output", "output"),
    ]
    return dict(
        format=1,
        id="new",
        name="",
        revision=1,
        engine=__version__,
        nodes=nodes,
        target="train",
        edges=[dict(source=a, target=b, port=p, out=p) for a, b, p in links],
    )


def edit_flow(ws, flow, request):
    nodes = {n["id"]: n for n in flow["nodes"]}
    remove = set(request.remove_nodes)
    require(remove <= nodes.keys() and not remove.intersection(request.nodes), "移除的节点不存在或同时被修改")
    flow["edges"] = [orient_output(e, nodes, downstream=True) for e in flow["edges"]]
    for edge in request.disconnect:
        link = orient_output(edge.link(), nodes, downstream=True)
        require(link in flow["edges"], "要断开的连线不存在")
        flow["edges"].remove(link)
    flow["nodes"] = [n for n in flow["nodes"] if n["id"] not in remove]
    flow["edges"] = [e for e in flow["edges"] if e["source"] not in remove and e["target"] not in remove]
    for key, edit in request.nodes.items():
        if key not in nodes:
            require(
                edit.kind and edit.x is not None and edit.y is not None, "新增节点需要 kind、x 和 y", node=key
            )
            nodes[key] = block(key, edit.kind, edit.x, edit.y)
            flow["nodes"].append(nodes[key])
    flow["edges"].extend(orient_output(e.link(), nodes, downstream=True) for e in request.connect)
    apply_edits(ws, flow, request.nodes)
    if request.target is not None:
        flow["target"] = request.target
    return flow


def _detached(roots, node):
    # A node outside any training branch has no unique base/adapter. Check it
    # against compatible catalogs until it is attached to a specific branch.
    kind = node["kind"]
    params = node["params"]
    if not params:
        return
    base, method = params.get(BASE), params.get("components.adapter")
    for pair in REGISTRY.matrix:
        if (base is not None and base != pair[0]) or (method is not None and method != pair[1]):
            continue
        fields = catalog(*pair)["fields"]
        if not params.keys() <= fields.keys():
            continue
        if kind == "value":
            key = next(iter(params))
            require(len(params) == 1 and shareable(key, fields[key]), "参数值节点只允许一个可共享参数")
            node = {**node, "kind": fields[key]["owner"]}
        if all(accepts(node["kind"], key, fields[key]) for key in params):
            bind_block(node, fields, roots, {})
            return
    require(False, "节点参数与引擎目录不匹配", node=node["id"])


def validate_flow(roots, flow):
    """Return library metadata and the graph to use for preflight, preserving the editable flow."""
    info = validate(roots, "workflow", flow)
    graph = Graph(flow)
    graph.validate_draft()
    flow = {**flow, "nodes": [active_node(graph, node) for node in flow["nodes"]]}
    targets = [key for key, n in graph.index.items() if n["kind"] == "train"]
    require(not flow["target"] or flow["target"] in targets, "请选择有效训练目标")
    visited, pending = set(), {}
    for target in targets:
        branch = Branch(flow, target)
        visited.update(branch.order)
        missing = []
        for node in branch.hosts():
            key, kind = node["id"], node["kind"]
            params = assemble(branch, node, roots, {})
            if kind == "dataset":
                inactive_size(params)
            if kind == "model" and not has_model_source(params):
                missing.append([key, "model.root"])
            if kind == "subset" and "data.directory" not in params:
                missing.append([key, "data.directory"])
            if kind == "slider":
                mode = params.get("data.slider_mode")
                require(mode in SLIDER_REQUIRED, "请选择配对图片或文本方向", node=key, field="data.slider_mode")
                for name in SLIDER_REQUIRED[mode]:
                    if not params.get(name):
                        missing.append([key, name])
            if kind == "output":
                if "output.name" in params:
                    validate_name(params["output.name"], "输出名称")
                if "output.parent" not in params:
                    missing.append([key, "output.parent"])
        if missing:
            pending[target] = missing
        else:
            compile_branch(roots, flow, target)
    for key in graph.index.keys() - visited:
        _detached(roots, graph.index[key])
    return {**info, "unbound": pending}, flow
