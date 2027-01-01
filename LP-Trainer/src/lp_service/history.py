"""Create a new editable graph. Never reopen a historical output for writing."""

import uuid

from lp_trainer import __version__

from .assets import source
from .catalog import catalog
from .errors import Problem, require
from .graph_limits import within_graph_limits
from .modules import MODULES
from .resources import path_role


def make_start(store, roots, key, kind, asset, *, extra=None):
    require(kind in ("state", "weights") and isinstance(asset, str), "请选择保存点或微调权重")
    group = "checkpoints" if kind == "state" else "exports"
    _, item, path = source(store, key, asset, (group,))
    if kind == "state":
        require(not item["inspect_only"], "该版本只支持查看保存点")
        prior = store.snapshot(key)["config"]["training"].get("extra_steps", 0)
        if extra is None:
            extra = prior
        require(type(extra) is int and prior <= extra <= 100000000, "追加的步数无效")
        finished = item["step"] == store.get(key)["plan"]["total_steps"]
        require(not finished or extra > prior, "已达到目标，请选择追加训练或使用导出权重初始化")
        require(finished or extra == prior, "中途续训须沿用原目标")
    field = "resume." + kind
    ref = roots.reference(path, path_role(field))
    origin = {
        "run_id": key,
        "asset": asset,
        "sha256": item["sha256"],
        "step": item["step"],
        "ema": item.get("ema", False),
    }
    params = {field: ref}
    if kind == "state" and extra:
        params["training.extra_steps"] = extra
    return {"id": uuid.uuid4().hex, "kind": kind, "version": 1, "origin": origin, "params": params}


def verify_origin(roots, node):
    """Rebuild a saved start from the recorded artifact before allowing it to run."""
    from .store import Store

    key, kind, params = node["id"], node["kind"], node["params"]
    field = "resume." + kind
    origin = node["origin"]
    require(isinstance(origin, dict) and isinstance(origin.get("run_id"), str),
            "来源标记无效", node=key)
    def rebuild(records):
        return make_start(records, roots, origin["run_id"], kind, origin.get("asset"),
                          extra=params.get("training.extra_steps") if kind == "state" else None)

    store = Store(roots.home, initialize=False)
    try:
        try:
            pinned = rebuild(store)
        except Problem as exc:
            if exc.status != 404:
                raise
            # Only an existing, pinned node may consult a removed source. The
            # task, its snapshot and derived actions stay out of public history.
            from .retained_source import RetainedSource
            pinned = rebuild(RetainedSource(store, origin["run_id"]))
    except ValueError as exc:
        raise Problem(str(exc), node=key, field=field) from exc
    # Older graphs may carry an explicit zero for an unextended checkpoint.
    supplied = {k: v for k, v in params.items() if k != "training.extra_steps" or v != 0}
    require(pinned["params"] == supplied and origin == pinned["origin"],
            "原始恢复来源已改变，请重新选择", node=key, field=field)


def _place(flow, block, x, y):
    while any(abs(x - n.get("x", 0)) < 300 and abs(y - n.get("y", 0)) < 300 for n in flow["nodes"]):
        y += 320
    block.update(x=x, y=y)
    flow["nodes"].append(block)


def _pin_optimizer(record):
    """Keep a historical branch's resolved default without changing shared inputs."""
    cfg = record["config"]
    prior = cfg["training"].get("optimizer")
    model = cfg.get("components", {})
    sources = record.get("sources", {})
    # The source can be the engine, an inherited checkpoint or absent in old snapshots.
    if not prior or sources.get("training.optimizer") not in (None, "default", sources.get("resume.state")):
        return
    fields = catalog(model.get("base_model", "moss_image_base"), model.get("adapter", "lora"))["fields"]
    if fields["training.optimizer"]["default"] == prior:
        return
    flow, target = record["flow"], record["target"]
    nodes = {n["id"]: n for n in flow["nodes"]}
    edges = flow["edges"]
    link = next((e for e in edges if e["target"] == target and e["port"] == "optimizer"), None)
    if link:
        parent = nodes[link["source"]]
        if "training.optimizer" in parent["params"] or any(
            e["target"] == parent["id"] and e["port"] == "value"
            and "training.optimizer" in nodes[e["source"]]["params"] for e in edges
        ):
            return
        if not any(e is not link and e["source"] == parent["id"] for e in edges):
            parent["params"]["training.optimizer"] = prior
            return
        # An optimizer may also feed a different base model on another branch.
        block = dict(parent, id=uuid.uuid4().hex, params=dict(parent["params"]))
        edges.extend([dict(e, target=block["id"]) for e in edges if e["target"] == parent["id"]])
        link["source"] = block["id"]
    else:
        block = dict(id=uuid.uuid4().hex, kind="optimizer", version=1, params={})
        edges.append(dict(source=block["id"], target=target, port="optimizer", out="optimizer"))
    block["params"]["training.optimizer"] = prior
    anchor = nodes[target]
    _place(flow, block, anchor.get("x", 0) - 314, anchor.get("y", 0) + 385)


def _from_weights(flow, target):
    """A warm start replaces fresh initialization only on the derived branch."""
    modules = {"lora_init", "calibration"}
    fields = {key for name in modules for key in MODULES[name].fields}
    nodes = {n["id"]: n for n in flow["nodes"]}
    edges = flow["edges"]
    link = next(e for e in edges if e["target"] == target and e["port"] == "adapted")
    visited = set()
    while nodes[link["source"]]["kind"] == "train_stage":
        source = link["source"]
        require(source not in visited, "训练阶段不能循环连接")
        visited.add(source)
        if any(e["source"] == source and e is not link for e in edges):
            node = nodes[source]
            new_id = uuid.uuid4().hex
            _place(flow, dict(node, id=new_id), node.get("x", 0), node.get("y", 0) + 420)
            edges.extend([dict(e, target=new_id) for e in edges if e["target"] == source])
            link["source"] = new_id
            source = new_id
        link = next(e for e in edges if e["target"] == source and e["port"] == "adapted")
    adapter = nodes[link["source"]]
    source = adapter["id"]

    def initial(e):
        return (e["port"] in modules
                or e["port"] == "value" and bool(fields.intersection(nodes[e["source"]]["params"])))

    clean = {k: v for k, v in adapter["params"].items() if k not in fields}
    if any(e["source"] == source and e is not link for e in edges):
        # Keep the shared adapter, its values and all other branches unchanged.
        new_id = uuid.uuid4().hex
        clone = dict(adapter, id=new_id, params=clean)
        _place(flow, clone, adapter.get("x", 0), adapter.get("y", 0) + 420)
        edges.extend([dict(e, target=new_id) for e in edges if e["target"] == source and not initial(e)])
        link["source"] = new_id
    else:
        adapter["params"] = clean
        flow["edges"] = [e for e in edges if e["target"] != source or not initial(e)]


def derive(store, roots, key, kind="copy", asset=None, *, additional=None):
    record = store.snapshot(key)
    flow = record["flow"]
    target = record["target"]
    require(flow["format"] == 1, "原工作流版本不可编辑")
    name = record["config"]["output"]["name"]
    _pin_optimizer(record)
    replaced = kind == "weights" and record["config"].get("lora", {}).get("down_init", "kaiming") != "kaiming"
    if kind == "copy":
        note = "副本"
    else:
        extra = None
        if kind == "extend":
            row = store.get(key)
            require(type(additional) is int and 0 < additional <= 100000000 - row["plan"]["total_steps"],
                    "请指定有效的追加更新步数")
            extra = record["config"]["training"].get("extra_steps", 0) + additional
            kind = "state"
        start = make_start(store, roots, key, kind, asset, extra=extra)
        note = "接续" if kind == "state" else "权重初始化"
        if extra:
            note = f"追加 {additional} 步"
        old = {e["source"] for e in flow["edges"] if e["target"] == target and e["port"] == "initial"}
        flow["edges"] = [e for e in flow["edges"] if e["target"] != target or e["port"] != "initial"]
        used = {e["source"] for e in flow["edges"]}
        flow["nodes"] = [n for n in flow["nodes"] if n["id"] not in old - used]
        anchor = next(n for n in flow["nodes"] if n["id"] == target)
        if replaced:
            _from_weights(flow, target)
        _place(flow, start, anchor.get("x", 0) - 314, anchor.get("y", 0) + 385)
        flow["edges"].append({"source": start["id"], "target": target, "port": "initial", "out": kind})
    require(within_graph_limits(flow["nodes"], flow["edges"]), "创建历史草稿后超出画布限制")
    for k in ("view", "viewport"):
        flow.pop(k, None)
    flow.update(
        name=f"{name} · {note}",
        id=uuid.uuid4().hex,
        target=target,
        revision=1,
        from_run=key,
        engine=record["identity"]["engine"],
    )
    return {"flow": flow, "version_changed": record["identity"]["engine"] != __version__,
            "replaced_initialization": replaced}


def register(app, store, roots):
    from .history_delete import register as register_delete

    register_delete(app, store)

    @app.get("/api/v1/runs/{key}/recovery")
    def recovery(key: str):
        from .recovery import advise

        return advise(store, roots, key)

    @app.post("/api/v1/runs/{key}/derive")
    def create(key: str, body: dict):
        return derive(store, roots, key, body.get("mode", "copy"), body.get("asset"),
                      additional=body.get("additional"))
