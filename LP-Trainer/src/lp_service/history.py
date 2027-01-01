"""Create a new editable graph. Never reopen a historical output for writing."""

import uuid

from lp_trainer import __version__

from .assets import source
from .errors import require
from .resources import path_role


def make_start(store, roots, key, kind, asset):
    require(kind in ("state", "weights") and isinstance(asset, str), "请选择保存点或微调权重")
    group = "checkpoints" if kind == "state" else "exports"
    _, item, path = source(store, key, asset, (group,))
    if kind == "state":
        require(not item["inspect_only"], "该版本只支持查看保存点")
        require(item["step"] < store.get(key)["plan"]["total_steps"], "已达到目标，请使用导出权重初始化")
    field = "resume." + kind
    ref = roots.reference(path, path_role(field))
    origin = {
        "run_id": key,
        "asset": asset,
        "sha256": item["sha256"],
        "step": item["step"],
        "ema": item.get("ema", False),
    }
    return {"id": uuid.uuid4().hex, "kind": kind, "version": 1, "origin": origin, "params": {field: ref}}


def derive(store, roots, key, kind="copy", asset=None):
    record = store.snapshot(key)
    flow = record["flow"]
    target = record["target"]
    require(flow["format"] == 1, "原工作流版本不可编辑")
    name = record["config"]["output"]["name"]
    if kind == "copy":
        note = "副本"
    else:
        start = make_start(store, roots, key, kind, asset)
        note = "接续" if kind == "state" else "权重初始化"
        old = {e["source"] for e in flow["edges"] if e["target"] == target and e["port"] == "initial"}
        flow["edges"] = [e for e in flow["edges"] if e["target"] != target or e["port"] != "initial"]
        used = {e["source"] for e in flow["edges"]}
        flow["nodes"] = [n for n in flow["nodes"] if n["id"] not in old - used]
        anchor = next(n for n in flow["nodes"] if n["id"] == target)
        x = anchor.get("x", 0) - 314
        y = anchor.get("y", 0) + 385
        while any(
            abs(x - n.get("x", 0)) < 258 and n.get("y", 0) - 196 < y < n.get("y", 0) + 225
            for n in flow["nodes"]
        ):
            y += 230
        start.update(x=x, y=y)
        flow["nodes"].append(start)
        flow["edges"].append({"source": start["id"], "target": target, "port": "initial", "out": kind})
    require(len(flow["nodes"]) <= 1000 and len(flow["edges"]) <= 4000, "添加起点后超出画布限制")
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
    return {"flow": flow, "version_changed": record["identity"]["engine"] != __version__}


def register(app, store, roots):
    @app.post("/api/v1/runs/{key}/derive")
    def create(key: str, body: dict):
        return derive(store, roots, key, body.get("mode", "copy"), body.get("asset"))
