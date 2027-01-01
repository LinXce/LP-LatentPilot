"""Bind an idempotent, checked execution to a fresh output at dispatch time."""

import copy
import json
from pathlib import Path

import tomli_w

from lp_trainer import __version__, config
from lp_trainer.files import UserError, atomic_file, fingerprint, plain_path, write_json
from lp_trainer.plan import uses_tokens
from lp_trainer.run import reserve

from .acceleration import freeze
from .compiler import compile_branch
from .errors import Problem, require
from .graph import identifier
from .processes import job
from .resources import Roots
from .run_management import estimate_seconds


def submit(store, checks, body):
    request = body.get("request_id")
    require(identifier(request) and len(request) >= 12, "需要唯一提交编号")
    try:
        digest = fingerprint(body)
    except (ValueError, RecursionError) as exc:
        raise Problem("提交数据格式错误") from exc
    if key := store.submitted(request, digest):
        return key
    check = checks.get(body.get("check_id"))
    record = _record(checks, check, body)
    return store.enqueue(request, digest, record, estimate=estimate_seconds(check["view"].get("forecast")))


def submit_batch(store, checks, body):
    """Admit local jobs together. A retry can recover the same IDs even after preflight expiry."""
    request, ids = body.get("request_id"), body.get("checks")
    require(set(body) == {"request_id", "checks"} and identifier(request) and len(request) >= 12,
            "批量提交需要唯一提交编号和预检编号列表")
    require(isinstance(ids, list) and 2 <= len(ids) <= 16 and all(identifier(k) for k in ids)
            and len(set(ids)) == len(ids), "请选择 2 到 16 项不同的批量预检")
    digest = "batch:" + fingerprint(body)
    if keys := store.submitted_batch(request, digest, len(ids)):
        return keys
    records = []
    estimates = []
    outputs = set()
    for index, key in enumerate(ids, 1):
        try:
            rec = checks.get(key)
            require("batch_flow" in rec, "请完成本地模型和数据集的批量预检")
            flow = json.loads(rec["batch_flow"])
            record = _record(checks, rec, {"flow": flow, "target": rec["view"]["target"]})
            name = record["config"]["output"]["name"].casefold()
            require(name not in outputs, "批量任务的输出名称必须各不相同")
            outputs.add(name)
            records.append(record)
            estimates.append(estimate_seconds(rec["view"].get("forecast")))
        except Problem as exc:
            raise Problem(f"第 {index} 项未通过，整批未入队。{exc}",
                          code=exc.info["code"], status=exc.status) from exc
    return store.enqueue_many(request, digest, records, estimates=estimates)


def _record(checks, rec, body):
    view = rec["view"]
    require(
        view["scope"] == "train" and view["state"] in ("ready", "download") and "identity" in rec,
        "请先完成所选训练任务的预检",
    )
    approved = view["state"] == "download"
    require(
        body.get("allow_download", False) is approved,
        "仅在明确授权本次缺件清单后才能下载" if approved else "本地模型齐全，无需下载权限",
    )
    flow = body.get("flow")
    require(isinstance(flow, dict) and identifier(flow.get("id")), "无效工作流编号")
    target = body.get("target")
    require(
        flow.get("target") == target == view["target"], "当前任务与预检目标不一致，请重新预检", status=409
    )
    decision = view.get("acceleration")
    flow = freeze(flow, decision)
    compiled = compile_branch(checks.roots, flow, target)
    require(not compiled.acceleration and compiled.key == rec["identity"]["config"],
            "生效配置已改变，请重新预检", status=409)
    plan = view.get("plan")
    if plan is not None:
        # Keep UI-only distributions out of durable queue records and status polls.
        plan = {key: value for key, value in plan.items() if key not in ("by_source", "by_resolution")}
    if plan is None:
        # The tokenizer can itself be one of the missing files. Never estimate
        # microbatches from image count alone, or acquire weights on submission.
        args = compiled.cfg["training"]
        require(approved and view.get("plan_pending") and uses_tokens(args),
                "训练计划不完整，请重新预检", status=409)
        epochs = args["max_epochs"]
        extra = args.get("extra_steps", 0)
        plan = {"pending": True, "total_steps": 0 if epochs else args["max_steps"] + extra,
                "total_epochs": 0 if extra else epochs, "steps_per_epoch": 0, "examples": 0, "batches": 0}
        if stages := args.get("stages"):
            plan["total_steps"] = (0 if any(r.get("max_epochs") for r in stages)
                                   else sum(r["max_steps"] for r in stages) + extra)
    record = dict(
        flow=flow,
        documents=1,
        target=target,
        identity=rec["identity"],
        native=compiled.native,
        config=compiled.cfg,
        plan=plan,
        sources=view["sources"],
        approved=approved,
        start_step=view.get("start_step", 0),
    )
    if decision:
        record["acceleration"] = decision
    return record


def recompile(home, record):
    if record["identity"]["engine"] != __version__:
        raise UserError("排队后引擎已更新，请重新预检")
    roots = Roots(home, existing=True)
    compiled = compile_branch(roots, record["flow"], record["target"])
    if compiled.key != record["identity"]["config"] or compiled.cfg != record["config"]:
        raise UserError("预检后的绑定或生效配置发生变化，请重新预检")
    return roots, compiled


def resolved(compiled, directory):
    raw = copy.deepcopy(compiled.raw)
    raw["output"].pop("parent")
    raw["output"]["directory"] = str(directory)
    return tomli_w.dumps(raw)


def allocate(store, key, record):
    _, compiled = recompile(store.home, record)
    folder = job(store.home, key)
    write_json(folder / "snapshot.json", record, replace=False)
    with atomic_file(folder / "portable.toml", replace=False) as tmp:
        tmp.write_text(compiled.native, encoding="utf8", newline="\n")
    directory = reserve(compiled.cfg["output"], False)
    with atomic_file(folder / "config.toml", replace=False) as tmp:
        tmp.write_text(resolved(compiled, directory), encoding="utf8", newline="\n")
    return directory


def verify_config(store, key, record, directory):
    roots, compiled = recompile(store.home, record)
    parent = Path(compiled.cfg["output"]["parent"])
    require(parent == directory.parent and plain_path(directory).is_dir(), "本次输出目录不再可用")
    file = plain_path(job(store.home, key) / "config.toml")
    require(file.read_text(encoding="utf8") == resolved(compiled, directory), "启动配置与快照不匹配")
    expected = copy.deepcopy(compiled.cfg)
    expected["output"].update(directory=str(directory), parent="")
    require(config.load(file) == expected, "运行参数与预检参数不一致")
    return roots, file
