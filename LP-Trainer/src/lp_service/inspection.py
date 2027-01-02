"""A check never acquires a model, imports torch, reserves output or starts training."""

from dataclasses import asdict
from datetime import date
from pathlib import Path

from lp_trainer import __version__
from lp_trainer.components.memory import preview_schedule
from lp_trainer.components.registry import REGISTRY
from lp_trainer.data import SubsetError
from lp_trainer.data.exposures import batch_detail
from lp_trainer.data.report import summarize
from lp_trainer.data.samples import measure_captions, scan, tag_digest
from lp_trainer.data.size import SIZE_FIELDS, active_size
from lp_trainer.files import UserError, sha256
from lp_trainer.host_memory import available_host_bytes
from lp_trainer.identity import actual_hashes, input_identity
from lp_trainer.kernels.hardware import fp8_gemm, native_bf16, nvfp4_backward, nvfp4_forward
from lp_trainer.kernels.registry import allows, candidates
from lp_trainer.models.inventory import verification_reader
from lp_trainer.models.scope import limited_to
from lp_trainer.plan import training_plan, uses_tokens
from lp_trainer.validation import adapter_digests, preflight, resume_digest

from . import acceleration, acceleration_history, batch_history, devices
from .compiler import apply_measurement, located, subset_problem
from .projection_choices import validate_projection_headers
from .resources import authorized


def model_identity(plan):
    return {
        "repo": plan.repo["id"],
        "revision": plan.repo["revision"],
        "files": {k: [str(p) for p in v] for k, v in plan.sources.items()},
        "missing": {k: {"path": str(p), **plan.repo["files"][k]} for k, p in plan.missing.items()},
    }


def check_plan(identity, plan, approved):
    """Revalidate before acquisition, including any changed local part of a partial plan."""
    expected = identity["model"]
    found = model_identity(plan)
    original = expected["missing"]
    subset = all(original.get(k) == v for k, v in found["missing"].items())
    if not subset or any(expected[k] != found[k] for k in ("repo", "revision", "files")):
        raise UserError("模型来源或缺件范围发生变化，请重新预检")
    if plan.missing:
        if not approved or plan.strict:
            raise UserError("未获本次补件授权或当前为离线模式")
        for path, digest in identity["hashes"].items():
            if sha256(Path(path)) != digest:
                raise UserError("补件前本地模型内容发生变化，请重新预检")


def check_data(identity, samples, tags):
    if input_identity(samples, tags) != identity["data"]:
        raise UserError("预检后数据、图像或文本标签发生变化，请重新预检")


def check_inputs(identity, checked):
    """Runs inside the first stage on the exact hashes that will enter resolved.json."""
    hashes = actual_hashes(checked.parts)
    if any(hashes.get(p) != digest for p, digest in identity["hashes"].items()):
        raise UserError("预检后模型内容发生变化，请重新预检")
    check_data(identity, checked.samples, checked.manifest["tag_csv"])
    if checked.adapter_sources != identity.get("adapter_sources"):
        raise UserError("预检后微调初始化文件发生变化，请重新预检")
    if checked.resume_source != identity["resume"]:
        raise UserError("预检后恢复来源发生变化，请重新预检")


def _model_check(selection, cfg, plan, result, identity, emit, check):
    from lp_trainer.models.projection_storage import report

    info = plan.summary()
    result["models"] = info
    info["sizes"] = {name: plan.repo["files"][name]["size"] for name in plan.missing}
    identity["model"] = model_identity(plan)
    if plan.missing:
        result["state"] = "download"
        if info["offline"]:
            result.update(state="blocked", reason="严格离线，需在本机补齐模型")
        elif info["max_download_gib"] and info["download_bytes"] > info["max_download_gib"] * 2**30:
            result.update(state="blocked", reason="缺件总大小超出下载上限")
        if result["state"] == "download":
            pending = set(plan.missing.values())
            existing = {p for group in plan.sources.values() for p in group if p not in pending}
            identity["hashes"] = {}
            reader = verification_reader(emit, sum(file.stat().st_size for file in existing))
            for file in existing:
                check()
                identity["hashes"][str(file)] = reader(file)
        return
    if result["scope"] == "model":
        parts = selection.model.resolve(cfg["model"], full=True, acquire=False, emit=emit, plan=plan)
        if profile := report(parts.get("transformer", {}), text=parts.get("text_encoder")):
            info["projections"] = profile
        identity["hashes"] = actual_hashes(parts)
        return
    checked = preflight(cfg, verify_files=True, emit=emit, model_plan=plan, check=check, token_report=True,
                        layer_report=result["scope"] in ("train", "plan_preview"))
    if profile := report(checked.parts.get("transformer", {}), cfg, text=checked.parts.get("text_encoder")):
        info["projections"] = profile
    identity.update(
        hashes=actual_hashes(checked.parts),
        resume=checked.resume_source, adapter_sources=checked.adapter_sources,
        data=input_identity(checked.samples, checked.manifest["tag_csv"]),
    )
    result.update(
        dataset=summarize(checked.samples, cfg["data"], previews=True),
        plan=batch_detail(cfg["training"], checked.samples, checked.plan,
                          checked.state["step"] if checked.state else 0, check),
        token_stats=checked.token_stats,
        targets=checked.target_count,
        estimates=checked.estimates,
        start_step=checked.state["step"] if checked.state else 0,
    )
    if result["scope"] == "train" and checked.manifest:
        from .forecasts import cache_space

        try:
            result["encoding_cache"] = cache_space(selection.model, checked)
        except (KeyError, TypeError, AttributeError, ArithmeticError):
            # Future encoders may have different cache layouts. Never block preflight.
            pass
    return checked


def _training_card(cfg, decision):
    """Re-use the planner's reading, or check manual and resumed runs without retuning."""
    if cfg["runtime"]["device"] != "cuda":
        return None
    if decision and not cfg.get("resume", {}).get("state"):
        card = decision.get("machine")
    else:
        card = devices.accelerator()
    capability = (card or {}).get("capability")
    if capability and allows(cfg, "fp8_gemm") and not fp8_gemm(capability):
        raise UserError("runtime.fp8_gemm 需要 SM 8.9 及以上显卡，请关闭「FP8 矩阵乘法」后重新预检")
    if capability and allows(cfg, "grouped_gemm") and not native_bf16(capability):
        raise UserError("runtime.grouped_gemm 需要 SM 8.0 及以上显卡，请关闭「分组 INT8 矩阵乘法」后重新预检")
    if capability and allows(cfg, "nvfp4_forward") and not nvfp4_forward(capability):
        raise UserError("runtime.nvfp4_forward 需要 SM 12.0 或 12.1，请关闭「NVFP4 补偿前向」后重新预检")
    if capability and allows(cfg, "nvfp4_backward") and not nvfp4_backward(capability):
        raise UserError("runtime.nvfp4_backward 当前显卡不支持 NVFP4 反向，请关闭该选项后重新预检")
    return card


def _inspect(roots, comp, scope, emit, check):
    cfg = comp.cfg
    selection = REGISTRY.resolve(cfg)
    inactive = set(SIZE_FIELDS) - {active_size(comp.sources)}
    inactive.update(("data.end_step", "data.end_epoch"))
    if cfg["data"].get("stages"):
        inactive.update((*SIZE_FIELDS, "data.bucket_step", "data.buckets"))
    else:
        inactive.add("data.stages")
    if not cfg["data"]["buckets"]:
        inactive.add("data.bucket_step")
    inactive.add("training.max_steps" if cfg["training"]["max_epochs"] else "training.max_epochs")
    if cfg["training"].get("stages"):
        inactive.update(("training.max_steps", "training.max_epochs"))
    else:
        inactive.update(("training.stages", "training.stage_optimizer"))
    if not cfg.get("lora", {}).get("dora"):
        inactive.update(("lora.dora_lr_ratio", "output.dora_format"))
    if not cfg["data"].get("slider_protect"):
        inactive.update(("data.slider_protect", "data.slider_protect_weight"))
    origins = {
        k: comp.sources.get(
            k,
            "service"
            if k.split(".")[0] in comp.raw and "." in k and k.split(".")[1] in comp.raw[k.split(".")[0]]
            else "default",
        )
        for k in comp.branch.fields if k not in inactive
    }
    result = dict(
        state="ready",
        scope=scope,
        sources={**origins, **{k: v for k, v in comp.sources.items() if k not in inactive}},
        signature=comp.key,
        target=comp.branch.target,
        effective=cfg,
    )
    identity = dict(config=comp.key, engine=__version__)
    if scope == "train":
        card = _training_card(cfg, comp.acceleration)
        output = cfg["output"]
        preview = f"{output['name']}-{date.today():%Y%m%d}-NNN"
        result.update(native=comp.native, preview=str(Path(output["parent"]) / preview))
    transformer = checked = None
    if scope not in ("dataset", "preview", "statistics"):
        guard = None
        runtime = cfg.get("runtime", {})
        if scope == "train" and (runtime["compute_mode"] == "fast_int8"
                                 or runtime.get("fp8_gemm", "off") != "off" or runtime.get("nvfp4_forward")
                                 or runtime.get("grouped_gemm", "off") != "off"):
            def guard(parts):
                check()
                validate_projection_headers(comp, parts)

        with limited_to(authorized(roots), check_headers=guard):
            plan = selection.model.plan(cfg["model"])
            if guard and plan.missing:
                # A missing text encoder must not trigger a multi-GB download
                # when the local transformer already contradicts the request.
                files = plan.sources.get("transformer")
                if files and not set(files).intersection(plan.missing.values()) and all(p.is_file() for p in files):
                    guard({"transformer": selection.model.inspect_transformer(files)})
            checked = _model_check(selection, cfg, plan, result, identity, emit, check)
            if checked:
                transformer = checked.parts.get("transformer")
    if scope != "model" and "dataset" not in result:
        tags = tag_digest(cfg["data"])
        rows = scan(cfg["data"], stride=selection.model.stride, check=check)
        result["dataset"] = summarize(rows, cfg["data"], previews=True)
        args = cfg["training"]
        if scope == "statistics" and not cfg["data"].get("stages"):
            # This node only connects to data, batch and (optionally) model.
            # It has no training duration. Never borrow the engine's default
            # update count to make a "whole run" projection.
            args = {**args, "max_epochs": 1, "max_steps": 0, "extra_steps": 0}
        if scope == "statistics" and comp.branch.groups["model"]:
            with limited_to(authorized(roots)):
                assets = selection.model.plan(cfg["model"])
                files = assets.sources.get("tokenizer", [])
                if not files or any(not p.is_file() for p in files):
                    raise UserError("model.tokenizer 本机缺少分词器，统计不会下载文件")
                tokenizer = {"files": [{"path": str(p)} for p in files]}
                result["token_stats"], _ = measure_captions(
                    selection.model, cfg, {"tokenizer": tokenizer}, rows, report=True, check=check)
        if uses_tokens(args) and "text_tokens" not in rows[0]:
            if scope == "statistics":
                raise UserError("Token 批次需要底模组件提供本地分词器，请连接底模")
            result["plan_pending"] = "模型补齐后才能核对基于 Token 的批次计划"
        else:
            plan = training_plan(args, rows)
            result["plan"] = (batch_detail(args, rows, plan, check=check)
                              if scope in ("train", "statistics", "plan_preview") else asdict(plan))
        if scope == "preview":
            from .preview import thumbnails

            result["examples"] = thumbnails(rows, check)
        identity.update(data=input_identity(rows, tags), resume=resume_digest(cfg),
                        adapter_sources=adapter_digests(cfg, selection))
    if scope == "plan_preview" and result["state"] == "download":
        result.update(state="blocked", reason="计划预览不下载模型，请先用训练预检补齐缺件")
    if scope == "train":
        if result.get("plan", {}).get("by_resolution"):
            from .forecasts import bucket_signature

            identity["buckets"] = bucket_signature(result["plan"]["by_resolution"])
        if comp.acceleration:
            if result["state"] == "ready":
                # Only trusted, verified model/data digests can unlock a stored
                # measurement. Re-price the workspace of measured MOSS operators
                # using the verified metadata, never re-reading model weights.
                acceleration_history.select(roots.home, comp, identity)
                apply_measurement(roots, comp)
                cfg = comp.cfg
                from lp_trainer.kernels.registry import MOSS_OPTIONS
                from lp_trainer.tuning import MOSS_TRANSFERS

                changes = (comp.acceleration.get("evidence") or {}).get("changes", {})
                if checked is not None and changes.keys() & (*MOSS_TRANSFERS, *MOSS_OPTIONS):
                    layout = selection.layout(cfg, checked.parts)
                    result["estimates"].update(selection.estimate(
                        cfg, checked.parts, checked.samples, layout, tokens=(checked.token_stats or {}).get("longest")))
            decision = dict(comp.acceleration, machine=card)
            acceleration.describe_operators(decision, cfg, transformer, result.get("estimates"))
            result.update(acceleration=decision, effective=cfg, native=comp.native, signature=comp.key)
            result["sources"].update({k: v for k, v in comp.sources.items() if k not in inactive})
            identity["config"] = comp.key
        else:
            # Manual and legacy workflows still need an explanation. Do not
            # synthesize an automatic decision or change their frozen values.
            result["operator_candidates"] = candidates(
                cfg, transformer, result.get("estimates"), capability=(card or {}).get("capability"))
        for kind in ("state", "weights"):
            if comp.branch.groups.get(kind):
                origin = comp.branch.groups[kind][0].get("origin")
                if origin and origin["sha256"] != (identity.get("resume") or {}).get(kind):
                    raise UserError("所选保存点或权重已被替换，请重新选择")
                result["initial"] = {"mode": kind, "origin": origin, "digest": identity.get("resume")}
    estimates = result.get("estimates")
    if scope in ("train", "plan_preview") and estimates and "schedule" in estimates:
        runtime = cfg["runtime"]
        host = (available_host_bytes() if scope == "train" and runtime["device"] == "cuda"
                and runtime.get("weight_prefetch") != "off" and not runtime.get("low_vram") else None)
        estimates["schedule"] = preview_schedule(cfg, estimates, card if scope == "train" else None,
                                                 host=host, model=selection.model, part=transformer)
    if scope == "train" and checked and comp.branch.groups.get("runtime") and result["state"] == "ready":
        if offer := batch_history.select(roots.home, cfg, checked, card, identity, comp.acceleration, check):
            result["batch_offer"] = offer
    return result, identity


def inspect_branch(roots, comp, scope="train", emit=lambda *a, **kw: None, check=lambda: None):
    try:
        return _inspect(roots, comp, scope, emit, check)
    except SubsetError as exc:
        raise subset_problem(comp.branch, exc, comp.sources) from exc
    except (UserError, OSError) as exc:
        raise located(comp.branch, str(exc), comp.sources) from exc
