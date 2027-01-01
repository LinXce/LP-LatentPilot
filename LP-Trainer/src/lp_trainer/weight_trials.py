"""Offline inference-only comparisons with shared text features, model and initial noise."""

import math
from pathlib import Path

from .components.registry import REGISTRY
from .config_fields import fields_for, parse_value, validate_prompt_rows
from .files import UserError, plain_path, sha256
from .identity import snapshot_defaults


def options(cfg, form):
    fields = fields_for(REGISTRY.resolve(cfg))
    sample = dict(cfg["sample"])
    allowed = {"prompts", "negative_prompt", "seed", "steps", "guidance"}
    if type(form) is not dict or set(form) != allowed:
        raise UserError("请明确提供提示词、尺寸、负向提示词、种子、步数和引导系数")
    for name, value in form.items():
        key = "sample." + name
        sample[name] = parse_value(key, fields[key], value)
    rows = sample["prompts"]
    if not 1 <= len(rows) <= 64 or not all(isinstance(row, dict) for row in rows):
        raise UserError("每条提示词都需要指定图像尺寸，一次可比较 1 到 64 条")
    validate_prompt_rows(rows, fields["sample.width"], fields["sample.height"])
    if ("\0" in sample["negative_prompt"] or len(sample["negative_prompt"]) > 16384
            or any(len(row["prompt"]) > 16384 for row in rows)):
        raise UserError("提示词过长或包含非法字符")
    if sample["seed"] + len(rows) - 1 > 2**32 - 1:
        raise UserError("最后一条提示词的种子超出范围，请减小起始种子")
    return {**sample, "at_start": False, "at_end": False, "every_epochs": 0, "every_steps": 0, "use_ema": False}


def combinations(assets, strengths, baseline, prompts, *, max_key=128):
    # A single base-model sample never resolves or initializes an exported adapter.
    # Empty selections in any other plan remain invalid.
    if assets == [] and strengths == [] and baseline is True and prompts == 1:
        return [{"asset": "", "strength": 0}]
    if (type(assets) is not list or not 1 <= len(assets) <= 64
            or not all(type(k) is str and 0 < len(k) <= max_key for k in assets) or len(set(assets)) != len(assets)):
        raise UserError("请勾选有效且不重复的权重")
    if (type(strengths) is not list or not 1 <= len(strengths) <= 64 or type(baseline) is not bool
            or not all(type(s) in (float, int) and 0 < abs(s) <= 100 and math.isfinite(s) for s in strengths)
            or len(set(strengths)) != len(strengths)):
        raise UserError("强度须为不重复的非零数字，绝对值不超过 100。请单独勾选底模对照")
    count = (len(assets) * len(strengths) + int(baseline)) * prompts
    if count > 64:
        raise UserError(f"本次会生成 {count} 张，超过单次 64 张，请分批对比")
    return ([{"asset": "", "strength": 0}] if baseline else []) + [
        {"asset": file, "strength": value} for file in assets for value in strengths
    ]


def render(cfg, parts, directory, request, emit):
    import torch

    from .preview_inputs import PreviewReader
    from .run import Run
    from .runtime import select_device

    cfg = snapshot_defaults(cfg)
    sample = options(cfg, request["sample"])
    # No optimizer, dataset scan or training cache. Only the sampling resolutions
    # and the longest encoded condition contribute to the placement calculation.
    training = {**cfg["training"], "batch_size": 1, "max_batch_tokens": 0,
                "dynamic_batch_size": False, "token_bucketing": False}
    cfg = {**cfg, "sample": sample, "training": training, "resume": {"state": "", "weights": ""}}
    rows = [{"bucket": [row["width"], row["height"]], "repeats": 1} for row in sample["prompts"]]
    run = Run(directory, directory.name, cfg, parts, {"samples": rows}, directory / "control")
    device = select_device(cfg)
    torch.manual_seed(sample["seed"])
    issue = ""

    def publish(kind, **values):
        nonlocal issue
        if kind == "sample":
            emit("image", **values)
        elif kind == "sample_error":
            issue = values["message"][:400]
        elif kind == "sample_progress":
            emit("drawing", iteration=values["iteration"], iterations=values["iterations"])

    run.emit = publish
    emit("encoding")
    reader = PreviewReader(run, sample, device)
    run.inputs["conditions"] = reader.conditions
    longest = max(row["text_tokens"] for row in reader.conditions.values())
    if device.type == "cuda":
        torch.cuda.empty_cache()
    emit("loading")
    if request.get("local"):
        return _local(run, reader, device, longest, request, lambda: issue)
    session, adapter = run.selection.build(run, device, tokens=longest)
    original = [(layer, layer.scale) for layer in adapter.targets.values()]
    loaded = None
    for slot, variant in enumerate(request["variants"], 1):
        asset = variant["asset"]
        item = request["weights"].get(asset, {})
        if asset and asset != loaded:
            file = plain_path(Path(item["path"]))
            if sha256(file) != item["sha256"]:
                raise UserError("选择的权重已变化，请重新检查")
            adapter.initialize(file)
            loaded = asset
        # Always scale the original delta. Never scale an already scaled tensor.
        for layer, scale in original:
            layer.scale = scale * variant["strength"]
        run.resources["trial"] = {**variant, "source_run": request["run"], "step": item.get("step", 0),
                                  "ema": bool(item.get("ema")), "sha256": item.get("sha256")}
        if session.preview(reader, slot, 0):
            raise UserError(issue or "对比采样失败")


def _local(run, reader, device, tokens, request, error):
    from .methods.sample_projection import LocalWeights
    from .sample_weights import count_elements

    # Allocate for the largest single delta. No training adapter, data scan or optimizer.
    weights = request["weights"]
    count = max((count_elements(w["checked"]) for w in weights.values()), default=0)
    run.resources = run.component.estimate(run.cfg, run.parts, run.inputs["samples"], count, tokens)
    session = run.component.build(run, device)
    selected = LocalWeights(session.model, device, run.cfg["training"]["precision"])
    for slot, variant in enumerate(request["variants"], 1):
        key = variant["asset"]
        item = weights.get(key, {})
        selected.select(key, item, variant["strength"])
        run.resources["trial"] = {"asset": item.get("name", ""), "strength": variant["strength"],
                                  "source_run": "", "adapter": item.get("adapter", "base"),
                                  "step": item.get("step", 0), "ema": bool(item.get("ema")),
                                  "sha256": item.get("sha256")}
        if session.preview(reader, slot, 0):
            raise UserError(error() or "本地采样失败")
