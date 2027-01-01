"""Lightweight parent-side checks of the handoff between isolated processes."""

from pathlib import Path

from .data.sliders import cache_items
from .files import UserError, plain_path, read_json, sha256, write_json
from .plan import exports_ema, training_plan


def verify_stage(run, stage):
    """An exit code alone cannot prove that the expected worker ran."""
    if stage != "train":
        kind = stage.removeprefix("cache-")
        path = plain_path(run.directory / "cache" / kind / "index.json")
        if not path.is_file():
            raise UserError(f"{stage} 正常退出但缺少缓存索引")
        index = read_json(path)
        items = cache_items(run.inputs, kind)
        if (index.get("run_id") != run.run_id or index.get("items") != len(items)
                or index.get("keys") != sorted({sample[kind] for sample in items})):
            raise UserError(f"{stage} 的任务编号或缓存索引不匹配")
        return

    result = plain_path(run.directory / "result.json")
    if not result.is_file():
        raise UserError("训练进程正常退出但没有生成结果记录")
    info = read_json(result)
    args = run.cfg["training"]
    target = training_plan(args, run.inputs["samples"]).total_steps
    if (info.get("run_id") != run.run_id or info.get("status") != "completed"
            or info.get("saved") is not args.get("checkpoint_at_end", True) or info.get("step") != target
            or any(info.get(k) != v for k, v in run.selection.ids.items())):
        raise UserError("训练结果的任务身份、步数或保存状态不一致")
    if info["saved"]:
        _verify_checkpoint(run, args, target)
    outputs = info.get("exports")
    if not isinstance(outputs, list) or len(outputs) != (2 if exports_ema(run.cfg) else 1):
        raise UserError("缺少最终权重导出清单")
    seen = set()
    for name in outputs:
        if not isinstance(name, str) or Path(name).is_absolute():
            raise UserError("最终权重导出路径无效")
        path = plain_path(run.directory / name)
        if (not path.is_relative_to(run.directory) or not path.is_file()
                or not path.stat().st_size or path in seen):
            raise UserError(f"最终权重缺失或重复 {name}")
        seen.add(path)


def _verify_checkpoint(run, args, target):
    folder = plain_path(run.directory / "checkpoints" / f"step_{target:08d}")
    manifest = read_json(plain_path(folder / "manifest.json"))
    if (manifest.get("run_id") != run.run_id or manifest.get("step") != target
            or manifest.get("optimizer_name") != args["optimizer"]
            or manifest.get("ema") is not bool(args["ema_window"])):
        raise UserError("最终保存点记录与任务不匹配")
    from .checkpoint import payloads
    from .plan import exports_comfy

    expected_files = payloads(args["optimizer"], bool(args["ema_window"]), exports_comfy(run.cfg))
    entries = manifest.get("files")
    if not isinstance(entries, dict) or set(entries) != set(expected_files):
        raise UserError("最终保存点文件清单不符")
    for file in expected_files:
        path = plain_path(folder / file)
        entry = entries[file]
        expected = entry.get("size") if isinstance(entry, dict) else None
        if (type(expected) is not int or expected <= 0 or not path.is_file()
                or path.stat().st_size != expected):
            raise UserError(f"最终保存点文件缺失或不完整 {file}")


def acknowledge_stage(run, stage):
    """Only successful, verified workers can complete a manager handoff."""
    verify_stage(run, stage)
    if stage == "train":
        result = run.directory / "result.json"
    else:
        result = run.directory / "cache" / stage.removeprefix("cache-") / "index.json"
    receipt = {"v": 1, "stage": stage, "run_id": run.run_id,
               "sha256": sha256(plain_path(result)), **run.selection.ids}
    write_json(plain_path(run.control / f"{stage}.done.json"), receipt, replace=False)
