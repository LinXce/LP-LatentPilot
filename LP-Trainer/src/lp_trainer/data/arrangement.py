"""Data windows refer to the already authorized data sources by one-based index.

A stage ends after an optimizer update or a complete pass through its own
data. It does not reset the optimizer, LR, EMA, RNG or checkpoint cadence.
"""

from collections import Counter
from itertools import groupby
from pathlib import Path

from ..files import UserError
from . import SubsetError
from .size import SIZE_FIELDS, active_size, bucket_stride

MAX_STAGES = 32
SIZES = tuple(k.split(".")[1] for k in SIZE_FIELDS)
PROCESSING = (*SIZES, "buckets", "bucket_step")
ENDPOINTS = ("end_step", "end_epoch")


def endpoint(row):
    """Windows are contiguous. Only the inclusive last step or epoch is stored."""
    return "end_epoch" if "end_epoch" in row else "end_step"


def view(data, stage):
    """Build ordinary dataset settings without recursively embedding stages."""
    settings = {k: v for k, v in data.items() if k not in (*SIZES, "stages")}
    settings.update((k, stage[k]) for k in PROCESSING if k in stage)
    if data["subsets"]:
        settings["subsets"] = [data["subsets"][i - 1] for i in stage["sources"]]
    return settings


def normalize(data, fields, stride):
    from ..config_fields import parse_value

    rows = data.get("stages")
    if not rows:
        # Preserve the resolved shape and identity of pre-arrangement runs.
        data.pop("stages", None)
        return
    if len(rows) > MAX_STAGES:
        raise UserError(f"data.stages 最多支持 {MAX_STAGES} 个数据集阶段")
    if data.get("slider_mode") in ("text", "paired"):
        raise UserError("data.stages 数据集排布仅可接入普通数据集，不能与 Slider LoRA 混用")
    count = len(data["subsets"]) or 1
    used = set()
    previous = 0
    unit = None
    result = []
    for index, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict) or row.keys() - {*ENDPOINTS, "sources", *PROCESSING}:
                raise UserError("只允许结束步数或轮次、数据集序号和分辨率、分桶设置")
            if len(row.keys() & set(ENDPOINTS)) != 1:
                raise UserError("end_step 与 end_epoch 必须且只能设置一个")
            if unit and unit != endpoint(row):
                raise UserError("同一数据集排布不能混用步数和轮次")
            unit = endpoint(row)
            key = "training.max_epochs" if unit == "end_epoch" else "training.max_steps"
            end = parse_value(unit, fields[key], row[unit])
            if end <= previous:
                raise UserError("结束轮次必须递增且不能重复" if unit == "end_epoch" else "结束步数必须递增且不能重复")
            sources = row.get("sources", list(range(1, count + 1)))
            if (not isinstance(sources, list) or not sources
                    or any(type(i) is not int or not 1 <= i <= count for i in sources)
                    or len(set(sources)) != len(sources)):
                raise UserError(f"sources 需为 1～{count} 之间不重复的数据集序号")
            active_size({"data." + k for k in row})
            options = {k: parse_value("data." + k, fields["data." + k], row[k])
                       for k in PROCESSING if k in row}
            if not options.keys() & set(SIZES):
                options.update((k, data[k]) for k in SIZES if k in data)
            options.setdefault("buckets", data["buckets"])
            options.setdefault("bucket_step", data["bucket_step"])
            bucket_stride(options, stride)
            if not options["buckets"]:
                options["bucket_step"] = 0
            result.append({unit: end, "sources": sources, **options})
            used.update(sources)
            previous = end
        except UserError as exc:
            raise UserError(f"data.stages 第 {index} 段 {exc}") from exc
    if len(used) != count:
        raise UserError("data.stages 存在未使用的数据集，请核对 sources")
    data["stages"] = result


def duration(data, training, items):
    if not (rows := data.get("stages")):
        return
    unit = endpoint(rows[-1])
    end = rows[-1][unit]
    phases = training["stages"]
    if unit == "end_epoch":
        if "training.max_steps" in items or any(not stage.get("max_epochs") for stage in phases):
            raise UserError("data.stages 按轮次切换，训练时长请使用轮次而非步数")
        if phases:
            if sum(stage["max_epochs"] for stage in phases) != end:
                raise UserError(f"training.stages 总轮次需与数据集排布的结束轮次 {end} 一致")
        elif "training.max_epochs" in items and training["max_epochs"] != end:
            raise UserError(f"training.max_epochs 需与数据集排布的结束轮次 {end} 一致")
        else:
            training["max_epochs"] = end
        return
    if training["max_epochs"] or any(stage.get("max_epochs") for stage in phases):
        raise UserError("data.stages 按更新步数切换，训练时长请使用步数而非轮次")
    if phases:
        if sum(stage["max_steps"] for stage in phases) != end:
            raise UserError(f"training.stages 总步数需与数据集排布的结束步数 {end} 一致")
    elif "training.max_steps" in items and training["max_steps"] != end:
        raise UserError(f"training.max_steps 需与数据集排布的结束步数 {end} 一致")
    else:
        training["max_steps"] = end


def groups(samples):
    """Sequential slices, no copying of image payloads or reordering of indices."""
    for end, rows in groupby(samples, key=lambda row: row.get("data_end")):
        yield end, list(rows)


def scan(data, stride, check):
    from .holdout import partition
    from .samples import prepare_images, scan_originals

    originals = []
    directories = [Path(row["directory"]) for row in data["subsets"] or [data]]
    uses = Counter(directories[n - 1] for stage in data["stages"] for n in stage["sources"])
    metadata = {path: {} for path, count in uses.items() if count > 1}
    for i, stage in enumerate(data["stages"], 1):
        try:
            rows = scan_originals(view(data, stage), stride=stride, check=check, metadata=metadata)
        except SubsetError as exc:
            index = stage["sources"][exc.index] - 1
            raise SubsetError(index, exc.field.removeprefix("data."), f"data.stages 第 {i} 段 {exc}") from exc
        except UserError as exc:
            raise UserError(f"data.stages 第 {i} 段 {exc}") from exc
        unit = endpoint(stage)
        for row in rows:
            # Stable batch-group key. The actual step range depends on each
            # candidate batch size and is calculated later by window_plan.
            row["data_end"] = stage[unit]
            if unit == "end_epoch":
                row["data_by_epoch"] = True
        originals.extend(rows)
        for source in stage["sources"]:
            folder = directories[source - 1]
            uses[folder] -= 1
            if not uses[folder]:
                metadata.pop(folder, None)

    # A source can participate in different mixtures (A, then A+B). Assign
    # each image hash one role before expanding stage-specific crops or repeats.
    split = partition(originals, data)
    del originals
    result = []
    for i, (stage, (_, rows)) in enumerate(zip(data["stages"], groups(split), strict=True), 1):
        try:
            result.extend(prepare_images(view(data, stage), rows))
        except UserError as exc:
            raise UserError(f"data.stages 第 {i} 段 {exc}") from exc
    return result
