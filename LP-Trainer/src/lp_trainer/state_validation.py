"""Static checkpoint validation without torch, CUDA, or loading parameter arrays."""

import math
import random
import re

from safetensors import SafetensorError, safe_open

from .files import UserError, validate_name
from .optimizer_spec import muon_precisions, prodigy_progress, slot_layout


def validate_cursor(state):
    validate_name(state.get("run_id"), "run_id")
    if any(type(state.get(k)) is not int or state[k] < 0 for k in ("epoch", "offset")):
        raise UserError("保存点的数据游标无效")
    params = state.get("params")
    if (not isinstance(params, list) or not params
            or not all(isinstance(k, str) and k for k in params) or len(set(params)) != len(params)):
        raise UserError("保存点的参数列表缺失或重复")
    active = set(params)
    if "stage_updates" in state:
        counts = state["stage_updates"]
        if (not isinstance(counts, dict) or not counts or not set(counts) <= active
                or any(type(n) is not int or not 0 < n <= state["step"] for n in counts.values())):
            raise UserError("保存点的阶段参数更新清单无效")
        active = set(counts)
    group = state.get("optimizer")
    lr = group.get("lr") if isinstance(group, dict) else None
    if (type(lr) not in (int, float) or not math.isfinite(lr) or lr < 0
            or not isinstance(state.get("schedule"), str)):
        raise UserError("保存点的优化器或学习率无效")
    if "optimizer_groups" in state or "lr_scale" in group:
        groups = state.get("optimizer_groups")
        if not isinstance(groups, list) or not groups:
            raise UserError("保存点缺少优化器分组")
        seen = set()
        for entry in groups:
            if (not isinstance(entry, dict) or not isinstance(entry.get("params"), list)
                    or not entry["params"] or not all(isinstance(p, str) for p in entry["params"])
                    or any(type(entry.get(k)) not in (int, float) or not math.isfinite(entry[k])
                           or entry[k] < 0 for k in ("lr_scale", "lr"))
                    or entry["lr_scale"] == 0 or len(set(entry["params"])) != len(entry["params"])
                    or seen.intersection(entry["params"])):
                raise UserError("保存点的优化器分组无效")
            seen.update(entry["params"])
        if seen != active or group != {k: v for k, v in groups[0].items() if k != "params"}:
            raise UserError("保存点的优化器分组与参数清单不一致")
    if (not isinstance(state.get("device"), str)
            or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", state["device"])
            or not isinstance(state.get("hardware"), str) or not state["hardware"]):
        raise UserError("保存点的设备信息不完整")
    try:
        version, rng, gaussian = state.get("python_random")
        if (type(version) is not int or version != random.Random.VERSION
                or not isinstance(rng, list) or not all(type(n) is int for n in rng)
                or (gaussian is not None and (type(gaussian) is not float or not math.isfinite(gaussian)))):
            raise ValueError
        random.Random(0).setstate((version, tuple(rng), gaussian))
    except (TypeError, ValueError, OverflowError) as exc:
        raise UserError("保存点的 Python 随机状态无效") from exc


def _shapes(path, expected, dtype="F32", step=None):
    try:
        with safe_open(path, framework="numpy") as tensors:
            if set(tensors.keys()) != set(expected):
                raise UserError(f"保存点张量清单不匹配 {path.name}")
            shapes = {}
            for key in tensors.keys():
                info = tensors.get_slice(key)
                shape = tuple(info.get_shape())
                precision = dtype[key] if isinstance(dtype, dict) else dtype
                if info.get_dtype() != precision or any(n <= 0 for n in shape):
                    raise UserError(f"保存点张量形状或精度无效 {path.name} {key}")
                if step is not None and key.endswith(".step"):
                    expected_step = step[key[:-5]] if isinstance(step, dict) else step
                    if shape or tensors.get_tensor(key).item() != expected_step:
                        raise UserError(f"保存点优化器更新次数不一致 {key}")
                shapes[key] = shape
            return shapes
    except SafetensorError as exc:
        raise UserError(f"保存点张量文件损坏 {path.name}") from exc


def validate_payloads(directory, names, kind, state):
    """Read all tensor headers, plus only the scalar optimizer counters."""
    validate_cursor(state)
    params = _shapes(directory / names[1], state["params"])
    if kind == "prodigy":
        prodigy_progress(state)
    if kind == "muon":
        modes = muon_precisions(state["optimizer"])
        if any(muon_precisions(entry) != modes for entry in state.get("optimizer_groups", ())):
            raise UserError("保存点 Muon 精度与优化器分组不一致")
    expected, dtypes = {}, {}
    for key, shape in params.items():
        if "stage_updates" in state and key not in state["stage_updates"]:
            continue
        for slot, (dtype, size) in slot_layout(kind, shape, state["optimizer"]).items():
            name = f"{key}.{slot}"
            expected[name], dtypes[name] = size, dtype
    if _shapes(directory / names[2], expected, dtypes, step=state.get("stage_updates", state["step"])) != expected:
        raise UserError("保存点优化器张量形状与训练参数不符")
    if state.get("ema") and _shapes(directory / names[4], params) != params:
        raise UserError("保存点 EMA 张量形状与训练参数不符")
    if state.get("dora_comfy"):
        modes = ("raw.", "ema.") if state["ema"] else ("raw.",)
        sizes = {prefix + key: shape for key, shape in params.items() if key.endswith(".magnitude")
                 for prefix in modes}
        if not sizes or _shapes(directory / names[-1], sizes) != sizes:
            raise UserError("保存点 DoRA 兼容导出幅度与训练参数不符")
    streams = {"cpu", "flow"}
    if state["device"].startswith("cuda"):
        streams.add("cuda")
    shapes = _shapes(directory / names[3], streams, "U8")
    if (any(len(shape) != 1 for shape in shapes.values()) or shapes["flow"] != shapes["cpu"]
            or shapes["cpu"][0] < 8 or ("cuda" in shapes and shapes["cuda"][0] < 8)):
        raise UserError("保存点的随机状态张量无效")
