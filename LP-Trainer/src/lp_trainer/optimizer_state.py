"""Convert live optimizer state to/from the explicit safetensors layout."""

from .files import UserError
from .optimizer_spec import EIGHT_BIT, prodigy_progress, slot_layout


def _verify(kind, name, value, dtype, shape, step):
    import torch

    expected = {"F32": torch.float32, "I64": torch.int64, "U8": torch.uint8, "I8": torch.int8}[dtype]
    if (value.dtype != expected or tuple(value.shape) != shape
            or (value.is_floating_point() and not torch.isfinite(value).all())
            or (name.endswith(".momentum_scale") and (value < 0).any())
            or (dtype == "I8" and (value == -128).any())
            or (name.endswith(".step") and value.item() != step)):
        raise UserError(f"{kind} 状态无效 {name}")


def pack_optimizer(optimizer, params, state):
    import torch

    kind = state["optimizer_name"]
    if kind == "prodigy":
        state["prodigy"] = dict(optimizer.progress)
        prodigy_progress(state)
    slots = {}
    for name, p in params.items():
        current = optimizer.state.get(p, {})
        for slot, (dtype, shape) in slot_layout(kind, p.shape, optimizer.param_groups[0]).items():
            key = f"{name}.{slot}"
            value = current.get(slot)
            if dtype == "I64" and type(value) is int:
                value = torch.tensor(value, dtype=torch.int64)
            if not isinstance(value, torch.Tensor):
                raise UserError(f"{kind} 缺少优化器状态 {key}")
            value = value.detach().cpu().contiguous()
            _verify(kind, key, value, dtype, shape, state.get("stage_updates", {}).get(name, state["step"]))
            slots[key] = value
    return slots


def restore_optimizer(optimizer, params, state, slots, *, parked):
    kind = state["optimizer_name"]
    fused = optimizer.param_groups[0].get("fused")
    if kind == "prodigy":
        optimizer.progress = dict(prodigy_progress(state))
    for name, p in params.items():
        current = optimizer.state[p]
        for slot, (dtype, shape) in slot_layout(kind, p.shape, optimizer.param_groups[0]).items():
            key = f"{name}.{slot}"
            value = slots.pop(key, None)
            if value is None:
                raise UserError(f"{kind} 缺少优化器状态 {key}")
            _verify(kind, key, value, dtype, shape, state.get("stage_updates", {}).get(name, state["step"]))
            if dtype == "I64":
                current[slot] = value.item()
            elif (slot == "step" and not fused) or (slot != "step" and parked and shape):
                current[slot] = value
            else:
                current[slot] = value.to(p.device)
        if kind in EIGHT_BIT and "absmax1" in current:
            # Reuse the backend's fixed codebooks, once per device. No aliasing
            # in the checkpoint and no re-quantization of the saved bytes.
            maps = optimizer.name2qmap
            for i, table in enumerate(("dynamic", "udynamic"), 1):
                if f"absmax{i}" in current:
                    maps[table] = maps[table].to(p.device)
                    current[f"qmap{i}"] = maps[table]
    if slots:
        raise UserError(f"{kind} 保存点包含多余的参数槽")
