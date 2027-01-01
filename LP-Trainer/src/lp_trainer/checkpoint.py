"""Transactional, pickle-free training state, distinct from inference exports."""

import os
import random
from pathlib import Path

from .files import UserError, fingerprint, plain_path, read_json, sha256, write_json
from .identity import EXECUTIONS, check_metadata, verify_identity, verify_resume
from .plan import learning_rate, training_plan
from .state_validation import validate_payloads

STATE_VERSION = 2
SLOTS = {"muon": ("momentum_buffer",), "adamw": ("step", "exp_avg", "exp_avg_sq"), "lion": ("step", "exp_avg")}


def inspect_only(state):
    return (state["state_version"] != STATE_VERSION
            or state["identity"].get("execution") not in EXECUTIONS.values())


def payloads(kind, ema):
    if not isinstance(kind, str) or kind not in SLOTS or type(ema) is not bool:
        raise UserError("保存点含有不支持的优化器或 EMA 标记")
    names = ("state.json", "trainable.safetensors", f"optimizer/{kind}.safetensors",
             "rng/streams.safetensors")
    return names + (("ema.safetensors",) if ema else ())


def _read_state(directory, *, verify_tensors):
    if directory.name.endswith(".partial") or not directory.is_dir():
        raise UserError("完整续训需要已完成的保存点目录")
    manifest_path = plain_path(directory / "manifest.json")
    if not manifest_path.is_file():
        raise UserError("保存点缺少 manifest.json，不能用于完整恢复")
    manifest = read_json(manifest_path)
    files = manifest.get("files")
    version = manifest.get("state_version")
    if type(version) is not int or version not in (1, STATE_VERSION):
        raise UserError("保存点格式不兼容，请使用匹配的引擎版本")
    kind, ema = (("adamw", False) if version == 1 else
                 (manifest.get("optimizer_name"), manifest.get("ema")))
    names = payloads(kind, ema)
    if not isinstance(files, dict) or files.keys() != set(names):
        raise UserError("保存点文件清单不完整")
    for name in names:
        path = plain_path(directory / name)
        expected = files[name]
        if (not isinstance(expected, dict) or not path.is_file()
                or type(expected.get("size")) is not int or path.stat().st_size != expected["size"]
                or ((verify_tensors or name == "state.json") and sha256(path) != expected.get("sha256"))):
            raise UserError(f"保存点内容损坏 {name}")
    state = read_json(directory / "state.json")
    if (type(state.get("step")) is not int or state["step"] <= 0
            or type(manifest.get("step")) is not int or state["step"] != manifest["step"]
            or state.get("run_id") != manifest.get("run_id")
            or type(state.get("state_version")) is not int or state["state_version"] != version
            or (version == STATE_VERSION and
                (state.get("optimizer_name") != kind or state.get("ema") is not ema))
            or not isinstance(state.get("identity"), dict)):
        raise UserError("保存点身份或步数无效")
    check_metadata(state["identity"], manifest, inspect_only=True)
    return state, names, kind


def state_header(directory: Path):
    """Validate metadata for listings and optimizer hints. Tensor loading still requires inspect_state."""
    return _read_state(plain_path(directory), verify_tensors=False)[0]


def inspect_state(directory: Path, identity=None):
    directory = plain_path(directory)
    state, names, kind = _read_state(directory, verify_tensors=True)
    if state["state_version"] == 1 and identity is not None:
        raise UserError("版本 1 保存点仅支持完整性检查")
    if identity is not None:
        verify_identity(state["identity"], identity)
    validate_payloads(directory, names, SLOTS[kind], state)
    return state


def _save_tensors(path, tensors):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path)
    with path.open("rb+") as stream:
        os.fsync(stream.fileno())


def _cpu(tensor):
    import torch

    value = tensor.detach().cpu().contiguous()
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise UserError("保存点包含非有限数，拒绝发布")
    return value


def _group_settings(optimizer, params, expected_lr=None):
    """Save exact parameter membership when using per-projection learning rates."""
    if len(optimizer.param_groups) == 1 and "lr_scale" not in optimizer.param_groups[0]:
        return None
    names = {id(param): name for name, param in params.items()}
    groups = []
    for group in optimizer.param_groups:
        entry = {**group, "params": [names[id(p)] for p in group["params"]]}
        if expected_lr is not None:
            entry["lr"] = expected_lr * entry["lr_scale"]
        groups.append(entry)
    return groups


def save(run, params, optimizer, generator, device, step, epoch, offset, average, *, purpose=None, published=None):
    import torch

    root = plain_path(run.directory / "checkpoints")
    root.mkdir(parents=True, exist_ok=True)
    directory = plain_path(root / f"step_{step:08d}")
    if directory.exists():
        state = inspect_state(directory, run.identity)
        if (state.get("run_id"), state["step"], state.get("epoch"), state.get("offset")) != (
                run.run_id, step, epoch, offset):
            raise UserError("保存点已存在且与当前状态不一致")
        return directory
    partial = plain_path(directory.with_suffix(".partial"))
    partial.mkdir()
    args = run.cfg["training"]
    kind = args["optimizer"]
    names = payloads(kind, average.enabled)
    state = {
        "state_version": STATE_VERSION, "run_id": run.run_id, "identity": run.identity,
        "optimizer_name": kind, "ema": average.enabled,
        "extra_steps": args.get("extra_steps", 0),
        "step": step, "epoch": epoch, "offset": offset, "params": list(params),
        "optimizer": {k: v for k, v in optimizer.param_groups[0].items() if k != "params"},
        "schedule": args["schedule"], "python_random": random.getstate(),
        "device": str(device), "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda" else "cpu",
    }

    if purpose:
        state["purpose"] = purpose
    if groups := _group_settings(optimizer, params):
        state["optimizer_groups"] = groups
    _save_tensors(partial / names[1], {k: _cpu(p) for k, p in params.items()})
    slots = {f"{name}.{slot}": _cpu(optimizer.state[p][slot])
             for name, p in params.items() for slot in SLOTS[kind]}
    _save_tensors(partial / names[2], slots)
    del slots
    if average.enabled:
        if average.shadow.keys() != params.keys():
            raise UserError("EMA 保存点缺少适配器权重")
        _save_tensors(partial / names[4], {k: _cpu(v) for k, v in average.shadow.items()})
    rng = {"cpu": torch.random.get_rng_state(), "flow": generator.get_state()}
    if device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(device)
    _save_tensors(partial / names[3], rng)
    write_json(partial / "state.json", state, replace=False)
    files = {name: {"size": (partial / name).stat().st_size, "sha256": sha256(partial / name)}
             for name in names}
    write_json(partial / "manifest.json",
               {"state_version": STATE_VERSION, "run_id": run.run_id, "step": step,
                **run.selection.ids, "contract": state["identity"]["contract"],
                "optimizer_name": kind, "ema": average.enabled,
                "files": files}, replace=False)
    partial.rename(directory)
    if published:
        published(directory, step)
    return directory


def restore(source, run, params, optimizer, generator, device, average):
    import torch
    from safetensors.torch import load_file

    from .methods.parameters import restore_parameters

    state = inspect_state(source)
    args = run.cfg["training"]
    kind = args["optimizer"]
    names = payloads(kind, average.enabled)
    plan = training_plan(args, run.inputs["samples"])
    added = verify_resume(state, run.identity, run.cfg, plan=plan)
    target = plan.total_steps
    if state["step"] >= target:
        raise UserError("已达到更新目标，请从终点检查点追加训练，或使用 resume.weights 开始新任务")
    group = {k: v for k, v in optimizer.param_groups[0].items() if k != "params"}
    base_lr = learning_rate(args, state["step"], target - added)
    group["lr"] = base_lr * group.get("lr_scale", 1.)
    groups = _group_settings(optimizer, params, base_lr)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    if (list(params) != state["params"] or state["device"] != str(device)
            or state["hardware"] != hardware or state["schedule"] != args["schedule"]
            or state["optimizer_name"] != kind or state["ema"] != average.enabled
            or fingerprint(groups) != fingerprint(state.get("optimizer_groups"))
            or fingerprint(group) != fingerprint(state["optimizer"])):
        raise UserError("设备、参数顺序或优化器配置不匹配")
    restore_parameters(load_file(source / names[1]), params)
    if average.enabled:
        average.shadow = {k: torch.empty_like(p, device=average.device) for k, p in params.items()}
        restore_parameters(load_file(source / names[4]), average.shadow)
    slots = load_file(source / names[2])
    expected = {f"{name}.{slot}" for name in params for slot in SLOTS[kind]}
    if set(slots) != expected:
        raise UserError(f"{kind} 保存点的参数槽不完整")
    for name, p in params.items():
        for slot in SLOTS[kind]:
            value = slots[f"{name}.{slot}"]
            if (value.dtype != torch.float32 or not torch.isfinite(value).all()
                    or (slot == "step" and (value.ndim != 0 or value.item() != state["step"]))
                    or (slot != "step" and value.shape != p.shape)):
                raise UserError(f"{kind} 状态无效 {name}.{slot}")
            # Fused AdamW expects the update counter on the parameter device.
            host_step = slot == "step" and not group.get("fused")
            parked = slot != "step" and run.cfg["runtime"].get("low_vram")
            optimizer.state[p][slot] = value if host_step or parked else value.to(device)
    streams = load_file(source / names[3])
    generator.set_state(streams["flow"])
    torch.random.set_rng_state(streams["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(streams["cuda"], device)
    version, rng, gaussian = state["python_random"]
    random.setstate((version, tuple(rng), gaussian))
    return state["step"], state["epoch"], state["offset"]
