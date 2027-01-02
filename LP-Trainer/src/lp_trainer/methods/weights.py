"""Shared atomic export and strict loading of native projection adapters."""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .. import __version__
from ..files import UserError, atomic_file, sha256, write_json
from .parameters import restore_parameters
from .projections import parameters


def export_tensor(value, precision, key):
    """Only cast the exported copy. Check for overflow after narrowing to FP16."""
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(precision)
    if dtype is None:
        raise UserError(f"无法识别 output.precision {precision}")
    data = value.detach().to(device="cpu", dtype=dtype)
    if not torch.isfinite(data).all():
        raise UserError(f"导出张量含非有限值 {key}，请检查权重范围与 output.precision={precision}")
    return data.contiguous()


def _verify(saved, state, metadata):
    """Validate the actual on-disk representation before the atomic rename."""
    if set(saved.keys()) != state.keys() or saved.metadata() != metadata:
        raise UserError("导出文件键或元数据校验失败")
    zero = set()
    peak = elements = 0
    for key, expected in state.items():
        tensor = saved.get_tensor(key)
        # torch.equal alone accepts different dtypes with identical values.
        if tensor.dtype != expected.dtype or not torch.equal(tensor, expected):
            raise UserError(f"导出文件回读不一致 {key}")
        if not tensor.numel():
            raise UserError(f"导出文件包含空张量 {key}")
        lo, hi = torch.aminmax(tensor)
        maximum = max(abs(lo.item()), abs(hi.item()))
        if not math.isfinite(maximum):
            raise UserError(f"导出文件含非有限值 {key}")
        if key.endswith(".alpha"):
            continue
        elements += tensor.numel()
        peak = max(peak, maximum)
        if not maximum and not key.endswith(".dora_scale"):
            # A zero factor is a diagnostic, not a failed training run.
            prefix = key.removesuffix(".weight").rsplit(".", 1)[0]
            zero.add(prefix)
    return dict(verified=True, tensors=len(state), elements=elements, max_abs=peak,
                zero_factor_layers=len(zero))


def export_weights(directory, name, targets, step, run_id, *, component, method, final=False,
                   ema=None, adapter_revision=1, precision="bf16", slider=None, comfy=None, audit=None):
    state = {}
    for key, layer in targets.items():
        prefix = component.export_prefix(key)
        for side, suffix_name in layer.export_names.items():
            value = getattr(layer, side) if ema is None else ema[f"{key}.{side}"]
            if side == "magnitude" and comfy is not None:
                value = comfy[f"{key}.{side}"]
            if shape := getattr(layer, "export_shapes", {}).get(side):
                value = value.reshape(shape)
            state[f"{prefix}.{suffix_name}"] = export_tensor(value, precision, f"{key}.{side}")
        state[f"{prefix}.alpha"] = torch.tensor(layer.alpha, dtype=torch.float32)
    return write_export(directory, name, state, step, run_id, component=component, method=method,
                        final=final, is_ema=ema is not None, adapter_revision=adapter_revision,
                        layers=len(targets), precision=precision, slider=slider, comfy=comfy is not None, audit=audit)


def write_export(directory, name, state, step, run_id, *, component, method, final,
                 is_ema, adapter_revision, layers, precision="bf16", slider=None, comfy=False, audit=None):
    """Use the same serialization and round-trip checks for training and recovery."""
    suffix = ("-ema" if is_ema else "") + ("" if final else f"-step_{step:08d}")
    path = directory / "exports" / f"{name}{suffix}.safetensors"
    # Keep native LoRA keys and alpha. Never embed dataset locations or prompts.
    extra = {}
    if method == "lora" and slider and slider.get("slider_mode") in ("paired", "text"):
        extra = {"lp_slider_mode": slider["slider_mode"], "lp_slider_strength": str(slider["slider_strength"])}
    if method == "lora" and any(key.endswith(".dora_scale") for key in state):
        extra["lp_dora"] = "comfy_base" if comfy else "direction"
    with atomic_file(path, replace=False) as temp:
        metadata = {
            **extra,
            "base_model": component.id, "architecture": component.architecture,
            "adapter": method, "adapter_revision": str(adapter_revision),
            "variant": component.variant, "format": "pt", "output_precision": precision,
            "lp_trainer_version": __version__, "step": str(step), "run_id": run_id,
            "final": str(final).lower(), "network_type": method, "ema": str(is_ema).lower(),
        }
        save_file(state, temp, metadata=metadata)
        with safe_open(temp, framework="pt") as saved:
            inspection = _verify(saved, state, metadata)
    write_json(path.with_suffix(".json"),
               {**extra, "verification": inspection, "run_id": run_id, "step": step, "final": final, "sha256": sha256(path),
                "path": path.name, "layers": layers, "ema": is_ema, "precision": precision,
                "base_model": component.id, "architecture": component.architecture,
                "variant": component.variant, "adapter": method, "adapter_revision": adapter_revision},
               replace=False)
    if audit is not None:
        audit.update(inspection)
    return path


def initialize_weights(path: Path, targets, *, component=None):
    """Only accept an exact match for all projection keys. Never import pickle data."""
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise UserError("resume.weights 需要 safetensors 文件")
    state = load_file(path, device="cpu")
    incoming = {}
    for key, layer in targets.items():
        prefix = component.export_prefix(key) if component else key
        alpha = state.pop(f"{prefix}.alpha", None)
        if (alpha is None or alpha.numel() != 1
                or not math.isclose(alpha.item(), layer.alpha, rel_tol=1e-7)):
            raise UserError(f"微调权重缺少匹配的 alpha {key}")
        for side, suffix_name in layer.export_names.items():
            name = f"{prefix}.{suffix_name}"
            if name not in state:
                raise UserError(f"微调权重缺少 {name}")
            value = state.pop(name)
            if shape := getattr(layer, "export_shapes", {}).get(side):
                if tuple(value.shape) != shape:
                    raise UserError(f"微调权重形状不匹配 {name}")
                value = value.reshape_as(getattr(layer, side))
            incoming[f"{key}.{side}"] = value
    if state:
        raise UserError(f"微调权重包含未映射的键 {next(iter(state))}")
    if any(key.endswith(".magnitude") for key in incoming):
        for key, param in parameters(targets).items():
            if incoming[key].shape != param.shape or not incoming[key].is_floating_point():
                raise UserError(f"DoRA 参数形状或精度错误 {key}")
        with safe_open(path, framework="pt") as reader:
            form = (reader.metadata() or {}).get("lp_dora", "direction")
        if form == "comfy_base":
            from .dora import import_magnitudes

            import_magnitudes(targets, incoming)
        elif form != "direction":
            raise UserError("DoRA 幅度约定不受支持")
    restore_parameters(incoming, parameters(targets))
