"""Re-export validated training state to a fresh directory using CPU tensors only."""

import tempfile
from pathlib import Path

from .artifacts import Archive, inspect_only
from .data.slider_options import PAIR_FIELDS
from .files import UserError, fingerprint, plain_path, read_json, sha256, validate_name, write_json
from .plan import exports_comfy, exports_ema


def _weights(source, spec, precision="bf16", *, auxiliary=None, ema=False):
    import torch
    from safetensors.torch import load_file

    from .components.adapters.structured import matrix_shape
    from .methods.weights import export_tensor

    params = load_file(source, device="cpu")
    values = {}
    for prefix, shapes in spec.shapes.items():
        for internal, external in spec.names.items():
            key = f"{prefix}.{internal}"
            value = params.pop(key, None)
            shape = shapes[external]
            if value is None or tuple(value.shape) != matrix_shape(shape):
                raise UserError(f"保存点与目标层不匹配 {key}")
            value = value.reshape(shape)
            if auxiliary is not None and internal == "magnitude":
                value = auxiliary[("ema." if ema else "raw.") + key]
            values[f"{spec.external(prefix)}.{external}"] = export_tensor(value, precision, key)
        values[f"{spec.external(prefix)}.alpha"] = torch.tensor(spec.alpha_for(prefix), dtype=torch.float32)
    if params:
        raise UserError(f"保存点包含未绑定参数 {min(params)}")
    return values


def recover_exports(state_path, output):
    """Require the full run binding to reconstruct ranks, alpha and variant safely."""
    folder = plain_path(state_path)
    if folder.parent.name != "checkpoints":
        raise UserError("请提供原任务 checkpoints 下的完整保存点目录")
    dest = plain_path(output)
    validate_name(dest.name, "导出目录")
    if dest.exists():
        raise UserError(f"导出目录已存在，拒绝复用 {dest}")
    for ancestor in dest.parents:
        if (ancestor / "resolved.json").is_file() or ancestor == folder.parent.parent:
            raise UserError("导出目录不能位于历史任务内")
    archive = Archive.open(folder.parent.parent)
    digest = sha256(plain_path(folder / "manifest.json"))
    state = archive.checkpoint(folder)
    if inspect_only(state):
        raise UserError("历史执行方式仅支持只读检查，请返回原引擎导出")
    manifest = read_json(plain_path(folder / "manifest.json"))
    cfg = archive.config
    data = cfg["data"]
    directories = [s["directory"] for s in data.get("subsets") or [data]]
    directories.extend(data.get(key) for key in PAIR_FIELDS)
    for directory in directories:
        if directory and dest.is_relative_to(Path(directory)):
            raise UserError("导出目录不能位于数据集内")
    name = validate_name(cfg["output"]["name"], "output.name")
    selection = archive.selection
    adapter, component = selection.adapter, selection.model
    contract = {"schema": 1, "model": component.revision, "adapter": adapter.revision}
    if fingerprint(archive.identity.get("contract", contract)) != fingerprint(contract):
        raise UserError("保存点与当前模型或算法版本不一致")
    layout = selection.layout(cfg, archive.info["components"])
    spec = adapter.projection_export(cfg[adapter.id], layout)
    if not spec.shapes:
        raise UserError("没有可导出的投影")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lp-export-", dir=dest.parent) as workspace:
        target = Path(workspace) / "weights"
        target.mkdir()
        from .methods.weights import write_export

        outputs = []
        precision = cfg["output"].get("precision", "bf16")
        aux = None
        if exports_comfy(cfg):
            from safetensors.torch import load_file

            path = plain_path(folder / "dora_export.safetensors")
            if not state.get("dora_comfy"):
                raise UserError("检查点缺少 ComfyUI 兼容导出的幅度参数")
            aux = load_file(path, device="cpu")
            if sha256(path) != manifest["files"][path.name]["sha256"]:
                raise UserError("重新导出期间 DoRA 幅度参数发生变化")
        for ema in ([False, True] if exports_ema(cfg) else [False]):
            source = plain_path(folder / ("ema.safetensors" if ema else "trainable.safetensors"))
            weights = _weights(source, spec, precision, auxiliary=aux, ema=ema)
            if sha256(source) != manifest["files"][source.name]["sha256"]:
                raise UserError("重新导出期间保存点发生变化")
            path = write_export(target, name, weights, state["step"], archive.run_id,
                                component=component, method=adapter.id, final=state["step"] == archive.target,
                                is_ema=ema, adapter_revision=adapter.revision, layers=len(layout),
                                precision=precision, slider=data, comfy=aux is not None)
            spec.check(path)
            outputs.append(path.relative_to(target).as_posix())
            del weights
        if sha256(folder / "manifest.json") != digest:
            raise UserError("重新导出期间保存点清单发生变化")
        info = {"run_id": archive.run_id, "step": state["step"], **selection.ids,
                "manifest_sha256": digest, "exports": outputs}
        write_json(target / "recovery.json", info, replace=False)
        target.rename(dest)
    return info
