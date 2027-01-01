"""On-demand facts for the editable training branch. No downloads, hashes, or torch."""

import json
import os
from pathlib import Path

from lp_trainer.components.registry import REGISTRY
from lp_trainer.kernels.hardware import native_bf16
from lp_trainer.kernels.registry import MOSS
from lp_trainer.models.projection_storage import DENSE_LABELS
from lp_trainer.models.scope import limited_to
from lp_trainer.optimizer_spec import BNB_VERSION, EIGHT_BIT, OPTIMIZERS, bnb_version

from . import devices
from .bindings import assemble
from .compiler import compile_branch
from .errors import require
from .graph import Branch
from .projection_choices import adjustment
from .resources import authorized


def _profile(roots, flow, branch):
    """Use only files in the selected model's authorized, offline search plan."""
    nodes = branch.groups["model"]
    if len(nodes) != 1:
        return {}
    try:
        cfg = compile_branch(roots, flow, nodes[0]["id"], "model").cfg
        model = REGISTRY.resolve(cfg).model
        with limited_to(authorized(roots)):
            plan = model.plan({**cfg["model"], "offline": True}, transformer_only=True)
            if plan.missing or not plan.sources.get("transformer"):
                return {}
            part = model.inspect_transformer(plan.sources["transformer"])
        result = dict(formats=part.get("projection_formats", {}))
        if branch.model in MOSS:
            result["depth"] = part["config"]["num_layers"]
        return result
    except (OSError, ValueError, OverflowError):
        # The user can ask for starting values before choosing any local files.
        # Every path and every header is still checked by the normal preflight.
        return {}


def _directories(data):
    rows = data.get("subsets") or [data]
    if not isinstance(rows, list):
        return ()
    groups = []
    for row in rows:
        folder = row.get("directory") if isinstance(row, dict) else None
        if not isinstance(folder, str) or not os.path.isabs(folder):
            return ()
        groups.append((os.path.normcase(os.path.normpath(folder)), bool(row.get("validation_only", False))))
    return tuple(groups)


def _history(store, roots, branch, device):
    """Identify a local precedent by location, not by image contents or loss."""
    if (not branch.groups["subset"] or branch.groups["slider"] or branch.groups["train_stage"]
            or branch.groups["weights"] or branch.groups["layer_group"]):
        return None
    try:
        datasets = [assemble(branch, node, roots, {}) for node in branch.groups["subset"]]
        if any(not x.get("data.directory") or not Path(x["data.directory"]).is_dir() for x in datasets):
            return None
        folders = _directories({"subsets": [
            {"directory": x["data.directory"], "validation_only": x.get("data.validation_only")}
            for x in datasets]})
        adapters = branch.groups["adapter"] or branch.groups["new_lora"]
        adapter = assemble(branch, adapters[0], roots, {}) if adapters else {}
        dora = bool(adapter.get("lora.dora"))
        data = assemble(branch, branch.groups["dataset"][0], roots, {})
    except (OSError, ValueError, IndexError):
        return None
    if not folders:
        return None
    resolution = data.get("data.resolution", branch.fields["data.resolution"]["default"])
    mp = data.get("data.megapixels", 0)
    with store.connection() as db:
        # Bound the scan before any JSON filtering. Only return a reference to
        # the UI. Loading the immutable training snapshot requires a separate click.
        rows = db.execute("""
            WITH recent AS MATERIALIZED (
                SELECT id, name, created, start_step, status
                FROM runs WHERE base_model=? AND adapter=? AND device=?
                  AND status IN ('succeeded','stopped')
                ORDER BY created DESC LIMIT 16
            )
            SELECT h.id, h.name, json_extract(s.data, '$.config.data.directory') AS folder,
                   json_extract(s.data, '$.config.data.resolution') AS resolution,
                   json_extract(s.data, '$.config.data.megapixels') AS mp,
                   json_extract(s.data, '$.config.data.validation_only') AS validation_only,
                   (SELECT json_group_array(json_object(
                       'directory', json_extract(sub.value, '$.directory'),
                       'validation_only', json_extract(sub.value, '$.validation_only')))
                    FROM json_each(s.data, '$.config.data.subsets') sub WHERE sub.type='object') AS subsets,
                   json_extract(s.data, '$.config.lora.dora') AS dora,
                   json_extract(s.data, '$.config.training.optimizer') AS optimizer,
                   json_extract(r.result, '$.metrics.updated') AS steps
            FROM recent h JOIN submissions s ON s.id=h.id JOIN runs r ON r.id=h.id
            WHERE h.status='succeeded' AND h.start_step=0 AND json_valid(s.data) AND json_valid(r.result)
              AND coalesce(json_extract(s.data, '$.config.data.slider_mode'), 'off')='off'
              AND coalesce(json_array_length(s.data,'$.config.training.stages'),0)=0
              AND coalesce(json_array_length(s.data,'$.config.lora.groups'),0)=0
              AND coalesce(json_extract(s.data,'$.config.resume.weights'),'')=''
              AND coalesce(json_extract(s.data,'$.config.resume.state'),'')=''
              AND NOT EXISTS(SELECT 1 FROM events WHERE run=h.id AND kind='live')
            ORDER BY h.created DESC
        """, (branch.model, branch.method, device)).fetchall()
    for row in rows:
        if (type(row["steps"]) is not int or row["steps"] < 1 or dora != bool(row["dora"])
                or row["optimizer"] not in OPTIMIZERS):
            continue
        if row["optimizer"] in EIGHT_BIT and (device != "cuda" or bnb_version() != BNB_VERSION):
            continue
        old = dict(subsets=json.loads(row["subsets"]), directory=row["folder"], validation_only=row["validation_only"])
        if _directories(old) != folders:
            continue
        if (row["mp"] or 0) != mp or (not mp and row["resolution"] != resolution):
            continue
        return dict(id=row["id"], name=row["name"], steps=row["steps"], optimizer=row["optimizer"])
    return None


def hardware(base, formats, runtime, card, strategy):
    """The proposal is editable. The compiler and worker remain authoritative."""
    result = dict(optimizer="muon" if base in MOSS else "adamw", values={}, reasons=[], budget_mib=0)
    reasons = result["reasons"]
    if runtime.get("runtime.device", "cuda") != "cuda":
        reasons.append("当前使用 CPU，保留设备和计算设置。")
        return result
    if not card or not native_bf16(card.get("capability")):
        reasons.append("未确认显卡支持 BF16，保留当前计算设置。")
        return result
    budget = int(1024 * runtime.get("runtime.vram_budget_gib", 0))
    # A temporary occupant must never cause persistent quantization or optimizer
    # changes. Use the configured ceiling and physical total, not current free VRAM.
    limit = result["budget_mib"] = min(card["total_mib"], budget or card["total_mib"])
    small = limit <= 8192 or strategy == "memory"
    if small and base not in MOSS and strategy != "compatible" and bnb_version() == BNB_VERSION:
        result["optimizer"] = "adamw8bit"
        reasons.append("省显存方案使用本机已安装的 AdamW 8bit。")
    if runtime.get("runtime.low_vram") or strategy == "compatible":
        reasons.append("保留极低显存或兼容模式下已有的计算设置。")
        return result
    if not formats:
        reasons.append("没有读到本地主干精度，先保留计算方式。选好模型后可重新选参。")
        return result
    encoded = set(formats).difference(DENSE_LABELS.values())
    dense = bool(set(formats).intersection(DENSE_LABELS.values()))
    other = encoded.difference({"INT8", "INT8 ConvRot"})
    # Do not propose a different quantizer on top of a user-selected storage
    # format. A BF16 fast path can decode both of these without a native MMA.
    selected = runtime.get("runtime.base_storage")
    keep_storage = dense and selected in ("fp8", "nvfp4")
    allow_int8 = strategy != "precision" and not other and not keep_storage
    use_int8 = allow_int8 and (bool(encoded) or small or base in (*MOSS, "krea2"))
    values = result["values"]
    values.update({"training.precision": "bf16", "runtime.compute_mode": "fast_int8" if use_int8 else "fast_bf16"})
    if use_int8:
        values["runtime.base_storage"] = "int8" if dense or base == "anima" else "native"
        reasons.append("仅在内存里按行量化未编码的投影。" if dense else "直接使用底模已有的 INT8 投影。")
    elif keep_storage:
        reasons.append(f"保留已选的 {selected.upper()} 加载时量化，搭配 BF16 加速。")
    else:
        if other:
            reasons.append("文件含非 INT8 编码投影，保留原编码，使用 BF16 计算。")
        else:
            reasons.append("采用 BF16 计算，避免新增 INT8 量化。")
        values["runtime.base_storage"] = "native"
    # Do not alter a handwritten offload count, cache size or checkpoint mode.
    if "runtime.offload_blocks" not in runtime and "runtime.auto_offload" not in runtime:
        values["runtime.auto_offload"] = True
    if strategy == "custom":
        values["acceleration"] = "auto"
    return result


def preview(roots, store, body):
    require(body.keys() == {"flow", "target"}, "请选择当前训练目标")
    branch = Branch(body["flow"], body["target"])
    require(not branch.groups["state"], "完整续训需保留原配置，不提供自动选参")
    runtime = branch.groups["runtime"]
    values = assemble(branch, runtime[0], roots, {}) if runtime else {}
    device = values.get("runtime.device", branch.fields["runtime.device"]["default"])
    strategy = runtime[0].get("acceleration", "custom") if runtime else "custom"
    card = devices.accelerator() if device == "cuda" else None
    profile = _profile(roots, body["flow"], branch)
    formats = profile.get("formats", {})
    proposal = hardware(branch.model, formats, {**values, "runtime.device": device}, card, strategy)
    fix = adjustment(formats, {k[8:]: v for k, v in values.items() if k.startswith("runtime.")}, strategy)
    proposal["adjustment"] = bool(fix and device == "cuda")
    if proposal["adjustment"]:
        # An actionable incompatibility has priority over optional tuning.
        # Keep the current strategy and avoid touching placement or precision.
        proposal.update(values=fix["values"], reasons=[fix["message"]])
    return dict(base=branch.model, adapter=branch.method, target=branch.target, machine=card,
                formats=formats, depth=profile.get("depth"),
                previous=_history(store, roots, branch, device), **proposal)
