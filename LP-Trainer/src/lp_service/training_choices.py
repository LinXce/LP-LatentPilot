"""On-demand facts for the editable training branch. No downloads, hashes, or torch."""

from lp_trainer.components.registry import REGISTRY
from lp_trainer.kernels.hardware import native_bf16
from lp_trainer.kernels.registry import MOSS
from lp_trainer.models.projection_storage import DENSE_LABELS, DENSE_STORAGE
from lp_trainer.models.scope import limited_to
from lp_trainer.optimizer_spec import BNB_VERSION, bnb_version

from . import devices
from .bindings import assemble
from .compiler import compile_branch
from .errors import require
from .graph import Branch
from .projection_choices import adjustment
from .resources import authorized
from .training_history import matches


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
    # format. The BF16 path can read all supported projection formats.
    selected = runtime.get("runtime.base_storage")
    keep_storage = dense and selected in (*DENSE_STORAGE, "fp8", "nvfp4", "nf4")
    allow_int8 = strategy != "precision" and not other and not keep_storage
    use_int8 = allow_int8 and (bool(encoded) or small or base in (*MOSS, "krea2"))
    values = result["values"]
    values.update({"training.precision": "bf16", "runtime.compute_mode": "fast_int8" if use_int8 else "fast_bf16"})
    if use_int8:
        values["runtime.base_storage"] = "int8" if dense or base == "anima" else "native"
        reasons.append("仅在内存里按行量化未编码的投影。" if dense else "直接使用底模已有的 INT8 投影。")
    elif keep_storage:
        reasons.append(f"保留已选的 {selected.upper()} 底模存储，搭配 BF16 加速。")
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
    history = matches(store, roots, branch, device)
    # Preserve the original single-record response for older clients.
    previous = {key: history[0][key] for key in ("id", "name", "steps", "optimizer")} if history else None
    return dict(base=branch.model, adapter=branch.method, target=branch.target, machine=card,
                formats=formats, depth=profile.get("depth"),
                previous=previous, matches=history, **proposal)
