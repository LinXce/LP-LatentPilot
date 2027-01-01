"""Plan Canvas acceleration once, leaving native training and old graphs explicit."""

from lp_trainer.files import UserError, fingerprint
from lp_trainer.kernels.hardware import native_bf16, tuned_moss
from lp_trainer.kernels.registry import MOSS, OPERATORS, allows, candidates
from lp_trainer.kernels.settings import validate_requests
from lp_trainer.tuning import NATIVE_ALTERNATIVES

from . import devices
from .bindings import field_node
from .errors import require
from .modules import KERNEL_FIELDS

# Measured changes must have no effect on the preflight model layout, precision,
# data, checkpoint compatibility checks or memory estimates. Other changes need
# an explicit edit and a fresh preflight.
REPLAYABLE = frozenset({
    "activation_cache_mib", "weight_prefetch", "ffn_gate_cache", "attention_backend",
    "int8_gemm", "lora_backward", *NATIVE_ALTERNATIVES,
})


def _protected(branch, node, flat):
    # A dedicated operator, even when empty, opts into its own defaults. Legacy
    # containers are routing groups. Their unspecified operators still follow
    # the host strategy, while an explicit value or a nested wire always wins.
    keys = branch.delegated_fields(node["id"])
    for field in keys.intersection((*KERNEL_FIELDS, "runtime.compute_mode")):
        owner = branch.index[field_node(branch, node, field)]
        if owner["kind"] in ("precision", "kernels"):
            keys.discard(field)
    keys.update(flat)
    # The editor exposes a single three-way choice. Keep an explicit boolean
    # (including one supplied by an old template or a shared input) authoritative.
    if "training.gradient_checkpointing" in keys:
        keys.add("runtime.auto_checkpoint")
    return sorted(key[8:] for key in keys if key.startswith("runtime.") and key != "runtime.cache_dir")


def _rules(cfg, strategy, card, limit, locked, reasons):
    r = cfg["runtime"].copy()
    t = cfg["training"]
    base = cfg["components"]["base_model"]
    trial = {**cfg, "runtime": r}
    changes = {}

    def choose(key, value):
        if key in locked or r.get(key) == value:
            return
        candidate = {**trial, "runtime": {**r, key: value}}
        try:
            validate_requests(candidate)
        except UserError:
            return
        r[key] = changes[key] = value

    if r["device"] != "cuda":
        reasons.append("使用 CPU，保留原计算设置。")
        return changes
    capable = bool(card and native_bf16(card.get("capability")))
    if not card:
        reasons.append("无法可靠识别当前显卡，跳过硬件特化和历史匹配。")
    elif not capable:
        reasons.append("显卡不满足自动 BF16 加速条件，保留已选计算模式。")
    if strategy == "compatible":
        choose("kernel_mode", "legacy")
        reasons.append("优先沿用原有算子，显式指定的融合请求保持不变。")
    elif capable and t["precision"] == "bf16":
        # No additional quantization. An explicit compute mode (including
        # deterministic), dtype or base storage always wins over this default.
        choose("compute_mode", "fast_bf16")
    if strategy == "precision":
        reasons.append("优先 BF16，保留指定的底模存储、训练精度和计算模式。")
    if r["low_vram"]:
        reasons.append("极低显存模式接管卸载和缓存，跳过常规显存规划。")
        return changes
    if not card and not limit and strategy != "memory":
        return changes
    if strategy != "compatible" and t["gradient_checkpointing"]:
        choose("auto_checkpoint", True)
    choose("auto_offload", True)
    # Estimate a pressure band, not a fit guarantee. The worker has the actual
    # tensor shapes, live free memory, adapter layout and memory planner.
    small = bool(limit and limit <= 8192)
    constrained = small or strategy == "memory"
    if constrained:
        reasons.append("优先减少额外驻留，限制预取和激活缓存。")
        choose("weight_prefetch", "off")
        choose("activation_cache_mib", 0)
        choose("ffn_gate_cache", False)
        choose("vae_tiling", True)
        if t["gradient_checkpointing"]:
            choose("activation_offload", True)
            if r["activation_offload"] and allows(trial, "ffn_chunks"):
                choose("ffn_chunk_rows", 4096)
    elif capable and strategy != "compatible" and r["compute_mode"] != "deterministic" and r["kernel_mode"] != "legacy":
        if (t["gradient_checkpointing"] and not r["activation_offload"]
                and r["activation_cache_mib"] and base in (*MOSS, "anima", "krea2")):
            choose("adaptive_cache", True)
        if (strategy == "speed" and tuned_moss(card.get("capability")) and limit >= 12288 and base in MOSS
                and r["compute_mode"] == "fast_int8" and allows(trial, "weight_prefetch")):
            choose("weight_prefetch", "overlap")
        reasons.append("按底模和微调算法筛选融合路径，训练时再核对张量尺寸和可用显存。")
    if r.get("auto_checkpoint") and r.get("adaptive_cache") and strategy in ("speed", "memory"):
        choose("adaptive_cache_policy", strategy)
    return changes


def plan(branch, flat):
    """Choose implicit defaults before validating dependent requests such as Flash Attention."""
    nodes = branch.groups.get("runtime")
    if not nodes:
        return None
    node = nodes[0]
    strategy = node.get("acceleration", "custom")
    if strategy == "custom":
        return None
    # Bindings have already parsed each supplied scalar. Read missing defaults
    # from the selected model's own catalog. The complete engine validator runs
    # on these choices with all other fields before a preflight can succeed.
    cfg = {k: {} for k in ("components", "training", "runtime", branch.method)}
    for key, field in branch.fields.items():
        section, _, name = key.partition(".")
        if section in cfg:
            cfg[section][name] = flat.get(key, field["default"])
    runtime = cfg["runtime"]
    locked = _protected(branch, node, flat)
    card = None
    limit = 0
    reasons = []
    if flat.get("resume.state"):
        changes = {}
        reasons.append("完整续训沿用原配置，不重新选取算子。")
    else:
        if runtime["device"] == "cuda":
            card = devices.accelerator()
            budget = runtime["vram_budget_gib"] if not runtime["low_vram"] else 0
            limit = max(1, int(budget * 1024)) if budget else 0
            if card:
                free = max(1, min(card["total_mib"], card["free_mib"]))
                limit = min(limit, free) if limit else free
        changes = _rules(cfg, strategy, card, limit, locked, reasons)
    return dict(node=node["id"], strategy=strategy, source="rules", machine=card,
                model=branch.model, adapter=branch.method, device=runtime["device"], budget_mib=limit,
                locked=locked, changes=changes, reasons=reasons, original=fingerprint(node["params"]))


def describe_operators(decision, cfg, transformer=None, resources=None):
    capability = (decision.get("machine") or {}).get("capability")
    decision["candidates"] = candidates(cfg, transformer, resources, capability=capability)
    decision["operators"] = [OPERATORS[k].title for k, state in decision["candidates"].items()
                             if state == "candidate"]


def describe(comp):
    decision = comp.acceleration
    if decision:
        node = comp.branch.index[decision["node"]]
        owners = {key: field_node(comp.branch, node, "runtime." + key) for key in decision["changes"]}
        decision["owners"] = owners
        comp.sources.update({"runtime." + key: owner for key, owner in owners.items()})
        describe_operators(decision, comp.cfg)
        decision["mode"] = comp.cfg["runtime"]["compute_mode"]


def freeze(flow, decision):
    """Store concrete values only in the submitted copy so full resumes are repeatable."""
    if not decision:
        return flow
    require(isinstance(flow.get("nodes"), list), "训练工作流格式无效")
    node = next((n for n in flow["nodes"] if isinstance(n, dict) and n.get("id") == decision["node"]), None)
    require(node and node.get("kind") == "runtime" and node.get("acceleration") == decision["strategy"]
            and fingerprint(node.get("params")) == decision["original"],
            "训练加速设置已改变，请重新预检", status=409)
    # A checked value may be routed to the old precision/kernels chain.
    # Do not overwrite a manual edit made there between check and submission.
    updates = {}
    for key, value in decision["changes"].items():
        updates.setdefault(decision["owners"][key], {})["runtime." + key] = value
    nodes = []
    for item in flow["nodes"]:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"] in updates:
            patch = updates.pop(item["id"])
            require(item.get("kind") in ("runtime", "precision", "kernels")
                    and isinstance(item.get("params"), dict) and not item["params"].keys() & patch.keys(),
                    "算子设置已改变，请重新预检", status=409)
            item = {**item, "params": {**item["params"], **patch}}
        if isinstance(item, dict) and item.get("id") == node["id"]:
            item = {**item, "acceleration": "custom"}
        nodes.append(item)
    require(not updates, "加速节点已改变，请重新预检", status=409)
    return {**flow, "nodes": nodes}
