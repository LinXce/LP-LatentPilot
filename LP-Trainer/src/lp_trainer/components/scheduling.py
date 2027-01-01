"""Torch-free decisions shared by preflight and the three flow workers."""

from .cache_speed import DEFAULT_POLICY

MIB = 2**20
PRESSURE_BYTES = 384 * MIB


def _fast_cuda(runtime, device):
    return ((device or runtime.get("device")) == "cuda"
            and runtime.get("compute_mode", "deterministic") != "deterministic")


def checkpoint_mode(cfg, device=None):
    """Never turn on checkpointing or override a manually disabled cache."""
    r = cfg["runtime"]
    if not cfg["training"]["gradient_checkpointing"]:
        return "off"
    if r.get("low_vram"):
        return "compact"
    if (device or r.get("device")) != "cuda":
        return "fixed"
    if r.get("activation_offload"):
        return "host"
    if not _fast_cuda(r, device):
        return "fixed"
    if r.get("activation_cache_mib", -1) == 0:
        return "fixed"
    return "adaptive" if r.get("adaptive_cache") else "selective"


def dynamic_offload(cfg, device=None):
    r = cfg["runtime"]
    return bool(r.get("auto_offload") and r.get("adaptive_cache")
                and _fast_cuda(r, device) and not r.get("low_vram")
                and cfg["training"]["gradient_checkpointing"] and not r.get("activation_offload"))


def schedule(cfg, plan, scratch):
    """Price the largest simultaneous bucket before choosing the first resident block.

    Count slack already covered by train_reserve_gib. The margin belongs to
    mandatory placement, never to optional cached activations or transfer rings.
    """
    r = cfg["runtime"]
    automatic = bool(r.get("auto_offload") and r.get("device") == "cuda" and not r.get("low_vram"))
    dynamic = dynamic_offload(cfg)
    margin = 0
    if dynamic:
        # Preserve the controller's pressure floor. Multi-image buckets can
        # change shape between updates. Limit the additional allowance to one
        # eighth of activation memory or 256 MiB, whichever is smaller.
        floor = PRESSURE_BYTES
        if plan.get("microbatch_items", 1) > 1:
            floor += min(256 * MIB, plan["activation_device_bytes"] // 8)
        working = plan["training_device_bytes"] + plan["activation_device_bytes"] + scratch
        margin = max(0, working + floor - plan["reserve_bytes"])
    return dict(checkpoint=checkpoint_mode(cfg), automatic=automatic, dynamic_offload=dynamic,
                policy=r.get("adaptive_cache_policy", DEFAULT_POLICY), margin_bytes=margin,
                manual_blocks=r.get("offload_blocks", 0), depth=len(plan["layer_bytes"]))


def partial_attention(cfg, depth, per_block, budget):
    """Admit only a contiguous prefix when a full SDPA cache cannot fit."""
    if per_block <= 0 or depth <= 0 or checkpoint_mode(cfg) != "adaptive":
        return 0
    blocks = max(0, budget) // per_block
    return blocks if blocks < depth else 0


def checkpoint_stats(model, depth):
    """Read the actual configured span, including fixed and disabled policies."""
    if not depth or not hasattr(model, "gradient_checkpointing"):
        return {}
    start = getattr(model, "uncheckpointed_prefix", getattr(model, "first_adapted", 0))
    span = max(0, depth - start) if model.gradient_checkpointing else 0
    attention = span if getattr(model, "retain_attention", False) else getattr(model, "retained_attention_blocks", 0)
    return dict(checkpoint_blocks=span, checkpoint_attention_blocks=min(span, attention),
                checkpoint_total_blocks=depth)
