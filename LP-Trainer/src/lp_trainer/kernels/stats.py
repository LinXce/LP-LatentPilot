"""Small scalar summaries of existing dispatch events. No GPU or tensor imports."""

_OPERATORS = ("int8_gemm", "moss_int8_split", "convrot", "int8_decode", "fp8_decode", "fp8_gemm", "norm_rope", "lora_down",
              "grouped_gemm", "moss_input", "moss_gate", "lora_backward", "lora_forward", "lokr_mix", "lokr_projection",
              "muon_update", "adamw_update", "nvfp4_backward", "nvfp4_decode", "nf4_decode", "nvfp4_forward",
              "weight_prefetch", "ffn_chunks", "ffn_gate", "moss_flash_varlen", "async_activation_offload",
              "moss_frozen_ffn", "moss_gate_gradient", "moss_residual_fusion", "moss_cache_policy",
              "moss_tile_order", "moss_lokr_backward", "moss_single_attention")
_SUBSETS = {
    "lora_backward": ("nvfp4_inverse", "lora_nvfp4_inverse"),
    "int8_gemm": ("grouped", "int8_grouped"),
}
_BACKENDS = ("cudnn", "flash", "efficient", "math")
_INITIAL = ("prefetched_blocks", "retained_attention_blocks", "retained_blocks", "retained_projections", "cached_gates")


class Usage:
    """Per-session Python counters. Never put one in the shared compiled-kernel cache."""

    def __init__(self):
        self.used = self.skipped = 0

    def summary(self):
        return dict(used=self.used, calls=self.used + self.skipped,
                    fallbacks={"layout": self.skipped} if self.skipped else {})


def _count(value):
    return type(value) is int and 0 <= value < 2**53


def initial_metrics(event, prefetch_host_bytes=None):
    """Configured at session startup. Adaptive cache may later reduce these counts."""
    metrics = {"initial_" + k: event[k] for k in _INITIAL if _count(event.get(k)) and event[k]}
    if "initial_prefetched_blocks" in metrics:
        if isinstance(event.get("staging"), bool):
            metrics["initial_staging"] = int(event["staging"])
        # Include a plan only after a successful prefetch setup. Process peak
        # RSS spans multiple trials and cannot stand in for this estimate.
        if _count(prefetch_host_bytes) and prefetch_host_bytes:
            metrics["initial_prefetch_host_mib"] = (prefetch_host_bytes + 2**20 - 1) // 2**20
    return metrics


def _record(result, name, op, *, limit=None):
    if not isinstance(op, dict):
        return None
    used, calls = op.get("used"), op.get("calls")
    if not _count(used) or not _count(calls) or calls == 0 or used > calls or (limit is not None and calls > limit):
        return None
    result[f"op_{name}_used"] = used
    result[f"op_{name}_calls"] = calls
    fallbacks = op.get("fallbacks")
    if isinstance(fallbacks, dict):
        mismatch = fallbacks.get("mismatch")
        if _count(mismatch) and 0 < mismatch <= calls - used:
            result[f"op_{name}_mismatch"] = mismatch
    return used


def dispatch_metrics(operators):
    """Both the journal reader and the transient speed probe use the same whitelist."""
    result = {}
    if not isinstance(operators, dict):
        return result
    for name in _OPERATORS:
        op = operators.get(name)
        used = _record(result, name, op)
        if used is None:
            continue
        if name in _SUBSETS:
            key, label = _SUBSETS[name]
            _record(result, label, op.get(key), limit=used)
        if name == "int8_gemm":
            # A rejected direct read can fall back to the previous GEMM or
            # to BLAS. Its attempts are bounded by all calls, not only hits.
            direct = op.get("direct_input")
            if isinstance(direct, dict) and _count(direct.get("used")) and direct["used"] <= used:
                direct_used = _record(result, "int8_direct", direct, limit=op["calls"])
                if direct_used:
                    _record(result, "int8_adapter_input", op.get("adapter_input"), limit=direct_used)
        if name == "lokr_projection" and used:
            result["op_lokr_projections"] = used
        if name == "moss_flash_varlen" and used and op.get("backend") == "fa2_sm120":
            result["op_moss_flash_varlen_reusable"] = 1
            captured, replayed = op.get("captured"), op.get("replayed")
            if _count(captured) and _count(replayed) and replayed <= captured <= used:
                result["op_moss_flash_varlen_replayed"] = replayed
        if name == "moss_int8_split":
            fused, tiled = op.get("fused"), op.get("tiled")
            if _count(fused) and _count(tiled) and fused + tiled == used:
                result["op_moss_int8_split_fused"] = fused
                result["op_moss_int8_split_tiled"] = tiled
        if name == "lokr_mix" and "lokr_projection" not in operators:
            # A separate count of fused residuals, independent of the W1 mix.
            fused = op.get("fused_projections")
            if _count(fused) and fused:
                result["op_lokr_projections"] = fused
    count = operators.get("moss_projection_counts")
    if isinstance(count, dict):
        for key in ("forward", "backward", "original", "replays", "expected_forward", "expected_backward"):
            if _count(count.get(key)):
                result[f"moss_projection_{key}"] = count[key]
        if count.get("matched") is False:
            result["moss_projection_mismatch"] = 1
    attention = operators.get("attention")
    observed = attention.get("observed") if isinstance(attention, dict) else None
    if isinstance(observed, dict):
        for name in _BACKENDS:
            count = observed.get(name)
            if _count(count) and 0 < count <= 16:
                result["attention_probes_" + name] = count
    return result
