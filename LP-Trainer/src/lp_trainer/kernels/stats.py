"""Small scalar summaries of existing dispatch events. No GPU or tensor imports."""

_OPERATORS = ("int8_gemm", "lora_backward", "lokr_mix", "muon_update", "nvfp4_backward", "weight_prefetch")
_BACKENDS = ("cudnn", "flash", "efficient", "math")
_INITIAL = ("prefetched_blocks", "retained_attention_blocks", "retained_blocks", "retained_projections", "cached_gates")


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


def dispatch_metrics(operators):
    """Both the journal reader and the transient speed probe use the same whitelist."""
    result = {}
    if not isinstance(operators, dict):
        return result
    for name in _OPERATORS:
        op = operators.get(name)
        if not isinstance(op, dict):
            continue
        used, calls = op.get("used"), op.get("calls")
        if not _count(used) or not _count(calls) or calls == 0 or used > calls:
            continue
        result[f"op_{name}_used"] = used
        result[f"op_{name}_calls"] = calls
        fallbacks = op.get("fallbacks")
        if isinstance(fallbacks, dict):
            mismatch = fallbacks.get("mismatch")
            if _count(mismatch) and 0 < mismatch <= calls - used:
                result[f"op_{name}_mismatch"] = mismatch
        if name == "lokr_mix":
            # A separate count of fused residuals, independent of the W1 mix.
            fused = op.get("fused_projections")
            if _count(fused) and fused:
                result["op_lokr_projections"] = fused
    attention = operators.get("attention")
    observed = attention.get("observed") if isinstance(attention, dict) else None
    if isinstance(observed, dict):
        for name in _BACKENDS:
            count = observed.get(name)
            if _count(count) and 0 < count <= 16:
                result["attention_probes_" + name] = count
    return result
