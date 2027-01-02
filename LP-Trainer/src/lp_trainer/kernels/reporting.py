"""Aggregate existing per-run counters once, without retaining tensors or synchronizing the device."""

_PLANS = {
    "fp8_plan": "fp8_gemm",
    "grouped_plan": "grouped_gemm",
    "nf4_usage": "nf4_decode",
    "nvfp4_usage": "nvfp4_decode",
    "nvfp4_forward_plan": "nvfp4_forward",
    "single_plan": "moss_single_attention",
    "flash_plan": "moss_flash_varlen", "activation_plan": "async_activation_offload",
    "split_plan": "moss_int8_split", "projection_budget": "moss_cache_policy",
    "gemm_plan": "int8_gemm", "rotation_plan": "convrot", "down_plan": "lora_down",
    "input_plan": "moss_input", "gate_plan": "moss_gate", "replay_budget": "moss_cache",
    "nvfp4_plan": "nvfp4_backward", "projection_stream": "weight_prefetch",
    "norm_usage": "norm_rope", "decode_usage": "int8_decode", "fp8_usage": "fp8_decode",
}
_UNOBSERVED = {
    "fp8_decode": "no_fp8",
    "nf4_decode": "decoder_unavailable",
    "nvfp4_decode": "decoder_unavailable",
    "convrot": "no_rotation",
    "int8_decode": "no_decode",
    "ffn_gate": "no_gates",
    "ffn_chunks": "no_chunks",
    "weight_prefetch": "no_transfer",
}


def emit_dispatch(run, session, adapter, optimizer, attention, eligible, updates, *, batches=0, probe=False):
    """Use the same execution evidence for the durable log and local measurements."""
    operators = {}
    for name, plan in getattr(session, "boundary_plans", {}).items():
        operators[name] = plan.summary()
    for attr, name in _PLANS.items():
        if plan := getattr(session, attr, None):
            if name == "moss_cache" and plan is getattr(session, "projection_budget", None):
                continue
            operators[name] = plan.summary()
    if order := getattr(getattr(session, "gemm_plan", None), "token_order", None):
        operators["moss_tile_order"] = order.summary()
    for owner, attr, name in ((adapter, "grad_plan", "lora_backward"), (optimizer, "kernel_plan", "muon_update")):
        if plan := getattr(owner, attr, None):
            operators[name] = plan.summary()
    if plan := getattr(adapter, "mix_plan", None):
        if plan.kernels:
            operators["lokr_mix"] = plan.summary()
            # Older readers got one combined number. New events give each
            # implementation its own denominator, including projection-only runs.
            operators["lokr_mix"].pop("fused_projections", None)
        if backward := getattr(plan, "backward", None):
            operators["moss_lokr_backward"] = backward.summary()
        if plan.projection is not None:
            operators["lokr_projection"] = plan.projection.summary()
    if eligible.get("lora_forward") == "candidate" and hasattr(adapter, "forward_summary"):
        if summary := adapter.forward_summary():
            used, skipped = summary["fused_calls"], summary["fallback_calls"]
            operators["lora_forward"] = dict(used=used, calls=used + skipped,
                                             fallbacks={"addmm": skipped} if skipped else {})
    if eligible.get("adamw_update") == "candidate" and optimizer.param_groups[0].get("fused"):
        operators["adamw_update"] = dict(used=updates, calls=updates)
    for attr, name in (("chunked_blocks", "ffn_chunks"), ("gate_blocks", "ffn_gate")):
        if count := getattr(session.model, attr, 0):
            operators[name] = dict(used=count, calls=count)
    if attention:
        operators["attention"] = attention.summary()
    if (report := getattr(session, "transfer_report", None)) and "weight_prefetch" not in operators:
        window = getattr(session, "prefetch_window", None)
        operators["weight_prefetch"] = report | (window.summary() if window else {})
    if batches and "int8_gemm" in operators:
        from .moss_counts import projection_counts

        audit = projection_counts(session.model, operators, batches, getattr(adapter, "targets", ()))
        if audit:
            operators["moss_projection_counts"] = audit
    # Never infer hits from successful installation. A candidate can be
    # bypassed entirely, e.g. GEMM already incorporated dequantization.
    unused = {k: _UNOBSERVED.get(k, "not_observed") for k, state in eligible.items()
              if state == "candidate" and k not in operators}
    if operators or unused or probe:
        run.emit("kernel_dispatch", operators=operators, unused=unused)
