"""Audit dense MOSS projection work at run end without probes or device synchronization."""


def projection_counts(model, operators, batches, targets):
    layers = getattr(model, "layers", ())
    gemm = operators.get("int8_gemm", {})
    if not (batches and layers and "forward_calls" in gemm and hasattr(model, "cached_gates")):
        return None
    extra = sum(operators.get(name, {}).get("projected", 0)
                for name in ("moss_frozen_ffn", "moss_residual_fusion"))
    forward = gemm["forward_calls"] + extra
    backward = gemm["backward_calls"]
    report = dict(microbatches=batches, forward=forward, backward=backward, fused_prefix=extra)
    budget = operators.get("moss_cache_policy") or operators.get("moss_cache")
    # Projections are counted even for ineligible layouts. Only compare with
    # the dense formula when no teacher, validation or non-split batch shares
    # these counters. Never label a partial model as a failed optimization.
    if (not budget or budget.get("microbatches") != batches or budget.get("disabled")
            or budget.get("oversize") or getattr(model, "joint_forwards", batches) != batches):
        return report
    depth = len(layers) - model.uncheckpointed_prefix
    if (depth <= 0 or len(targets) != 6 * depth or getattr(model, "chunked_blocks", 0)
            or "nvfp4_backward" in operators or "lokr_mix" in operators
            or "moss_int8_split" in operators or "expected_replays" not in budget):
        return report
    for layer in layers:
        if len(layer.proj) != 6 or not all(
                getattr(getattr(p, "base", p), "gemm_plan", None) for p in layer.proj.values()):
            return report
    # In the first adapted block Q/K/V train the adapter only. Their input
    # belongs to the frozen prefix and has no gradient.
    original = len(layers) * 6 * batches
    expected = original + budget["expected_replays"]
    gradients = (6 * depth - 3) * batches
    return dict(report, original=original, replays=forward-original, expected_forward=expected,
                expected_backward=gradients, matched=forward == expected and backward == gradients)
