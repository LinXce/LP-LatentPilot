"""Price a whole backward pass before spending spare memory on checkpoint caches."""

from .adapters.base import uses_dropout
from .projection_policy import active_ranks, first_adapted
from .scheduling import MIB, PRESSURE_BYTES


def estimate(cfg, plan, extra_per_block, slack):
    """Only activations from the first trainable block onward need a gradient.

    Count the entire suffix, including frozen gaps and later frozen blocks. Do
    not multiply by accumulation steps. The training reserve, staging ring and
    allocator guard are never offered to the optional cache a second time.
    """
    runtime = cfg["runtime"]
    if not runtime.get("auto_checkpoint") or not cfg["training"]["gradient_checkpointing"]:
        return
    spec = plan["schedule"]
    spec["auto_checkpoint"] = True
    if spec["checkpoint"] in ("compact", "host"):
        spec["checkpoint_reason"] = "激活卸载需要保留梯度检查点"
        return
    if runtime.get("ffn_chunk_rows", -1) > 0:
        spec["checkpoint_reason"] = "手动 FFN 分块需要保留梯度检查点"
        return
    if spec["checkpoint"] == "fixed":
        spec["checkpoint_reason"] = ("额外激活缓存已关闭" if runtime.get("activation_cache_mib") == 0
                                     else "当前设备或计算模式使用固定重算")
        return
    if runtime.get("adaptive_cache") and spec["policy"] == "memory":
        spec["checkpoint_reason"] = "显存优先，保留梯度检查点"
        return
    adapter = cfg.get("components", {}).get("adapter")
    options = cfg.get(adapter, {})
    if (adapter != "lora" or options.get("dora") or uses_dropout(options)
            or cfg["training"].get("adapter_precision") == "fp32"):
        spec["checkpoint_reason"] = "当前微调配置沿用选择性重算"
        return
    depth = spec["depth"] - first_adapted(options)
    ranks = active_ranks(options, spec["depth"])
    if not extra_per_block or depth <= 0 or any(not rank or rank > 64 for rank in ranks):
        spec["checkpoint_reason"] = "当前层配置沿用选择性重算"
        return
    spec.update(checkpoint_span=depth, eager_bytes=depth * extra_per_block, eager_headroom_bytes=512 * MIB,
                reserve_slack_bytes=slack)


def fused_margin(plan, workspace):
    """Only charge multi-image workspace not already covered by the reserve floor."""
    spec = plan["schedule"]
    spec["eager_requires_fusion"] = True
    spec["eager_headroom_bytes"] = PRESSURE_BYTES + max(0, workspace - spec["reserve_slack_bytes"])


def prefix_limit(cfg, depth):
    """Do not let a legacy cache shortcut undo an automatic decision to recompute."""
    runtime = cfg["runtime"]
    if not runtime.get("auto_checkpoint"):
        return depth
    if runtime.get("adaptive_cache") and runtime.get("adaptive_cache_policy") == "memory":
        return depth // 2
    return max(0, depth - 1)


def decision(plan, runtime, free, need=0, prefetch=0):
    """One decision for both preview and live placement. A preview never binds free memory."""
    spec = plan["schedule"]
    if not spec.get("eager_bytes"):
        return {}
    if free is None:
        return dict(checkpoint_reason="启动时按实际可用显存决定重算范围")
    extra = spec["eager_bytes"]
    limit = runtime.get("activation_cache_mib", -1)
    if limit >= 0 and extra > limit * MIB:
        return dict(checkpoint_reason="免重算所需激活超过缓存上限")
    if need + prefetch + extra + spec["eager_headroom_bytes"] > free:
        return dict(checkpoint_reason="最大微批的全部激活放不下，按余量减少重算")
    return dict(checkpoint_eager=True, eager_planned_bytes=need + prefetch + extra,
                checkpoint_reason="最大微批的激活可放入预算，启动时免重算")


def resolve(plan, runtime, free, need, prefetch, *, fused=False):
    """Update only the worker's run-local schedule. Never modify the submitted settings."""
    spec = plan.get("schedule")
    if not spec or not spec.get("auto_checkpoint"):
        return 0
    spec.pop("checkpoint_eager", None)
    spec.pop("eager_planned_bytes", None)
    if spec.get("eager_requires_fusion") and not fused:
        spec["checkpoint_reason"] = "未启用融合算子，保留梯度检查点"
        return 0
    spec.update(decision(plan, runtime, free, need, prefetch))
    return spec["eager_bytes"] if spec.get("checkpoint_eager") else 0
