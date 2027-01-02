"""Small, explicit runtime sweeps. No model loading or hardware imports in this module."""

from copy import deepcopy
from heapq import nlargest

from . import tuning_moss
from .files import UserError
from .kernels.registry import MOSS_OPTIONS, allows
from .kernels.settings import validate_requests
from .plan import buckets
from .tuning_choice import best

WARMUP = 2
MEASURE = 5
# May only try the unfused alternative when this workload actually ran the
# accelerated implementation. Never change quantization or optimizer precision.
NATIVE_ALTERNATIVES = ("lokr_mix", "lokr_projection", "fp8_decode", "convrot", "norm_rope", "int8_decode")
MOSS_TRANSFERS = ("moss_flash_varlen", "async_activation_offload")
OBSERVED_KERNELS = ("int8_gemm", "lora_backward", *NATIVE_ALTERNATIVES)
FIELDS = (
    "auto_offload", "activation_cache_mib", "activation_offload", "weight_prefetch",
    "prefetch_batches", "attention_backend", *MOSS_TRANSFERS, "compute_mode", "nvfp4_backward", "ffn_gate_cache",
    *OBSERVED_KERNELS, *MOSS_OPTIONS,
)


def candidates(cfg, *, fast=False, four_bit=False, optimize=False):
    """Keep the user's numerical mode unless explicitly included in this run."""
    runtime = cfg["runtime"]
    options = [{"id": "current", "changes": {}}]
    training = cfg["training"]

    def add(name, **patch):
        changes = {key: v for key, v in patch.items() if runtime.get(key) != v}
        if not changes or any(opt["changes"] == changes for opt in options):
            return
        if not changes.keys() <= set(FIELDS):
            raise ValueError("未知的测速选项")
        trial = {**cfg, "runtime": {**runtime, **changes}}
        try:
            validate_requests(trial)
        except UserError:
            # An enabled operator may depend on the cache or backend being
            # changed. Skip that trial without invalidating the current graph.
            return
        options.append({"id": name, "changes": changes})

    if runtime["device"] == "cpu":
        if runtime["ram_cache_mib"]:
            add("prefetch", prefetch_batches=0 if runtime["prefetch_batches"] else 2)
        return options
    low = runtime["low_vram"]
    accelerated = runtime["compute_mode"] != "deterministic"
    if not low:
        if not runtime["auto_offload"]:
            add("placement", auto_offload=True)
        if training["gradient_checkpointing"]:
            if accelerated and not runtime["activation_offload"]:
                add("activations", activation_cache_mib=0 if runtime["activation_cache_mib"] else -1)
            elif not runtime.get("async_activation_offload"):
                add("transfer", activation_offload=not runtime["activation_offload"])
    for key in MOSS_TRANSFERS:
        if key not in runtime or (key == "moss_flash_varlen" and training.get("batch_size", 1) < 2):
            continue
        if allows({**cfg, "runtime": {**runtime, key: True}}, key):
            add(key, **{key: not runtime[key]})
    if allows(cfg, "weight_prefetch"):
        # On some cards auto and overlap select the very same buffers.
        # Measure the cost and memory benefit of disabling those buffers instead.
        add("overlap", weight_prefetch="off")
    if allows(cfg, "attention") and not runtime.get("moss_flash_varlen"):
        add("attention", attention_backend="flash" if runtime["attention_backend"] != "flash" else "auto")
    if fast and not accelerated and training["precision"] == "bf16":
        add("bf16", compute_mode="fast_bf16")
    if four_bit and "nvfp4_backward" in runtime and not runtime["nvfp4_backward"]:
        options_cfg = {**cfg, "runtime": {**runtime, "nvfp4_backward": True}}
        if allows(options_cfg, "nvfp4_backward"):
            add("nvfp4", nvfp4_backward=True)
    if optimize and accelerated and not low:
        tuning_moss.propose(cfg, add)
    return options


def refinement(cfg, results, budget_gib):
    """A bounded second pass based on actual first-pass execution, never a precision search."""
    runtime = cfg["runtime"]
    if (runtime["device"] != "cuda" or runtime["compute_mode"] == "deterministic"
            or runtime["low_vram"] or not results):
        return []
    baseline = results[0]
    extra = []

    def add(name, **patch):
        changes = {k: v for k, v in patch.items() if runtime.get(k) != v}
        if (not changes or not changes.keys() <= set(FIELDS) or len(extra) >= 3
                or any(c["changes"] == changes for c in (*results, *extra))):
            return
        try:
            validate_requests({**cfg, "runtime": {**runtime, **changes}})
        except UserError:
            return
        extra.append({"id": name, "changes": changes})

    limit_mib = budget_gib * 1024 or float("inf")
    if tuning_moss.packed_replay(results, limit_mib):
        add("moss_packed_replay", moss_flash_varlen=True, moss_cache_policy="cost")
    if patch := tuning_moss.combined(results, baseline, limit_mib):
        add("moss_combined", **patch)
    # Compare a midpoint between the actual retained amount and zero. Stay
    # below a manually specified cap and avoid a no-op on very small plans.
    mib = baseline.get("activation_mib", 0)
    if mib >= 128 and runtime.get("activation_cache_mib", -1) != 0 and not runtime["activation_offload"]:
        midpoint = int(mib // 128) * 64
        limit = runtime.get("activation_cache_mib", -1)
        if limit < 0 or midpoint < limit:
            add("midpoint", activation_cache_mib=midpoint)
    if baseline.get("gates") and allows(cfg, "ffn_gate"):
        add("gates", ffn_gate_cache=False)
    counters = baseline.get("execution") or {}
    # Spend at most one of the three slots on the most frequently used LoKr
    # path before optional changes to placement or combined trials.
    lokr = [k for k in ("lokr_mix", "lokr_projection")
            if counters.get(f"op_{k}_used") and allows(cfg, k)]
    if lokr:
        key = max(lokr, key=lambda k: counters[f"op_{k}_used"])
        add(key + "_native", **{key: "legacy"})
    if not baseline.get("prefetch") and runtime.get("weight_prefetch") != "overlap":
        add("prefetch_on", weight_prefetch="overlap")
    # Only combine measured changes that individually improved rate or
    # reduced a memory overrun. Measure the combination before recommending.
    choices = []
    for row in results[1:]:
        if (not row.get("it_per_sec") or row.get("error") or row.get("inactive")
                or row["changes"].keys() & {"compute_mode", "nvfp4_backward"}):
            continue
        if (row["it_per_sec"] > baseline.get("it_per_sec", 0)
                or (budget_gib and baseline.get("peak_reserved_mib", 0) > budget_gib * 1024
                    and row.get("peak_reserved_mib", float("inf")) < baseline["peak_reserved_mib"])):
            choices.append(row)
    if len(choices) >= 2:
        first, second = sorted(choices, key=lambda s: -s["it_per_sec"])[:2]
        if first["changes"].keys().isdisjoint(second["changes"]):
            add("combined", **(first["changes"] | second["changes"]))
    # Spend any remaining slots on the actual workload. Do not disable a
    # fusion which never ran, or force a path that failed a numerical guard.
    if allows(cfg, "int8_gemm"):
        if counters.get("op_int8_gemm_used"):
            add("gemm_native", int8_gemm="legacy")
        elif (counters.get("op_int8_gemm_calls") and not counters.get("op_int8_gemm_mismatch")
              and runtime.get("int8_gemm") == "auto"):
            add("gemm_fused", int8_gemm="fused")
    if counters.get("op_lora_backward_used") and allows(cfg, "lora_backward"):
        add("backward_native", lora_backward="legacy")
    for key in NATIVE_ALTERNATIVES:
        if counters.get(f"op_{key}_used") and allows(cfg, key):
            add(key + "_native", **{key: "legacy"})
    return extra


def caption_cost(row):
    """Plan for any cached caption option, including a longer alternate."""
    if "budget_text" in row:
        return row["budget_text"]
    if "text_tokens" in row:
        return row["text_tokens"]
    return max([len(row["prompt"]), *(len(s["prompt"]) for s in row.get("caption_variants", ()))])


def _different_lengths(rows, group, chosen, length):
    # A repeated longest example would make a real mixed-length bucket look
    # entirely uniform. Preserve peak length, shape, size and teacher count.
    if not 2 <= len(chosen) <= 8 or len(set(map(length, chosen))) != 1:
        return chosen
    largest = length(chosen[0])
    by_policy = {}
    for i in group:
        size = length(i)
        if size < largest:
            policy = rows[i].get("regularization")
            if policy not in by_policy or length(by_policy[policy]) < size:
                by_policy[policy] = i
    for j in reversed(range(len(chosen))):
        if (other := by_policy.get(rows[chosen[j]].get("regularization"))) is not None:
            return [*chosen[:j], other, *chosen[j+1:]]
    return chosen


def representative(rows, indices, size, length, *, full_repeats=False):
    """Keep long examples, including actual teacher work, without expanding a large epoch."""
    def repeats(i):
        if not full_repeats:
            return 1
        return size if rows[i].get("text_slider") else rows[i]["repeats"]

    def teacher(i):
        return rows[i].get("regularization") == "preserve"

    def take(pool, count):
        selected = []
        if count:
            for i in nlargest(count, pool, key=length):
                selected.extend([i] * min(count - len(selected), repeats(i)))
                if len(selected) == count:
                    break
        return selected

    prior = sum(repeats(i) for i in indices if teacher(i))
    if not prior:
        return take(indices, size)
    total = sum(repeats(i) for i in indices)
    count = max(1, (prior * size + total // 2) // total)
    anchors = take((i for i in indices if teacher(i)), count)
    others = take((i for i in indices if not teacher(i)), size - count)
    # Spread expensive rows across the effective batch. Every candidate sees
    # the same order, even though microbatch boundaries move.
    a, b = iter(anchors), iter(others)
    return [next(a) if i * count // size != (i - 1) * count // size else next(b) for i in range(size)]


def workload(checked, cfg, *, multi_bucket=False):
    """Choose real training batches. Frequency uses uncapped repeats, even for large sets."""
    args = cfg["training"]
    rows = [s for s in checked.samples if not s.get("validation")]
    # Bound the index buffer independently of the user's repeat count.
    capped = ({**s, "repeats": min(s["repeats"], args["batch_size"])} for s in rows)
    groups = []
    for actual, group in zip(buckets(args, rows), buckets(args, capped, expand=True), strict=True):
        if actual.kept:
            group.count, group.dropped = actual.count, actual.dropped
            groups.append(group)
    if not groups:
        raise UserError("没有可用于测速的训练图片")

    def length(i):
        return caption_cost(rows[i])

    def cost(group):
        w, h = rows[group.indices[0]]["bucket"]
        return (min(group.kept, group.size) * (group.longest or w * h), max(map(length, group.indices)))

    def frequency(group):
        return (group.kept + group.size - 1) // group.size

    heaviest = max(groups, key=cost)
    chosen = [heaviest]
    if multi_bucket:
        # Favor coverage but include a different resolution before repeating a token band.
        rest = sorted((g for g in groups if g is not heaviest), key=frequency, reverse=True)
        if rest:
            chosen.append(rest.pop(0))
        if rest:
            sizes = {tuple(rows[g.indices[0]]["bucket"]) for g in chosen}
            chosen.append(next((g for g in rest if tuple(rows[g.indices[0]]["bucket"]) not in sizes), rest[0]))
    accumulation = min(args["gradient_accumulation_steps"], checked.plan.batches, 8)
    samples, segments = [], []
    for group in chosen:
        size = min(group.kept, group.size)
        indices = representative(rows, group.indices, size, length)
        if cfg.get("runtime", {}).get("device") == "cuda" and "moss_flash_varlen" in cfg["runtime"]:
            indices = _different_lengths(rows, group.indices, indices, length)
        samples.extend({**rows[i], "repeats": accumulation} for i in indices)
        longest = rows[max(indices, key=length)]
        segments.append({"bucket": rows[indices[0]]["bucket"], "batch": size,
                         "batches": frequency(group), "tokens": group.longest,
                         "text_tokens": longest.get("budget_text", longest.get("text_tokens"))})
        if any(rows[i].get("regularization") == "preserve" for i in indices):
            segments[-1]["preservation"] = True
    # A timing probe uses its own explicit microbatch order and short horizon.
    for row in samples:
        row.pop("data_end", None)
        row.pop("data_by_epoch", None)
    return samples, {"bucket": segments[0]["bucket"], "batch": segments[0]["batch"],
                     **({"stage_scope": "all"} if args.get("stages") else {}),
                     "accumulation": accumulation, "multi_bucket": multi_bucket, "segments": segments,
                     "covered_batches": sum(g["batches"] for g in segments), "total_batches": checked.plan.batches,
                     "slider_mode": cfg.get("data", {}).get("slider_mode", "off"),
                     "requested_accumulation": args["gradient_accumulation_steps"],
                     "warmup": WARMUP, "measured": MEASURE}


def probe_batches(work):
    """Homogeneous consecutive windows, using the sample order from build_manifest."""
    start = 0
    for segment in work["segments"]:
        size = segment["batch"]
        stop = start + work.get("effective_batch", size)
        if "effective_batch" in work:
            group = [list(range(i, i + size)) for i in range(start, stop, size)]
        else:
            group = [list(range(start, stop))] * work["accumulation"]
        yield from group * (WARMUP + MEASURE)
        start = stop


def probe_config(cfg, work):
    """Private configuration for timing updates, never a valid submission snapshot."""
    trial = deepcopy(cfg)
    # A short window measures the full adapter, including the largest optimizer
    # state. Never truncate a sequence of user-defined phases to fit the probe.
    trial.get("data", {}).pop("stages", None)
    if trial["training"].get("stages"):
        trial["training"].update(stages=[], stage_optimizer="restart")
    trial["runtime"].update(cache_dir="", vae_batch_size=1, text_encoder_batch_size=1, kernel_profile=False)
    trial["training"].update(max_epochs=0, max_steps=(WARMUP + MEASURE) * len(work["segments"]),
                             extra_steps=0, gradient_every=0, warmup_steps=0, warmup_ratio=0.,
                             hold_steps=0, schedule="constant", drop_last=False,
                             gradient_accumulation_steps=work["accumulation"])
    trial["sample"].update(prompts=[], at_start=False, at_end=False)
    return trial


def dispatch_issue(choice, stats, current):
    """Do not recommend a requested kernel if the worker used a fallback."""
    patch = choice["changes"]
    execution = stats.get("execution") or {}
    if choice.get("id") == "moss_packed_replay" and not execution.get("op_moss_flash_varlen_replayed"):
        return "本次未复用 Flash 变长注意力结果，已排除该组合"
    if execution.get("moss_projection_mismatch"):
        return "投影实测调用次数与缓存计划不一致，已排除该方案"
    if reason := tuning_moss.issue(patch, execution, (current or {}).get("execution") or {}):
        return reason
    if any(v for k, v in execution.items() if k.endswith("_mismatch")):
        return "算子未通过本次数值校验，已排除该方案"
    for key in patch.keys() & set(MOSS_TRANSFERS):
        hit = execution.get(f"op_{key}_used", 0)
        if patch[key] and not hit:
            return ("本次没有命中 Flash 变长注意力，请检查同批文本长度与 Flash 内核" if key == "moss_flash_varlen"
                    else "本次没有命中异步激活预取，请检查锁页内存和重算设置")
        if not patch[key] and (hit or not ((current or {}).get("execution") or {}).get(f"op_{key}_used")):
            return "未观察到基准与关闭后之间的算子差异"
    for key in OBSERVED_KERNELS:
        if patch.get(key) == "legacy":
            if not ((current or {}).get("execution") or {}).get(f"op_{key}_used"):
                return "基准批次未命中该算子，无需关闭"
            if execution.get(f"op_{key}_used"):
                return "关闭后仍有调用，未采用该方案"
    if patch.get("int8_gemm") == "fused" and not execution.get("op_int8_gemm_used"):
        return "本次没有实际调用 INT8 矩阵融合"
    if patch.get("ffn_gate_cache") is False and current and not current.get("gates"):
        return "当前批次没有使用门控缓存"
    if patch.get("weight_prefetch") == "overlap" and not stats.get("prefetch"):
        return "本机当前放置方案无法启用权重预取"
    if (choice.get("id") == "midpoint" and current and
            stats.get("activation_mib") == current.get("activation_mib")):
        return "调整缓存上限后，实际保留的激活量没有变化"
    if patch.get("nvfp4_backward") and not stats.get("nvfp4_calls"):
        return "当前尺寸未调用 NVFP4，已沿用原算子"
    if (backend := patch.get("attention_backend")) and backend != "auto":
        if not stats.get("attention", {}).get(backend):
            return "本机本批次未命中指定的注意力后端"
    if patch.get("weight_prefetch") == "off" and current and not current.get("error") and not current.get("prefetch"):
        return "当前批次没有使用权重预取，无需关闭"
    return None


def recommend(results, budget_gib, strategy="speed"):
    row = best([results], budget_gib * 1024, strategy)
    return row["id"] if row else None
