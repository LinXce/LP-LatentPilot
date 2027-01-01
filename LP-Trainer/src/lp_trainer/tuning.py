"""Small, explicit runtime sweeps. No model loading or hardware imports in this module."""

from copy import deepcopy

from .files import UserError
from .kernels.registry import allows
from .kernels.settings import validate_requests
from .plan import buckets

WARMUP = 2
MEASURE = 5
MIN_GAIN = 0.03
FIELDS = (
    "auto_offload", "activation_cache_mib", "activation_offload", "weight_prefetch",
    "prefetch_batches", "attention_backend", "compute_mode", "nvfp4_backward",
)


def candidates(cfg, *, fast=False, four_bit=False):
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
        validate_requests(trial)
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
            else:
                add("transfer", activation_offload=not runtime["activation_offload"])
    if allows(cfg, "weight_prefetch"):
        # On some cards auto and overlap select the very same buffers.
        # Measure the cost and memory benefit of disabling those buffers instead.
        add("overlap", weight_prefetch="off")
    if allows(cfg, "attention"):
        add("attention", attention_backend="flash" if runtime["attention_backend"] != "flash" else "auto")
    if fast and not accelerated and training["precision"] == "bf16":
        add("bf16", compute_mode="fast_bf16")
    if four_bit and "nvfp4_backward" in runtime and not runtime["nvfp4_backward"]:
        options_cfg = {**cfg, "runtime": {**runtime, "nvfp4_backward": True}}
        if allows(options_cfg, "nvfp4_backward"):
            add("nvfp4", nvfp4_backward=True)
    return options


def workload(checked, cfg):
    """Choose a heavy training bucket, excluding holdouts and respecting dynamic batch limits."""
    args = cfg["training"]
    # Bound repeats before constructing indices. No bucket needs more than
    # one full microbatch of any original image to choose a representative set.
    rows = [{**s, "repeats": min(s["repeats"], args["batch_size"])} for s in checked.samples
            if not s.get("validation")]
    groups = [g for g in buckets(args, rows, expand=True) if g.kept]
    if not groups:
        raise UserError("没有可用于测速的训练图片")

    def length(i):
        s = rows[i]
        return s.get("text_tokens", len(s["prompt"]))

    def cost(group):
        w, h = rows[group.indices[0]]["bucket"]
        return (min(group.kept, group.size) * (group.longest or w * h), max(map(length, group.indices)))

    group = max(groups, key=cost)
    size = min(group.kept, group.size)
    indices = sorted(group.indices, key=length, reverse=True)[:size]
    # Keep the real update size when possible. Very deep accumulation is
    # bounded for an interactive probe and disclosed in the result.
    accumulation = min(args["gradient_accumulation_steps"], checked.plan.batches, 8)
    samples = [{**rows[i], "repeats": accumulation} for i in indices]
    return samples, {"bucket": samples[0]["bucket"], "batch": size, "accumulation": accumulation,
                     "requested_accumulation": args["gradient_accumulation_steps"],
                     "warmup": WARMUP, "measured": MEASURE}


def probe_config(cfg, work):
    """Private configuration for timing updates, never a valid submission snapshot."""
    trial = deepcopy(cfg)
    trial["runtime"].update(cache_dir="", vae_batch_size=1, text_encoder_batch_size=1, kernel_profile=False)
    trial["training"].update(max_epochs=0, max_steps=WARMUP + MEASURE, gradient_every=0,
                             warmup_steps=0, warmup_ratio=0., hold_steps=0, schedule="constant",
                             batch_size=work["batch"], gradient_accumulation_steps=work["accumulation"])
    trial["sample"].update(prompts=[], at_start=False, at_end=False)
    return trial


def dispatch_issue(choice, stats, current):
    """Do not recommend a requested kernel if the worker used a fallback."""
    patch = choice["changes"]
    if patch.get("nvfp4_backward") and not stats.get("nvfp4_calls"):
        return "当前尺寸未调用 NVFP4，已沿用原算子"
    if (backend := patch.get("attention_backend")) and backend != "auto":
        if not stats.get("attention", {}).get(backend):
            return "本机本批次未命中指定的注意力后端"
    if patch.get("weight_prefetch") == "off" and current and not current.get("error") and not current.get("prefetch"):
        return "当前批次没有使用权重预取，无需关闭"
    return None


def recommend(results, budget_gib):
    """Rank actual successful update throughput only. Avoid small noisy regressions."""
    usable = [r for r in results if not r.get("error") and not r.get("inactive")
              and r.get("it_per_sec", 0) > 0 and
              (not budget_gib or r.get("peak_reserved_mib", float("inf")) <= budget_gib * 1024)]
    if not usable:
        return None
    current = next((r for r in usable if r["id"] == "current"), None)
    if current:
        # An isolated stall in the baseline can distort the aggregate. Require
        # a corresponding improvement in a typical step before recommending.
        usable = [r for r in usable if r is current or all(
            r.get(key, r["it_per_sec"]) >= current.get(key, current["it_per_sec"]) * (1 + MIN_GAIN)
            for key in ("it_per_sec", "median_it_per_sec"))]
    return max(usable, key=lambda row: row["it_per_sec"])["id"]
