"""Compare full updates at one effective batch, without editing training defaults."""

from copy import deepcopy
from heapq import nlargest

from .files import UserError
from .plan import buckets, training_plan
from .tuning import MEASURE, WARMUP, representative

GOALS = ("throughput", "memory", "balanced")
FIELDS = ("batch_size", "gradient_accumulation_steps")


def request(effective, goal, device):
    if type(effective) is not int or not 2 <= effective <= 64:
        raise UserError("自动批次的有效批量应为 2～64 的整数")
    if goal not in GOALS or (goal == "memory" and device != "cuda"):
        raise UserError("请选择吞吐量或均衡目标，最低显存仅适用于 CUDA")
    return [(effective // n, n) for n in range(min(8, effective), 0, -1) if not effective % n]


def _candidates(checked, cfg, effective, goal):
    args = cfg["training"]
    result, skipped = [], []
    for batch, accum in request(effective, goal, cfg["runtime"]["device"]):
        settings = dict(batch_size=batch, gradient_accumulation_steps=accum)
        trial = {**args, **settings}
        try:
            plan = training_plan(trial, checked.samples)
            if trial.get("dynamic_batch_size") and any(
                    g.kept and g.size < batch for g in buckets(trial, checked.samples)):
                raise UserError("动态批次会按 Token 预算缩小微批")
            if plan.dropped != checked.plan.dropped:
                raise UserError("会改变每轮丢弃的样本数")
            if plan.batches < accum:
                raise UserError("一轮内无法完成整组累积")
        except UserError as exc:
            skipped.append(dict(batch=batch, accumulation=accum, reason=str(exc)))
            continue
        changes = {k: v for k, v in settings.items() if args[k] != v}
        result.append(dict(id=f"batch_{batch}" if changes else "current", changes={},
                           training=changes, batch=batch, accumulation=accum,
                           steps_per_epoch=plan.steps_per_epoch, total_steps=plan.total_steps,
                           partial=plan.batch_min < batch or plan.batches % accum != 0))
    if not result:
        raise UserError("没有可比较的批次组合。" + skipped[0]["reason"])
    return sorted(result, key=lambda c: c["id"] != "current"), skipped


def search(checked, cfg, effective, goal, multi_bucket):
    """Identical examples, input order and frequency weights for every candidate."""
    options, skipped = _candidates(checked, cfg, effective, goal)
    rows = [s for s in checked.samples if not s.get("validation")]
    # Size one avoids partitioning by a candidate's dynamic microbatch. The
    # real per-candidate capacity, drop-last and warmup rules were checked above.
    args = dict(cfg["training"], batch_size=1, gradient_accumulation_steps=effective, drop_last=False)
    counts = [g.count for g in buckets(args, rows)]
    members = buckets(args, ({**r, "repeats": 1} for r in rows), expand=True)
    available = [(g, count) for g, count in zip(members, counts, strict=True) if count >= effective]
    if not available:
        raise UserError("没有分桶能提供一整组有效批量，请减小有效批量或检查重复次数")

    def length(i):
        return rows[i].get("text_tokens", len(rows[i]["prompt"]))

    def cost(pair):
        g = pair[0]
        w, h = rows[g.indices[0]]["bucket"]
        return g.longest or w * h, max(map(length, g.indices))

    first = max(available, key=cost)
    rest = [entry for entry in available if entry is not first]
    chosen = [first] + (nlargest(2, rest, key=lambda p: p[1]) if multi_bucket else [])
    samples, segments = [], []
    for group, count in chosen:
        # Keep only a bounded number of longest examples, even for very large
        # repeat counts. Do not synthesize copies beyond the actual exposure.
        chosen_indices = representative(rows, group.indices, effective, length, full_repeats=True)
        if len(chosen_indices) != effective:
            raise UserError("自动批次取样不足，请重新预检")
        samples.extend({**rows[i], "repeats": 1} for i in chosen_indices)
        segments.append(dict(bucket=samples[-effective]["bucket"], batch=effective, batches=count,
                             text_tokens=rows[max(chosen_indices, key=length)].get("text_tokens"), tokens=group.longest))
        if any(rows[i].get("regularization") == "preserve" for i in chosen_indices):
            segments[-1]["preservation"] = True
    train = cfg["training"]
    work = dict(bucket=segments[0]["bucket"], batch=train["batch_size"], effective_batch=effective,
                accumulation=train["gradient_accumulation_steps"], requested_accumulation=train["gradient_accumulation_steps"],
                multi_bucket=multi_bucket, segments=segments, goal=goal, skipped=skipped,
                covered_batches=sum(g["batches"] for g in segments), total_batches=sum(counts),
                slider_mode=cfg["data"].get("slider_mode", "off"), warmup=WARMUP, measured=MEASURE)
    return samples, work, options


def workload(work, option):
    if "effective_batch" not in work:
        return work
    case = deepcopy(work)
    case.update(batch=option["batch"], accumulation=option["accumulation"])
    for segment in case["segments"]:
        segment["batch"] = case["batch"]
    return case


def recommend(results, budget_gib, goal):
    """Fastest sustained rate, least reserved memory or within 5% of fastest."""
    def rate(r):
        return min(r["it_per_sec"], r.get("median_it_per_sec", r["it_per_sec"])) * r["batch"] * r["accumulation"]

    def memory(r):
        return r.get("peak_reserved_mib", float("inf"))

    usable = [r for r in results if not r.get("error") and not r.get("inactive")
              and r.get("it_per_sec", 0) > 0 and (not budget_gib or memory(r) <= budget_gib * 1024)]
    if not usable:
        return None
    fastest = max(usable, key=rate)
    if goal == "throughput":
        return fastest["id"]
    if goal == "balanced":
        usable = [r for r in usable if rate(r) >= .95 * rate(fastest)]
    return min(usable, key=lambda r: (memory(r), -rate(r)))["id"]
