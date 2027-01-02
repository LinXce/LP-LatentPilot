"""Compare full updates at one effective batch, without editing training defaults."""

from copy import deepcopy
from heapq import nlargest

from .files import UserError
from .plan import buckets, training_plan
from .tuning import MEASURE, WARMUP, caption_cost, representative
from .tuning_choice import batch_choices

GOALS = ("throughput", "memory", "balanced")
FIELDS = ("batch_size", "gradient_accumulation_steps")


def request(effective, goal, device):
    if type(effective) is not int or not 2 <= effective <= 64:
        raise UserError("自动批次的有效批量应为 2～64 的整数")
    if goal not in GOALS or (goal == "memory" and device != "cuda"):
        raise UserError("请选择吞吐量或均衡目标，最低显存仅适用于 CUDA")
    return [(effective // n, n) for n in range(min(8, effective), 0, -1) if not effective % n]


def summary(plan, batch, accumulation):
    windows = getattr(plan, "data_stages", None)
    batches = [w["batches"] for w in windows] if windows else [plan.batches]
    result = dict(batch=batch, accumulation=accumulation, steps_per_epoch=plan.steps_per_epoch,
                  total_steps=plan.total_steps, examples=plan.examples, dropped=plan.dropped,
                  partial=plan.batch_min < batch or any(n % accumulation for n in batches))
    if windows:
        result.update(dataset_stage_count=len(windows), total_epochs=plan.total_epochs)
    return result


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
            windows = getattr(plan, "data_stages", None) or ()
            if plan.dropped != checked.plan.dropped or any(
                    row["dropped"] != checked.plan.data_stages[i]["dropped"] for i, row in enumerate(windows)):
                raise UserError("会改变每轮丢弃的样本数")
            if plan.batches < accum or any(row["batches"] < accum for row in windows):
                raise UserError("一轮内无法完成整组累积")
        except UserError as exc:
            skipped.append(dict(batch=batch, accumulation=accum, reason=str(exc)))
            continue
        changes = {k: v for k, v in settings.items() if args[k] != v}
        result.append(dict(id=f"batch_{batch}" if changes else "current", changes={},
                           training=changes, **summary(plan, batch, accum)))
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
        return caption_cost(rows[i])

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
        longest = rows[max(chosen_indices, key=length)]
        segments.append(dict(bucket=samples[-effective]["bucket"], batch=effective, batches=count,
                             text_tokens=longest.get("budget_text", longest.get("text_tokens")), tokens=group.longest))
        if any(rows[i].get("regularization") == "preserve" for i in chosen_indices):
            segments[-1]["preservation"] = True
    train = cfg["training"]
    work = dict(bucket=segments[0]["bucket"], batch=train["batch_size"], effective_batch=effective,
                source_plan=summary(checked.plan, *(train[k] for k in FIELDS)),
                accumulation=train["gradient_accumulation_steps"], requested_accumulation=train["gradient_accumulation_steps"],
                multi_bucket=multi_bucket, segments=segments, goal=goal, skipped=skipped,
                covered_batches=sum(g["batches"] for g in segments), total_batches=sum(counts),
                slider_mode=cfg["data"].get("slider_mode", "off"), warmup=WARMUP, measured=MEASURE)
    for row in samples:
        row.pop("data_end", None)
        row.pop("data_by_epoch", None)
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
    """Standalone, same-size workload. Service callers also know the device and target."""
    if type(budget_gib) not in (int, float):
        return None
    rows = [r for r in results if isinstance(r, dict)]
    counts = {r["batch"] * r["accumulation"] for r in rows
              if type(r.get("batch")) is int and type(r.get("accumulation")) is int
              and not r.get("error") and not r.get("inactive")}
    if len(counts) != 1:
        return None
    cuda = goal == "memory" or bool(budget_gib) or any("peak_reserved_mib" in r for r in rows)
    selected = batch_choices(rows, budget_gib * 1024, counts.pop(), cuda).get(goal)
    return selected and selected["id"]


def rate_report(report, goal, available_mib=0):
    """The goal has no effect on timed work. Reuse results without mutating the cache."""
    machine = report["machine"]
    cuda = machine["device"] == "cuda"
    limits = (report.get("budget_gib", 0) * 1024, machine.get("total_mib"), available_mib)
    budget = min((x for x in limits if x), default=0) if cuda else 0
    work = {**report["work"], "goal": goal}
    choices = batch_choices(report["results"], budget, work["effective_batch"], cuda)
    selected = choices.get(goal) or {}
    return {**report, "work": work, "batch_choices": choices, "selection_budget_mib": budget,
            "recommended": selected.get("id"), "saving": selected.get("saving")}
