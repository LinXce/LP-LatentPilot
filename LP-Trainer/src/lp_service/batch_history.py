"""Preflight hints for equivalent full updates. Measurements precede estimates."""
from lp_trainer import __version__
from lp_trainer.batch_search import FIELDS, request, summary
from lp_trainer.components.cache_speed import POLICIES
from lp_trainer.components.memory import device_budget, place
from lp_trainer.files import fingerprint
from lp_trainer.plan import training_plan, uses_tokens
from lp_trainer.tuning import MEASURE, WARMUP
from lp_trainer.tuning_choice import MIN_SAVING_MIB, batch_choices

from . import measurement_index as index

_NAME = "batch-measurements.json"
_GOALS = {"auto": "balanced", "speed": "throughput", "memory": "memory"}
_MEASURES = ("it_per_sec", "median_it_per_sec", "peak_reserved_mib")


def _key(cfg):
    # Include the full training schedule and current batch split. Do not match a
    # different training recipe on the strength of the same dataset alone.
    return fingerprint({k: cfg[k] for k in ("model", "components", cfg["components"]["adapter"],
                                              "data", "runtime", "training")})


def _eligible(cfg):
    args = cfg["training"]
    batch, accumulation = (args[k] for k in FIELDS)
    return (cfg["runtime"]["device"] == "cuda" and 2 <= batch * accumulation <= 64
            and accumulation <= 8 and not cfg["resume"]["state"] and not args.get("stages")
            and not cfg["data"].get("stages"))


def _full(source):
    return not source["partial"] and not source["dropped"]


def _compact(rows, source):
    # Treat the local index as untrusted input too. Only derive the two
    # integers from a validated, measured split. Never replay arbitrary keys.
    if not isinstance(rows, list) or not 2 <= len(rows) <= 8:
        return []
    result = []
    for item in rows:
        if not isinstance(item, dict) or item.get("error") or item.get("inactive"):
            continue
        batch, accum = item.get("batch"), item.get("accumulation")
        if type(batch) is not int or type(accum) is not int or not 1 <= batch <= 64 or not 1 <= accum <= 8:
            return []
        expected = dict(source, batch=batch, accumulation=accum)
        if (any(item.get(k) != v or type(item.get(k)) is not type(v) for k, v in expected.items())
                or batch * accum != source["batch"] * source["accumulation"]):
            continue
        id_ = "current" if batch == source["batch"] else f"batch_{batch}"
        if item.get("id") != id_ or item.get("changes") or not all(index.positive(item.get(k)) for k in _MEASURES):
            return []
        # The live path also checks measured images/s and operator mismatch flags.
        if not batch_choices([item], 0, batch * accum, True)["throughput"]:
            return []
        result.append({"id": id_, **expected, **{k: item[k] for k in _MEASURES}})
    if len(result) < 2 or result[0]["id"] != "current" or len({r["id"] for r in result}) != len(result):
        return []
    return result


def remember(home, cfg, result):
    work, machine = result["work"], result["machine"]
    source = work.get("source_plan")
    if (not _eligible(cfg) or not source or not _full(source) or result.get("cached") or work.get("profile")
            or machine.get("device") != "cuda" or machine.get("engine") != __version__ or not machine.get("driver")
            or work.get("measured") != MEASURE or work.get("warmup") != WARMUP or not result.get("inputs")
            or source["batch"] * source["accumulation"] != work.get("effective_batch")
            or [source["batch"], source["accumulation"]] != [cfg["training"][k] for k in FIELDS]):
        return
    if not (rows := _compact(result["results"], source)):
        return
    index.append(home, _NAME, dict(key=_key(cfg), inputs=result["inputs"], machine=index.device(machine),
                                   measured_at=result["measured_at"], multi_bucket=bool(work.get("multi_bucket")),
                                   covered=work["covered_batches"], results=rows))


def _better(row, base, budget, goal):
    if row["peak_reserved_mib"] > budget:
        return False
    if base["peak_reserved_mib"] > budget:
        return True
    speed = min(row[k] / base[k] for k in _MEASURES[:2])
    saving = base["peak_reserved_mib"] - row["peak_reserved_mib"]
    if goal == "memory":
        return saving >= MIN_SAVING_MIB
    return (speed >= POLICIES["speed"].min_throughput or
            (goal == "balanced" and speed >= POLICIES["balanced"].min_throughput and saving >= MIN_SAVING_MIB))


def _offer(sweeps, batch_size, budget, goal):
    first = sweeps[0]
    choice = batch_choices(first, budget, batch_size, True)[goal]
    if not choice or choice["id"] == "current":
        return None
    pairs = [(group[0], row) for group in sweeps for row in group if row["id"] == choice["id"]]
    fits = [_better(row, base, budget, goal) for base, row in pairs]
    worst = max(row["peak_reserved_mib"] for _, row in pairs)
    if not fits[0] or sum(fits) * 2 <= len(pairs) or worst > budget:
        return None
    return dict(goal=goal, current=first[0], suggested=pairs[0][1], measurements=len(pairs),
                worst_reserved_mib=worst, budget_mib=budget)


def _fit(cfg, checked, card, source, check):
    """Reduce a fixed microbatch only for a structural shortfall, never on transient load."""
    args, runtime = cfg["training"], cfg["runtime"]
    if (source["batch"] < 2 or uses_tokens(args) or runtime.get("low_vram")
            or cfg.get("data", {}).get("slider_mode", "off") != "off"):
        return
    cost = getattr(checked, "estimates", None) or {}
    preview = cost.get("schedule", {})
    if not preview.get("shortfall_bytes"):
        return
    total = card["total_mib"] * 2**20
    ceiling = min(total, device_budget(runtime) or total)
    available = min(ceiling, preview["available_bytes"])
    # Auto-offload may have increased temporarily. Recheck with the whole
    # configured budget before proposing a lasting edit to the workflow.
    if available <= 0 or place(cost, runtime, ceiling)[1] <= ceiling:
        return
    effective = source["batch"] * source["accumulation"]
    for batch, accum in reversed(request(effective, "memory", "cuda")):
        if batch >= source["batch"]:
            continue
        check()
        training = dict(args, batch_size=batch, gradient_accumulation_steps=accum)
        trial = dict(cfg, training=training)
        row = summary(training_plan(training, checked.samples), batch, accum)
        if row != dict(source, batch=batch, accumulation=accum):
            continue
        # The adapter layout, optimizer geometry and measured captions are
        # unchanged. Price actual buckets again with the same model estimator.
        estimate = checked.selection.model.estimate(
            trial, checked.parts, checked.samples, cost["trainable"],
            (checked.token_stats or {}).get("longest"), optimizer_bytes=cost["optimizer_bytes"])
        _, need = place(estimate, runtime, available)
        if 0 < need <= available:
            return dict(goal="fit", current=dict(source, planned_bytes=preview["planned_bytes"]),
                        suggested=dict(row, planned_bytes=need), available_bytes=available)


def select(home, cfg, checked, card, identity, decision, check=lambda: None):
    """Offer a change for manual approval only. Leave the compiled request intact."""
    if not card or not _eligible(cfg) or not identity.get("data") or not identity.get("hashes"):
        return
    goal = _GOALS.get(decision["strategy"]) if decision else "balanced"
    args = cfg["training"]
    source = summary(checked.plan, *(args[k] for k in FIELDS))
    if not goal or not _full(source) or not index.positive(card.get("free_mib")):
        return
    try:
        budget = min(card["free_mib"], card["total_mib"])
        if cfg["runtime"]["vram_budget_gib"] and not cfg["runtime"]["low_vram"]:
            budget = min(budget, cfg["runtime"]["vram_budget_gib"] * 1024)
        sweeps, newest = [], None
        key = inputs = None
        for report in index.reports(home, _NAME):
            if not index.same_card(report.get("machine"), card):
                continue
            if key is None:
                key, inputs = _key(cfg), index.signature(identity)
            if key != report.get("key") or inputs != report.get("inputs"):
                continue
            if newest and any(newest[k] != report.get(k) for k in ("multi_bucket", "covered")):
                continue
            if not (rows := _compact(report.get("results"), source)):
                return
            if type(report.get("covered")) is not int or not 0 < report["covered"] <= source["examples"]:
                return
            newest = newest or report
            sweeps.append(rows)
            if len(sweeps) == index.REPEATS:
                break
        effective = source["batch"] * source["accumulation"]
        if not newest:
            return _fit(cfg, checked, card, source, check)
        if not (offer := _offer(sweeps, effective, budget, goal)):
            return
        row = offer["suggested"]
        # Re-plan the selected candidate with the actual samples. Exact count
        # equality does not imply identical shuffled order or gradients.
        trial = {**args, **dict(zip(FIELDS, (row["batch"], row["accumulation"]), strict=True))}
        updated = training_plan(trial, checked.samples)
        if summary(updated, row["batch"], row["accumulation"]) != dict(
                source, batch=row["batch"], accumulation=row["accumulation"]):
            return
        return dict(**offer, measured_at=newest["measured_at"], covered=newest["covered"])
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return
