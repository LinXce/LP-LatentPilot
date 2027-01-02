"""Read-only workload forecast. All schedule counts are O(1) in the number of updates."""

import json
import logging
import math
import shutil
import sqlite3
import time
from pathlib import Path
from statistics import median

from lp_trainer.files import fingerprint
from lp_trainer.phase_memory import KINDS
from lp_trainer.plan import exports_comfy, exports_ema

from .timeline import events, ticks as _ticks


def workload(cfg, plan, start):
    lanes = events(cfg, plan, start)
    counts = {key: row["count"] * row["copies"] for key, row in lanes.items()}
    return {"remaining": plan["total_steps"] - start, "images": 0, "validation": 0, **counts}


def _prompt_pixels(sample):
    return sum(row["width"] * row["height"] if isinstance(row, dict)
               else sample["width"] * sample["height"] for row in sample["prompts"])


def cache_space(model, checked):
    """Private cache size, using the same content keys as encode(). No extra filesystem pass."""
    cfg = checked.parts["transformer"]["config"]
    items = checked.manifest
    sizes = {"F32": 4, "F16": 2, "BF16": 2}
    latents = masks = tokens = 0
    shapes, text, alpha = set(), set(), set()
    average = (checked.token_stats or {}).get("average")
    approximate = False
    from lp_trainer.data.sliders import images

    for row in images(items["samples"]):
        w, h = row["bucket"]
        area = (w // model.stride) * (h // model.stride)
        if row["latents"] not in shapes:
            latents += area * cfg["latent_channels"]
            shapes.add(row["latents"])
        if "mask" in row and row["mask"] not in alpha:
            masks += area
            alpha.add(row["mask"])
    from lp_trainer.data.caption_variants import texts

    for group in (texts(items["samples"]), items["conditions"].values()):
        for row in group:
            if row["text"] in text:
                continue
            text.add(row["text"])
            if not row.get("text_tokens"):
                approximate = True
            tokens += row.get("text_tokens") or average or 0
    latent_bytes = latents * sizes[model.cache_dtype("latents")] + masks * sizes[model.cache_dtype("mask")]
    text_bytes = round(tokens * cfg["text_dim"] * sizes[model.cache_dtype("text")])
    return dict(bytes=latent_bytes + text_bytes, text_estimated=approximate,
                text_unknown=approximate and not average)


def output_space(cfg, estimate, counts):
    sample = cfg["sample"]
    trainable = estimate["trainable"]
    width = 4 if cfg["output"]["precision"] == "fp32" else 2
    weights = trainable * width * counts["weights"]
    # Full optimizer slots, the FP32 trainable tensors and optional EMA are separate.
    each = 4 * trainable + estimate["optimizer_bytes"] + estimate["ema_bytes"]
    if exports_comfy(cfg):
        each += 4 * estimate.get("dora_channels", 0) * (1 + bool(estimate["ema_bytes"]))
    args = cfg.get("training", {})
    keep = args.get("checkpoint_keep", 0)
    timed = bool(args.get("checkpoint_minutes"))
    # A successor must be fully written before retirement. Do not count a final
    # state twice: it is separate and can take the same slot as that successor.
    slots = counts["states"]
    if keep:
        slots = min(keep + 1, counts["remaining"] if timed else slots)
    states = slots * each
    images = counts["images"] * _prompt_pixels(sample) * 3 // max(1, len(sample["prompts"]))
    disk = dict(weights_bytes=weights, states_bytes=states, images_bytes=images, total_bytes=weights + states + images)
    if keep or timed:
        disk.update(state_slots=slots, state_bytes=each, timed=timed, keep=keep)
    if reserve := args.get("checkpoint_reserve_gib"):
        disk["reserve_gib"] = reserve
    path = Path(cfg["output"]["parent"])
    try:
        volume = next(p for p in (path, *path.parents) if p.is_dir())
        disk["free_bytes"] = shutil.disk_usage(volume).free
    except (OSError, StopIteration):
        pass
    return disk


def profile(cfg):
    """Ignore output names, target length, sampling and optimizer scalar hyperparameters."""
    from .previous import LEGACY_CACHE_POLICY

    runtime = {k: v for k, v in cfg["runtime"].items() if k not in ("cache_dir", "kernel_profile", "reuse_base")}
    # Keep existing measurement keys when the previous scheduler would make
    # the same decision. Separate new active policies from the old timing pool.
    from lp_trainer.kernels.registry import MOSS_OPTIONS
    if runtime.get("moss_cache_policy") == "legacy":
        runtime.pop("moss_cache_policy")
    for key in (*MOSS_OPTIONS, "moss_flash_varlen", "async_activation_offload", "moss_fp32_residual",
                "moss_residual_rotation"):
        if not runtime.get(key):
            runtime.pop(key, None)
    if not runtime.get("auto_checkpoint"):
        runtime.pop("auto_checkpoint", None)
    for key in ("fp8_gemm", "grouped_gemm"):
        if runtime.get(key) == "off":
            runtime.pop(key)
    if runtime.get("nvfp4_forward") is False:
        runtime.pop("nvfp4_forward")
    if not runtime.get("adaptive_cache") or runtime.get("adaptive_cache_policy") == LEGACY_CACHE_POLICY:
        runtime.pop("adaptive_cache_policy", None)
    for key in ("lokr_mix", "lokr_projection", "norm_rope", "int8_decode", "fp8_decode", "convrot"):
        if runtime.get(key) == "auto":
            del runtime[key]
    args, data = cfg["training"], cfg["data"]
    batch = {k: args.get(k) for k in (
        "batch_size", "gradient_accumulation_steps", "max_batch_tokens", "token_bucketing",
        "dynamic_batch_size", "drop_last", "precision", "adapter_precision", "gradient_checkpointing",
        "optimizer", "muon_update", "muon_batch", "ema_device")}
    if args.get("moss_loss_by_noise"):
        batch["moss_loss_by_noise"] = True
    if args.get("moss_residual_interval"):
        batch["moss_residual_interval"] = args["moss_residual_interval"]
    if args.get("schedule") == "dual_cosine":
        batch["schedule"] = "dual_cosine"
    if args.get("moss_clean_end", "off") != "off":
        batch.update({k: v for k, v in args.items() if k.startswith("moss_clean_")})
    # Preserve historical speed matches for the original FP32/BF16 combination.
    if args.get("optimizer") == "muon":
        from lp_trainer.optimizer_spec import MUON_DEFAULTS

        batch.update({k: args[k] for k, v in MUON_DEFAULTS.items() if args.get(k, v) != v})
    elif args.get("optimizer") == "adamw" and args.get("adamw_update", "auto") != "auto":
        batch["adamw_update"] = args["adamw_update"]
    batch["ema"] = bool(args.get("ema_window"))
    if args.get("stages"):
        batch["stages"] = [{k: v for k, v in stage.items()
                            if k in ("targets", "blocks", "projections", "max_steps", "max_epochs", "stage_optimizer")}
                           for stage in args["stages"]]
    method = cfg["components"]["adapter"]
    sizes = {k: data.get(k) for k in ("resolution", "megapixels", "buckets", "max_tokens")}
    sizes.update((k, data[k]) for k in ("resolutions", "bucket_step") if data.get(k))
    if data.get("slider_mode", "off") != "off":
        sizes["slider_mode"] = data["slider_mode"]
        if data.get("slider_protect"):
            sizes["slider_protect"] = True
        if data["slider_mode"] == "text":
            sizes["slider_steps"] = data["slider_steps"]
    adapter = dict(cfg[method])
    for key, default in (("block_lr", []), ("block_ranks", []), ("dora", False), ("dora_lr_ratio", 1.)):
        if adapter.get(key) == default:
            adapter.pop(key)
    return fingerprint([cfg["components"], adapter, runtime, batch, sizes])


def measured_key(cfg):
    # Automatic operator selection needs stricter equivalence than an ETA.
    # Do not reuse timings across different update costs or sampled batches.
    args = cfg["training"]
    work = {key: args.get(key) for key in (
        "seed", "max_grad_norm", "gradient_every", "gradient_top_k", "timestep", "loss", "weighting",
    )}
    if args.get("optimizer") == "muon":
        work.update(ns_steps=args.get("ns_steps"), nesterov=args.get("nesterov"))
    data = cfg["data"]
    if data.get("slider_mode") == "off":
        data = {k: v for k, v in data.items() if not k.startswith("slider_")}
    elif not data.get("slider_protect"):
        data = {k: v for k, v in data.items() if not k.startswith("slider_protect")}
    from lp_trainer.kernels.hardware import flash_environment

    if env := flash_environment(cfg):
        work["flash_environment"] = env
    return fingerprint([profile(cfg), data, cfg["model"], work])


def _positive(x):
    return type(x) in (float, int) and 0 < x < 1e12 and math.isfinite(x)


def bucket_signature(rows):
    """Match actual training shapes and relative batch cost, independent of dataset size."""
    used = [r for r in rows if r["kept"] > 0]
    if not used:
        return None
    divisor = 0
    for row in used:
        divisor = math.gcd(divisor, row["kept"], row["batches"])
    shapes = []
    for row in used:
        shape = (row["width"], row["height"], row["kept"] // divisor, row["batches"] // divisor)
        if preserve := row.get("preserve_raw"):
            # The extra frozen pass depends on which shapes contain preservation
            # examples. Keep the original key for regular training and class images.
            unit = math.gcd(preserve, row["raw"])
            shape += (preserve // unit, row["raw"] // unit)
        shapes.append(shape)
    return fingerprint(sorted(shapes))


def history(store, cfg, identity, *, previous=None):
    # One bounded indexed query. Don't load raw step logs, model files, workflows or result arrays.
    with store.connection() as db:
        rows = db.execute("""
        SELECT r.id,r.name,r.status,r.updated,
         json_extract(s.data,'$.config') AS config,
         json_extract(s.data,'$.identity.data') AS dataset,
         json_extract(s.data,'$.identity.buckets') AS buckets,
         json_extract(s.data,'$.identity.hashes') AS hashes,
         r.start_step AS start_step, json_extract(r.plan,'$.total_steps') AS total_steps,
         json_extract(r.result,'$.metrics') AS metrics,
         json_array_length(r.result,'$.exports') AS weights,
         json_array_length(r.result,'$.checkpoints') + coalesce(json_extract(r.result,'$.retired_count'), 0) AS states,
         json_array_length(r.result,'$.samples') AS images,
         (SELECT created FROM events WHERE run=r.id AND kind='status'
            AND json_extract(data,'$.status')='starting' ORDER BY seq LIMIT 1) AS started,
         EXISTS(SELECT 1 FROM events WHERE run=r.id AND kind='live') AS interactive
        FROM runs r JOIN submissions s ON s.id=r.id
        WHERE r.status IN ('succeeded','stopped') AND r.base_model=? AND r.adapter=? AND r.device=?
        AND r.result IS NOT NULL AND json_valid(r.result) AND json_valid(s.data) AND json_valid(r.plan)
        ORDER BY r.created DESC LIMIT 16""",
                          (cfg["components"]["base_model"], cfg["components"]["adapter"],
                           cfg["runtime"]["device"])).fetchall()
    exact, similar = [], []
    signature = profile(cfg)
    for row in rows:
        try:
            args = json.loads(row["config"])
            metrics = json.loads(row["metrics"])
            if not _positive(metrics.get("updated")) or not _positive(metrics.get("update_seconds")):
                continue
            if any(x is not None and x != 0 and not _positive(x) for x in
                   (metrics.get(k) for k in ("save_seconds", "preview_seconds", "validation_seconds"))):
                continue
            hashes = json.loads(row["hashes"])
            if previous is not None and not previous and args.get("components") == cfg["components"]:
                from .previous import compare

                previous.update(compare(row, args, cfg, identity, hashes))
            if profile(args) != signature or hashes != identity.get("hashes"):
                continue
            same_data = row["dataset"] and row["dataset"] == identity.get("data")
            # A 512 px ceiling can yield a 256 px bucket. Old submissions with
            # no size summary remain eligible when the data digest matches.
            if not same_data and (not row["buckets"] or row["buckets"] != identity.get("buckets")):
                continue
            item = {**dict(row), "config": args, "metrics": metrics,
                    "rate": metrics["updated"] / metrics["update_seconds"]}
            (exact if same_data else similar).append(item)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            continue
    return (exact or similar), bool(exact)


def _preview_shape(sample):
    resolutions = {(p["width"], p["height"]) if isinstance(p, dict)
                   else (sample["width"], sample["height"]) for p in sample["prompts"]}
    return resolutions, sample.get("guidance", 1) > 1, sample.get("use_ema", False)


def phase_peaks(cfg, rows, counts):
    """Only use observed reservations from compatible work. No added model or log access."""
    if cfg.get("runtime", {}).get("device") != "cuda":
        return {}
    peaks = {}
    for row in rows:
        for kind in KINDS:
            value = row["metrics"].get(f"phase_{kind}_reserved_mib")
            if not _positive(value):
                continue
            try:
                other = row["config"]
                if kind == "sample" and (
                        not counts["images"] or not row["images"] or row["interactive"]
                        or row["metrics"].get("sample_errors")
                        or _preview_shape(cfg["sample"]) != _preview_shape(other["sample"])):
                    continue
                if kind == "save" and (bool(counts["states"]) != bool(row["states"])
                        or exports_comfy(cfg) != exports_comfy(other) or exports_ema(cfg) != exports_ema(other)):
                    continue
                if kind == "validation" and not counts["validation"]:
                    continue
            except (KeyError, ValueError, TypeError, AttributeError):
                continue
            peaks[kind] = max(peaks.get(kind, 0), value)
    return peaks


def _timings(cfg, rows, counts, estimate):
    save, image, validation, setup, ram, vram = [], [], [], [], [], []
    sample = cfg["sample"]
    for row in rows:
        m = row["metrics"]
        if _positive(m.get("peak_process_mib")):
            ram.append(m["peak_process_mib"])
        if _positive(m.get("peak_reserved_mib")):
            vram.append(m["peak_reserved_mib"])
        # Per-run setup covers the worker, model, preparation and cache stages. Never
        # count time spent queued or interactively paused as fixed overhead.
        started = row["started"]
        if not row["interactive"] and _positive(started):
            spent = sum(m.get(k) or 0 for k in ("update_seconds", "preview_seconds", "save_seconds",
                                                "validation_seconds"))
            overhead = row["updated"] - started - spent
            if 0 < overhead < 86400:
                setup.append(overhead)
        if _positive(m.get("save_seconds")) and row["weights"] + row["states"]:
            save.append(m["save_seconds"] / (row["weights"] + row["states"]))
        old = row["config"]["sample"]
        if (counts["images"] and row["images"] and _positive(m.get("preview_seconds"))
                and not row["interactive"] and not m.get("sample_errors") and old["prompts"]
                and (old.get("guidance", 1) > 1) == (sample.get("guidance", 1) > 1)
                and _prompt_pixels(old) * len(sample["prompts"]) == _prompt_pixels(sample) * len(old["prompts"])):
            image.append(m["preview_seconds"] * sample["steps"] / (row["images"] * old["steps"]))
        if _positive(m.get("validation_seconds")) and _positive(m.get("validation_examples")):
            start = row["start_step"]
            end = start + m["updated"]
            final = int(end == row["total_steps"])
            freq = row["config"]["data"]["validation_every"]
            checks = _ticks(start, end - final, freq, 0) + final
            if checks:
                validation.append(m["validation_seconds"] / (m["validation_examples"] * checks))
    return dict(setup=median(setup) if setup else None,
                save=median(save) * (counts["weights"] + counts["states"]) if save else None,
                sample=median(image) * counts["images"] if image else None,
                validation=median(validation) * counts["validation"] * estimate if validation else None,
                ram_mib=max(ram, default=None), reserved_mib=max(vram, default=None))


def forecast(store, tuner, cfg, view, identity):
    counts = workload(cfg, view["plan"], view.get("start_step", 0))
    result = {"counts": counts, "space": output_space(cfg, view["estimates"], counts),
              "timestamp": time.time()}
    if cache := view.get("encoding_cache"):
        size = cache["bytes"]
        space = result["space"]
        space.update(cache_bytes=size, text_estimated=cache["text_estimated"], text_unknown=cache["text_unknown"])
        space["total_bytes"] += size
        if cfg["runtime"].get("cache_dir"):
            space["shared_cache_max_bytes"] = size
    try:
        previous = {}
        rows, exact = history(store, cfg, identity, previous=previous)
        if previous:
            result["previous"] = previous
        timing = _timings(cfg, rows, counts, view.get("dataset", {}).get("validation_examples", 0))
    except (sqlite3.DatabaseError, ArithmeticError, ValueError, TypeError, KeyError, AttributeError):
        # Output counts and a recent probe still work without readable historical events.
        logging.warning("无法读取历史耗时，保留本次预检的工作量和空间估计", exc_info=True)
        rows, exact = [], False
        timing = _timings(cfg, [], counts, 0)
    if phases := phase_peaks(cfg, rows, counts):
        timing["phase_reserved_mib"] = phases
        timing["phase_source"] = "history" if exact else "similar"
    rates = [r["rate"] for r in rows if _positive(r["rate"])]
    probe = tuner.measurement(cfg, identity) if tuner else None
    source = "history" if exact else "similar"
    if not exact and probe and _positive(probe.get("it_per_sec")):
        rates = [probe["it_per_sec"]]
        source = "probe"
        if _positive(probe.get("peak_reserved_mib")):
            timing["reserved_mib"] = probe["peak_reserved_mib"]
    if rates:
        result.update(source=source, rate=median(rates), rate_min=min(rates), rate_max=max(rates),
                      observations=len(rates))
    result["timing"] = timing
    return result
