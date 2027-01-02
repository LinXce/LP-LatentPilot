"""Single-device training. All externally visible steps are optimizer updates."""

import random
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch

from . import checkpoint
from .cache import Reader
from .components.adaptive import controller
from .components.base import TrainingSession
from .components.scheduling import checkpoint_stats
from .data.slider_options import active as slider_enabled
from .evaluation import Validation
from .files import UserError, plain_path, write_json
from .gradients import Gradients
from .kernels.profile import StepProfile
from .kernels.registry import allows, candidates
from .kernels.reporting import emit_dispatch
from .offload import PagedUpdates
from .optimization import Average, make_optimizer
from .phase_memory import DevicePeaks
from .plan import (
    cursor,
    data_window,
    epoch_batches,
    exports_ema,
    learning_rate,
    preview_due,
    save_due,
    scheduled_previews,
    training_plan,
)
from .prefetch import Lookahead
from .runtime import Meter, select_device, training_math
from .safety import AUTOMATIC, CheckpointPolicy
from .update_health import UpdateHealth


def update(session: TrainingSession, params, optimizer, args, reader, group, device, generator, *,
           schedule=None, monitor=None, offload=None, profile=None, pending_ema=None, another_step=False):
    optimizer.zero_grad(set_to_none=True)
    reduced = torch.zeros((), device=device)
    count = sum(len(indices) for indices in group)
    if profile:
        profile.mark("prepare")
    window = getattr(session, "prefetch_window", None)
    slider = getattr(session, "slider", None)
    with (offload.capture(params.values()) if offload is not None else nullcontext()) as staged:
        for pos, indices in enumerate(group):
            if schedule:
                schedule(pos)
            stream = getattr(session, "projection_stream", None)
            with stream.batch() if stream else nullcontext():
                if window:
                    window.begin_batch()
                prepared = slider.prepare(reader, indices, generator) if slider else None
                # Average the endpoints inside each pair. Count a short last
                # bucket by its actual examples and clip/update only once.
                # A protected slider adds another mean of two signed losses.
                # Backpropagate them separately to free each graph immediately.
                directions = len(prepared[0]) if slider else 1
                factor = len(indices) / (count * (2 if slider else 1))
                for side in range(directions):
                    scope = (slider.loss(prepared, side) if slider
                             else nullcontext(session.loss(reader, indices, generator)))
                    with scope as loss:
                        if pos == 0 and side == 0 and pending_ema is not None:
                            pending_ema.finish(during_forward=True)
                        if not torch.isfinite(loss):
                            raise UserError("损失出现非有限值，训练已停止")
                        if profile:
                            profile.mark("forward")
                        (loss * factor).backward()
                        reduced.add_(loss.detach(), alpha=factor)
                    if profile:
                        profile.mark("backward")
                del prepared
                if window:
                    window.end_batch(pos + 1 < len(group) or another_step)
    max_norm = args["max_grad_norm"] or float("inf")
    if offload is not None:
        norm = offload.step(optimizer, params.values(), staged, max_norm, monitor)
    else:
        if monitor is not None:
            monitor.before()
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), max_norm, error_if_nonfinite=True)
        if profile:
            profile.mark("clip")
        optimizer.step()
    if profile:
        profile.mark("paged_update" if offload is not None else "optimizer")
    return reduced.item(), norm.item(), count


def train(run, *, probe=None, probe_batches=None):
    started = time.monotonic()
    if run.stopping():
        run.emit("stopped", stage="train", saved=False)
        return 130
    reader = Reader(run)
    with Lookahead(reader, run) as ahead:
        return _train(run, reader, ahead, started, probe=probe, probe_batches=probe_batches)


def _train(run, reader, ahead, started, *, probe=None, probe_batches=None):
    cfg, samples = run.cfg, run.inputs["samples"]
    args, sample = cfg["training"], cfg["sample"]
    plan = training_plan(args, samples)
    windows = getattr(plan, "data_stages", None)
    accumulation = args["gradient_accumulation_steps"]
    target = plan.total_steps
    device = select_device(cfg)
    memory = DevicePeaks(device, probe=probe is not None)
    seed = args["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if run.stopping():
        run.emit("stopped", stage="train", saved=False)
        return 130
    from .models.load_progress import LoadStopped, building

    try:
        with building(run):
            session, adapter = run.selection.build(run, device, tokens=reader.max_training_tokens)
    except LoadStopped:
        run.emit("stopped", stage="train", saved=False)
        return 130
    if slider_enabled(cfg["data"]):
        from .slider import Slider

        session.slider = Slider(session, adapter)
    elif any(s.get("regularization") == "preserve" for s in samples):
        session.preservation_layers = tuple(adapter.targets.values())
    prepare = getattr(adapter, "prepare", None)
    if prepare and not any(cfg["resume"].values()):
        prepare(reader, session, device)
        if run.stopping():
            run.emit("stopped", stage="train", saved=False)
            return 130
    params = adapter.params
    after_update = getattr(adapter, "after_update", None)
    mode = cfg["runtime"].get("compute_mode", "deterministic")
    accelerated = mode != "deterministic" and device.type == "cuda"
    attention = None
    if accelerated and cfg["runtime"].get("kernel_mode") != "legacy":
        from .kernels.attention import Attention

        attention = getattr(session, "attention_plan", None) or Attention(cfg["runtime"].get("attention_backend", "auto"))

    def create_optimizer(groups):
        result = make_optimizer(groups, args, fused=accelerated and allows(cfg, "adamw_update"))
        if accelerated and allows(cfg, "muon_update"):
            from .kernels.muon_update import build

            result.kernel_plan = build(device, run.emit, auto=args.get("muon_update", "auto") == "auto", options=args)
        return result

    phases = None
    moving = params
    if stages := getattr(plan, "stages", None):
        from .phase_training import StageTraining

        phases = StageTraining(stages, adapter, create_optimizer)
        saved_path = cfg["resume"]["state"]
        # Restore the optimizer that produced the checkpoint. If this was the
        # last update of a stage, the next iteration performs the handoff.
        previous = checkpoint.state_header(Path(saved_path))["step"] if saved_path else 1
        optimizer = phases.enter(previous)
        moving = phases.active
    else:
        optimizer = create_optimizer(getattr(adapter, "optimizer_groups", None) or params.values())
    offload = None
    if cfg["runtime"].get("low_vram") and device.type == "cuda":
        offload = PagedUpdates(run.emit, pin=getattr(session.model, "pin_checkpoints", False))
    average = Average(args, target, device, accelerated=accelerated and cfg["runtime"].get("kernel_mode") != "legacy")
    observer = getattr(session, "observation", None)
    step, epoch, offset = 0, 0, 0
    if cfg["resume"]["state"]:
        step, epoch, offset = checkpoint.restore(
            Path(cfg["resume"]["state"]), run, params, optimizer, generator, device, average, phases=phases,
            observer=observer)
        if (epoch, offset) != cursor(step, plan.batches, accumulation, windows):
            raise UserError("保存点的数据游标与步数不一致")
    elif cfg["resume"]["weights"]:
        adapter.initialize(Path(cfg["resume"]["weights"]))

    run.check_initialization()
    validation = Validation(run, session, device)
    interval = args.get("gradient_every", 0)
    monitor = Gradients(moving, args["gradient_top_k"]) if interval else None
    start_step = step
    health = UpdateHealth(run.emit) if probe is None else None
    if health:
        health.stage(moving, start_step + 1)
    info = {**run.selection.ids, "layers": adapter.layer_count, "start_step": step,
            "offloaded": session.offloaded, "compute_mode": mode,
            "trainable": sum(p.numel() for p in params.values()), "examples": plan.examples,
            "validation_files": plan.validation_files, "validation_examples": len(validation.indices),
            "batches": plan.batches, "steps_per_epoch": plan.steps_per_epoch,
            "total_steps": target, "total_epochs": plan.total_epochs}
    if slider_enabled(cfg["data"]):
        info.update(slider_mode=cfg["data"]["slider_mode"], slider_strength=cfg["data"]["slider_strength"])
    if args["optimizer"] == "muon":
        from .optimizer_spec import muon_precisions

        info.update(muon_precisions(args))
    if accelerated:
        info["kernel_mode"] = cfg["runtime"].get("kernel_mode", "auto")
    profile = StepProfile.optional(cfg["runtime"], device)
    info["kernel_profile"] = profile is not None
    setup_seconds = time.monotonic() - started
    run.emit("training", **info, setup_seconds=round(setup_seconds, 4))
    if run.stopping():
        run.emit("stopped", step=step, saved=False)
        return 130
    if probe is None:
        write_json(run.directory / "training.started", {"run_id": run.run_id, **info}, replace=False)
    probe_warmup = getattr(run, "profile_warmup", None) if probe is not None else None
    eligible = {}
    if accelerated:
        capability = torch.cuda.get_device_capability(device) if device.type == "cuda" and not torch.version.hip else None
        eligible = candidates(cfg, run.parts.get("transformer"), run.resources, capability=capability)
        run.emit("kernel_plan", candidates=eligible)
    meter = Meter()
    microbatches = Counter()
    saved = exported = None
    exports = []
    save_seconds = preview_seconds = 0.

    adaptive = controller(run, session, device)
    policy = CheckpointPolicy(run, params) if probe is None else None
    disk_guard = False

    def save(weights=True, state=True, *, purpose="manual"):
        if state and purpose not in AUTOMATIC:
            policy.protect(step)
        weights = weights and step != exported
        state = state and step != saved
        if step == start_step or not (weights or state):
            return
        persist(weights, state, purpose)

    @memory.during("save")
    def persist(weights, state, purpose):
        nonlocal saved, exported, save_seconds
        before = time.monotonic()
        run.emit("saving", step=step, weights=weights, state=state)
        if state:
            path = checkpoint.save(run, params, optimizer, generator, device, step, epoch, offset, average, phases=phases,
                                   observer=observer, auxiliary=getattr(adapter, "checkpoint_aux", None),
                                   purpose=purpose, published=policy.published if purpose in AUTOMATIC else None)
            saved = step
            run.emit("checkpoint", **run.selection.ids, step=step, purpose=purpose,
                     path=path.relative_to(run.directory).as_posix())
            policy.committed(path, step)
        if weights:
            export_weights()
            exported = step
        save_seconds += time.monotonic() - before

    def export_weights():
        exports.clear()
        for shadow in ([None, average.shadow] if exports_ema(cfg) else [None]):
            path = plain_path(adapter.export(step, final=step == target, ema=shadow))
            if not path.is_relative_to(run.directory) or not path.is_file() or not path.stat().st_size:
                raise UserError(f"微调算法未在本次任务目录生成有效权重 {path}")
            relative = path.relative_to(run.directory).as_posix()
            if relative in exports:
                raise UserError("普通权重与 EMA 权重导出路径重复")
            exports.append(relative)
            audit = getattr(adapter, "export_audit", None)
            run.emit("export", **run.selection.ids, step=step, ema=shadow is not None, path=relative,
                     **({"verification": audit} if audit else {}))

    @memory.during("sample")
    def preview(display_epoch, source=reader):
        nonlocal preview_seconds
        before = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with average.for_sampling(params, sample["use_ema"]):
            errors = session.preview(source, step, display_epoch)
        preview_seconds += time.monotonic() - before
        return errors

    @memory.during("sample")
    def interactive(prompt):
        from .preview_inputs import manual

        nonlocal sample_errors
        with manual(run, session, reader, prompt) as source:
            errors = preview(finished_epoch, source)
            sample_errors += errors
        return (f"第 {step} 步采样有 {errors} 张失败，请查看日志" if errors else f"第 {step} 步临时采样已完成")

    initial_preview = probe is None and sample["at_start"] and scheduled_previews(sample)
    sample_errors = preview(epoch + int(offset > 0)) if initial_preview else 0

    def next_epoch():
        window = data_window(windows, step + 1) if windows else None
        # Keep the shuffle intact, but don't prefetch beyond a stage boundary.
        limit = offset + (window["end"] - step) * accumulation if window else None
        order = epoch_batches(samples, args["batch_size"], seed, epoch, settings=args,
                              data_end=window["data_end"] if window else None, limit=limit)
        return order, window

    window = None
    if probe_batches is not None:
        if probe is None or len(probe_batches) != target * accumulation:
            raise UserError("测速批次与更新计划不符")
        batches = probe_batches
    else:
        batches, window = next_epoch()
    while step < target and not run.stopping():
        memory.training()
        start = time.perf_counter()
        group = batches[offset:offset + accumulation]
        if adaptive:
            adaptive.upcoming(step - start_step, group)
            adaptive.poll(run, device, step - start_step, step)
        if phases and step == phases.current["end"]:
            average.finish()
            optimizer = phases.enter(step + 1, optimizer)
            moving = phases.active
            if health:
                health.stage(moving, step + 1)
            monitor = Gradients(moving, args["gradient_top_k"]) if interval else None
        lr = learning_rate(args, step + 1, target, stages=stages)
        if health:
            health.before(step + 1, lr)
        for group_options in optimizer.param_groups:
            group_options["lr"] = lr * group_options.get("lr_scale", 1.)
        schedule = ((lambda pos, rows=batches, start_at=offset: ahead.schedule(rows, start_at + pos))
                    if ahead.depth else None)
        record = monitor if interval and (step + 1 == target or (step + 1) % interval == 0) else None
        active = None
        if profile:
            warming = probe_warmup(step - start_step) if probe_warmup else step == start_step and target - start_step > 1
            active = profile.begin(warmup=warming)
            reader.profile = active
        if observer:
            if window:
                observer.begin(step + 1, target, steps_per_epoch=window["steps_per_epoch"],
                               epoch_cursor=(epoch, offset // accumulation))
            else:
                observer.begin(step + 1, target, steps_per_epoch=plan.steps_per_epoch)
        with training_math(accelerated, attention):
            loss, norm, count = update(session, moving, optimizer, args, reader, group, device, generator,
                                       schedule=schedule, monitor=record, offload=offload, profile=active,
                                       pending_ema=average if average.transfer is not None else None,
                                       another_step=step + 1 < target)
        if after_update:
            after_update()
        if health:
            health.after(step + 1, norm)
        average.update(params, defer=step + 1 < target and offload is None)
        if active:
            active.end(ema=average.enabled)
        step += 1
        finished_epoch = epoch + 1
        epoch, offset = cursor(step, plan.batches, accumulation, windows)
        observed = observer.finish() if observer else None
        stats = meter.update(start, target - step, count, loss=loss)
        if observed:
            stats.update(observed)
        if adaptive:
            adaptive.observe(step - start_step, group, stats["update_seconds"], target - step)
        microbatches.update(map(len, group))
        if record is not None:
            stats["gradients"] = record.after()
        if probe is not None:
            # A local speed probe shares the full update and placement paths.
            # Never create weights, run validation or render samples for it.
            probe(step, count, device)
            if probe_batches is not None:
                offset = step * accumulation
            elif not offset and step < target and not run.stopping():
                batches, window = next_epoch()
            continue
        if window:
            stats.update(data_stage_start=window["start"], data_stage_end=window["end"])
        stats.update(memory.reading())
        if profile and step < target and (snapshot := profile.preview()):
            run.emit("kernel_profile", **snapshot, step=step, partial=True)
        if validation.due(step, target) and not run.stopping():
            optimizer.zero_grad(set_to_none=True)
            try:
                with memory.during("validation"), training_math(accelerated, attention):
                    stats.update(validation.evaluate(reader, step))
            except Exception:
                # The update is already complete. Preserve it even when scoring fails.
                save(purpose="validation")
                raise
        if "slider_mode" in info:
            stats["slider_mode"] = info["slider_mode"]
        if phases:
            stats.update(phases.progress(step))
        run.emit("progress", step=step, total_steps=target, examples=count,
                 epoch=finished_epoch, total_epochs=plan.total_epochs, grad_norm=norm,
                 loss=loss, lr=lr, elapsed_seconds=round(time.monotonic() - started, 4), **stats)
        weights, state = save_due(args, step, epoch, not offset, target)
        timed = step < target and not state and policy.timed()
        if run.stopping():
            save(purpose="stop")
        elif step < target and policy.low_disk(weights or state or timed):
            disk_guard = True
            save(purpose="disk")
            break
        else:
            save(weights, state or timed, purpose="final" if step == target else "timer" if timed else "scheduled")
        if not run.stopping() and preview_due(sample, step, finished_epoch, not offset, target):
            sample_errors += preview(finished_epoch)
        if step < target and getattr(run, "boundary", None):
            run.boundary(run, step, save, interactive)
        if not offset and step < target and not run.stopping():
            batches, window = next_epoch()

    if probe is not None:
        average.finish()
        if profile:
            run.emit("kernel_profile", **profile.report())
        emit_dispatch(run, session, adapter, optimizer, attention, eligible, step - start_step, batches=sum(microbatches.values()), probe=True)
        return 0 if step == target else 130
    # A stop arriving while rendering a preview must still save this exact update.
    complete = step == target and exported == target and not run.stopping()
    if not complete:
        save(purpose="stop")
    report_execution = getattr(adapter, "report_execution", None)
    if report_execution:
        report_execution()
    emit_dispatch(run, session, adapter, optimizer, attention, eligible, step - start_step, batches=sum(microbatches.values()))
    diagnostic = {}
    if profile:
        timeline = profile.report()
        if timeline["truncated"]:
            diagnostic["profile_truncated"] = 1
        if timeline["mean_ms"]:
            diagnostic = {"profile_updates": timeline["updates"], "profile_cuda": int(profile.gpu),
                          **{f"profile_{k}_ms": v for k, v in timeline["mean_ms"].items()}}
        run.emit("kernel_profile", **timeline,
                 overlapped_ema_steps=average.transfer.overlaps if average.transfer else 0)
    if getattr(session.model, "ffn_chunk_rows", 0):
        run.emit("ffn_summary", rows=session.model.ffn_chunk_rows, blocks=session.model.chunked_blocks)
    report = {**run.selection.ids, "step": step, "updated": step - start_step,
              "microbatch_counts": [{"size": size, "batches": n} for size, n in sorted(microbatches.items())],
              "trained_examples": meter.examples, "setup_seconds": round(setup_seconds, 4),
              "offloaded": session.offloaded,
              "update_seconds": round(meter.elapsed, 4), "save_seconds": round(save_seconds, 4),
              "preview_seconds": round(preview_seconds, 4), "seconds": round(time.monotonic() - started, 4),
              "saved": saved == step, "exports": exports, "sample_errors": sample_errors,
              **validation.summary, **diagnostic, **reader.stats(), **memory.summary(), **health.summary()}
    if meter.average_loss is not None:
        report["average_loss"] = meter.average_loss
    if adaptive:
        report.update(adaptive.stats())
    else:
        report.update(checkpoint_stats(session.model, len(run.resources.get("layer_bytes", ()))))
    if disk_guard:
        report["disk_guard"] = 1
    status = "completed" if complete else "stopped"
    write_json(run.directory / "result.json", {"run_id": run.run_id, "status": status, **report},
               replace=False)
    run.emit(status, **report)
    return 0 if complete else 130
