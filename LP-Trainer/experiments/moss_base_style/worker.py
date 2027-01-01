"""Offline experiment worker. An ordinary LP Run owns its stages, journals and exports."""
import gc
import json
import math
from contextlib import contextmanager
from pathlib import Path
import shutil
from statistics import median

import torch

from lp_trainer import cache, core
from lp_trainer.control import STAGES
from lp_trainer.files import fingerprint, plain_path, read_json, write_json
from lp_trainer.data.samples import manifest_digest
from lp_trainer.run import lock, prepare, reopen
from lp_trainer.snapshots import publish
from lp_trainer.stages import verify_stage

from design import ARMS, arm_config, sample_key, table, validate
from objective import TrialSelection, alternative_text
from schedule import audit


@contextmanager
def indexed_device():
    """Use an indexed device only in the isolated, single-run child process.

    Torch 2.13's get_per_process_memory_fraction rejects torch.device('cuda')
    when the adaptive pipeline checks its allocator limit. Preserve LP's device
    validation, allocator and pipeline. Never change torch or the saved config.
    """
    select = core.select_device

    def concrete(cfg):
        device = select(cfg)
        if device.type == "cuda" and device.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return device

    try:
        core.select_device = concrete
        yield
    finally:
        core.select_device = select


def check_pair(root, spec, arm):
    validate(spec["config"])
    d = spec["design"]
    if (arm not in d["arms"] or fingerprint(spec["rows"]) != d["schedule_key"]
            or fingerprint(spec["short"]) != d["short_key"]
            or Path(spec["config"]["runtime"]["cache_dir"]) != root / "encoding"):
        raise ValueError("实验配置、时间表或短句清单已变化")
    verify = audit(spec["rows"], d["images"])
    if any(d[k] != v for k,v in verify.items()):
        raise ValueError("排程复核结果不一致")


def copy_cache(run, source):
    """Seed a private experiment cache from verified, read-only originals."""
    if not source:
        return
    for kind in ("latents", "text"):
        dest = plain_path(Path(run.cfg["runtime"]["cache_dir"]) / kind)
        dest.mkdir(parents=True, exist_ok=True)
        for sample in run.inputs["samples"]:
            file = plain_path(Path(source) / kind / (sample[kind]+".safetensors"))
            if (dest/file.name).exists() or not file.is_file():
                continue
            if not cache._valid(run, sample, kind, file, shared=True):
                continue
            for original in (file, file.with_suffix(".json")):
                with original.open("rb") as src, plain_path(dest/original.name).open("xb") as out:
                    shutil.copyfileobj(src, out)
            if not cache._valid(run, sample, kind, dest/file.name, shared=True):
                raise ValueError("复制时原始编码缓存发生变化")


def observations(run, trial, spec, arm):
    data = (run.directory/"events.jsonl").read_text(encoding="utf-8").splitlines()
    updates = [e for e in map(json.loads, data) if e["event"] == "progress"]
    result = read_json(run.directory / "result.json")
    if not trial.session or not updates or len(updates) != result["step"]:
        raise ValueError("训练记录与更新次数不同")
    out = []
    for event, row, observed in zip(updates, spec["rows"][:len(updates)], trial.session.diagnostics, strict=True):
        t, short, raw = observed
        if (event["step"] != row["step"] or event["epoch"] != row["epoch"]
                or event["examples"] != 1 or t != row[ARMS[arm][0]]):
            raise ValueError("实际更新与排程不符")
        item = dict(step=row["step"], epoch=row["epoch"], image=row["image"], ts=t,
                    caption="short" if short else "original", objective=event["loss"],
                    mse=raw.item() if raw is not None else event["loss"], norm=event["grad_norm"],
                    lr=event["lr"], seconds=event["update_seconds"])
        if not all(math.isfinite(item[k]) for k in ("mse", "objective", "norm", "lr", "seconds")):
            raise ValueError("出现非有限训练指标")
        out.append(item)
    table(run.directory / "observed.csv", out)
    timed = out[4:] if len(out) > 4 else out
    rate = sum(r["seconds"] for r in timed)
    norm = run.cfg["training"]["max_grad_norm"]
    report = dict(arm=arm, steps=len(out), status=result["status"], skipped_updates=len(out)-len(timed),
                  median_norm=median(r["norm"] for r in out), clipped=sum(bool(norm) and r["norm"] > norm for r in out),
                  updates_s=len(timed)/rate if rate else None,
                  allocated_mib=result.get("phase_train_allocated_mib"), reserved_mib=result.get("phase_train_reserved_mib"),
                  lr_key=fingerprint([r["lr"] for r in out]),
                  validation_loss=result.get("validation_loss"))
    write_json(run.directory / "observations.json", report, replace=False)
    return report


def bind_trial(run, arm, spec):
    """Sign the experiment and any extra conditions into a new, unused run only.

    The extra sample identity also prevents silently resuming B/C/D checkpoints
    as ordinary training with a different sampling rule.
    """
    if arm == "A":
        return run
    additions = alternative_text(run, arm, spec["short"])
    key = fingerprint(["moss-style-v1", arm, spec["design"]])
    rows = [dict(r, style_trial=key) for r in run.inputs["samples"]]
    with lock(run.directory):
        if any((run.directory / x).exists() for x in ("training.started", "result.json", "active.json", "sequence.json")):
            raise ValueError("实验绑定仅限尚未进入阶段的新任务")
        meta = read_json(run.directory/"resolved.json")
        if (meta["run_id"] != run.run_id or meta["inputs_digest"] != manifest_digest(run.inputs)
                or meta["identity"] != run.identity or meta["config"] != run.cfg):
            raise ValueError("实验准备期间输入已改变")
        run.inputs = dict(run.inputs, samples=rows, conditions={**run.inputs["conditions"], **additions})
        run.inputs["digest"] = manifest_digest(run.inputs)
        meta.update(identity=run.identity, style_trial=key)
        publish(run.directory, meta, run.inputs, refresh=True)
    return reopen(run.cfg, run.directory, run.run_id)


def train_arm(root, spec, arm):
    check_pair(root, spec, arm)
    cfg = arm_config(spec["config"], root, arm)
    run = prepare(cfg)
    if ref := spec.get("reference"):
        model_files = {f["path"]:f["sha256"] for part in run.parts.values() for f in part["files"]}
        if fingerprint(sorted(model_files.values())) != ref["model"]:
            raise ValueError("实际底模文件与原任务不同")
    if sample_key(run.inputs["samples"]) != spec["design"]["sample_key"]:
        raise ValueError("实际图文数据与实验计划不符")
    parts = {k:v["digest"] for k,v in run.parts.items()}
    first = spec["design"]["arms"][0]
    if first != arm and read_json(root/first/"trial.json")["model"] != parts:
        raise ValueError("两组实验的底模文件不同")
    run = bind_trial(run, arm, spec)
    copy_cache(run, spec["source_cache"])
    trial = TrialSelection(run.selection, arm, spec)
    with run.coordinate() as sequence:
        for stage in STAGES:
            if run.stopping():
                raise InterruptedError("已停止本轮实验")
            with run.stage(stage, sequence_id=sequence):
                if stage == "train":
                    run.selection = trial
                    try:
                        with indexed_device():
                            status = core.train(run)
                        if (run.directory / "result.json").is_file() and trial.session and trial.session.position:
                            result = observations(run, trial, spec, arm)
                    finally:
                        run.selection = trial.native
                else:
                    status = cache.encode(run, stage.removeprefix("cache-"))
                    gc.collect()
                    if cfg["runtime"]["device"] == "cuda" and torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                if status:
                    raise InterruptedError(f"{arm} 在 {stage} 阶段停止，未启动下一组")
                verify_stage(run, stage)
    if first != arm:
        previous = read_json(root/first/"trial.json")
        if previous["initial_lora"] != read_json(run.directory/"trial.json")["initial_lora"]:
            raise ValueError("两组 LoRA 初始参数不一致")
        if read_json(root/first/"observations.json")["lr_key"] != result["lr_key"]:
            raise ValueError("两组学习率序列不一致")
    return result
