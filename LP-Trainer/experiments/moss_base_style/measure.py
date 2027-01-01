"""Paired fixed-noise tests on exported weights. No training RNG or image decoding."""
from statistics import fmean, median
from pathlib import Path
import math

import torch

from lp_trainer.cache import Reader
from lp_trainer.files import read_json, sha256, unchanged, write_json
from lp_trainer.objectives import interpolate
from lp_trainer.run import reopen
from lp_trainer.runtime import select_device, training_math
from lp_trainer.stages import verify_stage

from design import EVAL_SEED, TIMES, sample_key, table
from objective import components

METRICS = ("mse", "global", "regional", "detail")


class FixedProbe:
    """A fresh, read-only model for all weights evaluated in one process."""

    def __init__(self, run):
        if (run.directory / "active.json").exists():
            raise ValueError("训练目录仍处于活动状态")
        unchanged(run.parts)
        # This reopened Run is private to the scoring process. Keep any loader
        # diagnostics in the scoring log, never in the completed training journal.
        run.emit = lambda kind, **values: print(kind, values.get("message", ""), flush=True)
        self.reader = Reader(run)
        device = select_device(run.cfg)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device, self.samples = device, run.inputs["samples"]
        torch.manual_seed(run.cfg["training"]["seed"])
        self.session, self.adapter = run.selection.build(run, device, tokens=self.reader.max_training_tokens)
        self.model = self.session.model.eval()
        self.fast = device.type == "cuda" and run.cfg["runtime"]["compute_mode"] != "deterministic"
        self.loaded = False

    @torch.no_grad()
    def score(self, path, indices, start_seed=EVAL_SEED):
        if path is not None:
            self.adapter.initialize(path)
            self.loaded = True
        elif self.loaded:
            raise ValueError("不能用已加载 LoRA 的模型当作裸底模")
        measured = {}
        with training_math(self.fast, getattr(self.session, "attention_plan", None)):
            for i in indices:
                clean, context = self.reader.load(self.samples[i], self.device)
                rng = torch.Generator(device="cpu").manual_seed(start_seed + 997*i)
                noise = torch.randn(clean.shape, generator=rng, dtype=torch.float32).to(self.device)
                for t in TIMES:
                    x, target = interpolate(clean.float(), noise, t/1000.)
                    err = self.model(x, torch.tensor([float(t)], device=self.device), context).float() - target
                    values = torch.stack([err.square().mean(), *components(err)]).tolist()
                    if not all(map(math.isfinite, values)) or not math.isclose(
                            sum(values[1:]), values[0], abs_tol=2e-6, rel_tol=1e-5):
                        raise ValueError("固定噪声测量的空间分解不守恒")
                    measured[i,t] = values
        return measured


def export(directory):
    meta = read_json(directory / "resolved.json")
    run = reopen(meta["config"], directory, meta["run_id"])
    verify_stage(run, "train")
    result = read_json(directory / "result.json")
    path = directory / result["exports"][0]
    info = read_json(path.with_suffix(".json"))
    if (info["run_id"] != run.run_id or info["path"] != path.name or info["ema"]
            or not info["final"] or info["sha256"] != sha256(path) or info["step"] != result["step"]):
        raise ValueError("导出不是当前组的最终普通权重")
    return run, path


def aggregate(scores, arms):
    result = []
    for arm in arms:
        for role in dict.fromkeys(r["role"] for r in scores):
            for ts in TIMES:
                selected = [r for r in scores if r["role"] == role and r["ts"] == ts and r["arm"] == arm]
                if not selected or len({r["image"] for r in selected}) != len(selected):
                    raise ValueError("成对测试缺失或存在重复")
                mean = {k: fmean(r[k] for r in selected) for k in METRICS}
                delta = {"gain_" + k: fmean(r["gain_" + k] for r in selected) for k in METRICS}
                result.append(dict(arm=arm, role=role, ts=ts, n=len(selected),
                                   improved=sum(r["gain_mse"] > 0 for r in selected),
                                   **mean, **delta))
    return result


def paired(scores, arms):
    pairs = []
    for trial, control in (("B","A"),("C","B"),("D","B"),("C0","A"),("D0","A"),("B","historical")):
        if control not in arms or trial not in arms:
            continue
        index = {(r["arm"], r["image"], r["ts"]): r for r in scores}
        for role in dict.fromkeys(r["role"] for r in scores):
            for ts in TIMES:
                group = [r for r in scores if r["role"] == role and r["ts"] == ts and r["arm"] == trial]
                change = {k: [index[control, r["image"], ts][k] - r[k] for r in group] for k in METRICS}
                pairs.append(dict(trial=trial, control=control, role=role, ts=ts, n=len(group),
                                  wins=sum(d > 0 for d in change["mse"]),
                                  median_mse_gain=median(change["mse"]),
                                  **{"gain_"+k: fmean(v) for k,v in change.items()}))
    return pairs


def evaluate(root, spec):
    arms = spec["design"]["arms"]
    weights = {}
    ref = None
    for name in arms:
        current, path = export(root / name)
        if sample_key(current.inputs["samples"]) != spec["design"]["sample_key"]:
            raise ValueError("评估图文与训练方案不符")
        sig = read_json(root / name / "trial.json")
        common = {k:sig[k] for k in ("model", "initial_lora", "schedule", "data")}
        if ref is None:
            run, ref = current, common
        if common != ref or sig["arm"] != name:
            raise ValueError("各实验组无法成对比较")
        weights[name] = path

    samples = run.inputs["samples"]
    test = [i for i,s in enumerate(samples) if s.get("validation")]
    train = sorted((i for i,s in enumerate(samples) if not s.get("validation")),
                   key=lambda i:samples[i]["image_hash"])
    if test:
        train = train[:4]
    elif old := spec.get("reference"):
        from safetensors import safe_open
        historical = Path(old["reference_file"])
        if sha256(historical) != old["reference_sha256"]:
            raise ValueError("历史对照权重的文件校验失败")
        with safe_open(historical, framework="pt") as file:
            attrs = file.metadata() or {}
        if (attrs.get("run_id") != old["source"] or attrs.get("base_model") != "moss_image_base"
                or attrs.get("ema") != "false" or attrs.get("final") != "true"):
            raise ValueError("历史权重不是预期的普通最终权重")
        weights["historical"] = historical
    if [i+1 for i in test] != spec["design"]["held_out"]:
        raise ValueError("验证集与计划不一致")
    probe = FixedProbe(run)
    baseline, scores = {}, []
    for label, path in {"base": None, **weights}.items():
        print(f"固定评估 {label}，共 {len(test)+len(train)} 张", flush=True)
        measured = probe.score(path, test + train)
        if path is None:
            baseline = measured
        for (i,t), values in measured.items():
            gain = [before-after for before, after in zip(baseline[i,t], values)]
            scores.append(dict(arm=label, role="holdout" if i in test else "train",
                               image=i+1, ts=t, seed=EVAL_SEED + 997*i, **dict(zip(METRICS, values)),
                               **{"gain_"+k:v for k,v in zip(METRICS,gain)}))
    table(root / "fixed.csv", scores)
    sums = aggregate(scores, ["base", *weights])
    table(root / "fixed_summary.csv", sums)
    comparisons = paired(scores, weights)
    if comparisons:
        table(root / "paired.csv", comparisons)
    report = dict(experiment=spec["design"], trained=[read_json(root/k/"observations.json") for k in arms],
                  weights={k: {"path": str(p.relative_to(root) if p.is_relative_to(root) else p),
                               "sha256": sha256(p)} for k,p in weights.items()},
                  train_ids=[i+1 for i in train], fixed=sums, paired=comparisons)
    write_json(root / "comparison.json", report, replace=False)
    return report
