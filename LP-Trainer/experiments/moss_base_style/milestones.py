"""Optional offline A/B check of existing exports. This entry point never trains."""
import argparse
from pathlib import Path
from statistics import fmean, median

from experiment import gpu_available, locks, offline, using_runtime, exclusive_lock
from lp_trainer.files import plain_path, read_json, sha256, write_json

from design import EVAL_SEED, TIMES, sample_key, table
from measure import FixedProbe, METRICS, export
from report import rows


EPOCHS = (4, 12, 24, 36, 48, 50)
# The original primary evaluation is always set 0. Do not optimize seeds.
SEEDS = (EVAL_SEED, EVAL_SEED + 1000003, EVAL_SEED + 2000006)


def snapshots(root, arm, report):
    policy = report["experiment"]
    run, final = export(root / arm)
    if (sample_key(run.inputs["samples"]) != policy["sample_key"] or
            sha256(final) != report["weights"][arm]["sha256"] or
            (root/arm/"active.json").exists()):
        raise ValueError("训练身份、活动状态或最终权重无法核对")
    files = {}
    for file in sorted((root/arm/"exports").glob("*.json")):
        info = read_json(file)
        epoch, not_full = divmod(info["step"],policy["steps_per_epoch"])
        if not_full or info["ema"]:
            continue
        path = plain_path(file.with_suffix(".safetensors"))
        if (epoch in files or info["run_id"] != run.run_id or info["path"] != path.name
                or sha256(path) != info["sha256"] or (path == final) != info["final"]
                or (epoch == policy["epochs"]) != info["final"]):
            raise ValueError("阶段权重与导出清单不符")
        files[epoch] = path
    return run, files


def summarize(scores, epochs, roles):
    values = {(r["epoch"],r["arm"],r["image"],r["noise"],r["ts"]):r for r in scores}
    if len(values) != len(scores):
        raise ValueError("阶段评估记录重复")
    out = []
    for epoch in epochs:
        for role, ids in roles.items():
            if not ids:
                continue
            # Each sigma and noise gets equal weight within the original image.
            variants = [("primary", [0])]
            if epoch == epochs[-1]:
                variants.extend([("noise_1",[1]), ("noise_2",[2]), ("all_noise",[0,1,2])])
            for variant, draws in variants:
                for metric in METRICS:
                    groups = [[fmean(values[epoch if arm != "base" else 0, arm, i, draw, t][metric]
                                     for draw in draws for t in TIMES) for i in ids]
                              for arm in ("base","A","B")]
                    baseline, a, b = map(fmean,groups)
                    delta = [x-y for x,y in zip(groups[1],groups[2],strict=True)]
                    out.append(dict(epoch=epoch, role=role, metric=metric, noise=variant, images=len(ids),
                                    base=baseline, A=a, B=b, A_vs_base=baseline-a, B_vs_base=baseline-b,
                                    gain=fmean(delta), median_gain=median(delta), wins=sum(x>0 for x in delta)))
    return out


def run_checks(root, out):
    report = read_json(root/"comparison.json")
    d = report["experiment"]
    if (d["arms"] != ["A","B"] or not d["held_out"] or d["probe_times"] != list(TIMES)
            or d["probe_seed"] != EVAL_SEED):
        raise ValueError("请选择已完成的、有独立留出图的原始 A / B 实验")
    model, a = snapshots(root, "A", report)
    _, b = snapshots(root, "B", report)
    epochs = sorted({e for e in EPOCHS if e<=d["epochs"]} | {d["epochs"]})
    if any(e not in a or e not in b for e in epochs):
        raise ValueError("阶段权重不完整。需每 4 轮和最后一轮均已保存")
    roles = dict(holdout=d["held_out"],train=report["train_ids"])
    ids = [i-1 for group in roles.values() for i in group]
    if len(ids)!=len(set(ids)) or [i+1 for i,s in enumerate(model.inputs["samples"])
                                   if s.get("validation")] != roles["holdout"]:
        raise ValueError("评估分组不一致")
    reference = {(r["arm"],int(r["image"]),int(r["ts"])): r for r in rows(root/"fixed.csv")}
    if set(reference) != {(arm,i+1,t) for arm in ("base","A","B") for i in ids for t in TIMES}:
        raise ValueError("主评估记录缺失")
    out.mkdir(exist_ok=False,parents=True)
    probe = FixedProbe(model)
    checks = [(0,"base",None)] + [(e,arm,files[e]) for e in epochs for arm,files in (("A",a),("B",b))]
    scores, differences = [], []
    for epoch,arm,path in checks:
        draws = SEEDS if epoch in (0,d["epochs"]) else SEEDS[:1]
        for num,seed in enumerate(draws):
            print(f"固定检查 {arm} 轮 {epoch} 噪声 {num}",flush=True)
            for (idx,ts), vals in probe.score(path, ids, seed).items():
                entry = dict(arm=arm, epoch=epoch, role="holdout" if idx+1 in roles["holdout"] else "train",
                             image=idx+1, ts=ts, noise=num, seed=seed+997*idx,
                             **dict(zip(METRICS,vals,strict=True)))
                scores.append(entry)
                if len(draws) > 1 and num == 0:
                    row = reference[arm,idx+1,ts]
                    if entry["seed"]!=int(row["seed"]) or entry["role"]!=row["role"]:
                        raise ValueError("复测未能重现相同噪声及分组")
                    differences.append(abs(entry["mse"]-float(row["mse"])))
    summary = summarize(scores, epochs, roles)
    table(out/"fixed_history.csv",scores)
    table(out/"curve.csv",summary)
    write_json(out/"replay.json",dict(epochs=epochs, start_seeds=list(SEEDS), times=list(TIMES),
                                     samples=roles, compared=len(differences), measured=len(scores),
                                     mean_abs_error=fmean(differences),max_abs_error=max(differences)),
               replace=False)
    print("阶段复核完成",out,flush=True)


def main():
    parser = argparse.ArgumentParser(description="读取 A/B 阶段权重，复测固定条件，不启动训练")
    parser.add_argument("run",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--min-free-mib", type=int, default=0)
    args=parser.parse_args()
    if args.min_free_mib < 0:
        parser.error("空闲显存不可为负")
    offline()
    root = plain_path(args.run.resolve(strict=True))
    out = plain_path(args.out or root/"milestones")
    device = read_json(root/"experiment.json")["config"]["runtime"]["device"]
    if device != read_json(root/"A"/"resolved.json")["config"]["runtime"]["device"]:
        raise ValueError("设备与实验记录不一致")
    owner, child = locks(device)
    with exclusive_lock(owner), exclusive_lock(child):
        if device=="cuda":
            gpu_available(args.min_free_mib)
        run_checks(root,out)


if __name__=="__main__":
    with using_runtime():
        main()
