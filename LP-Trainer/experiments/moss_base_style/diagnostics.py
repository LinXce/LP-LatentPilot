"""Offline analysis of the exported CSVs. No trainer, model, network or GPU required."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from report import rows

KNOTS = (.20, .35, .50, .60, .70, .80, .875, .93, .96, .98)
METRICS = ("mse", "global", "regional", "detail")


def _predict_score(loss, folds, *features):
    """Leave whole blocks of epochs out. This tests step variability, not transfer."""
    X = np.column_stack((np.ones(loss.size), *features))
    predicted = np.empty_like(loss)
    for fold in np.unique(folds):
        part = folds != fold
        coefs = np.linalg.lstsq(X[part], loss[part], rcond=1e-10)[0]
        predicted[~part] = X[~part] @ coefs
    return float(1 - np.mean((predicted - loss)**2) / np.var(loss))


def describe(steps, name, size):
    if not steps or size < 2 or len(steps) % size:
        raise ValueError("记录须包含完整轮次")
    def values(key, kind=float):
        x = np.asarray([kind(s[key]) for s in steps])
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{key} 含无效记录")
        return x
    step = values("step", int)
    epoch = values("epoch", int)
    number = len(step)//size
    if (not np.array_equal(step, np.arange(1, len(step)+1))
            or not np.array_equal(epoch, 1+(step-1)//size)):
        raise ValueError("步数或轮次不连续")
    images, ix = np.unique(values("image",int), return_inverse=True)
    if len(images) != size or not (np.sort(ix.reshape(number,size), axis=1) == np.arange(size)).all():
        raise ValueError("每轮必须使用相同的图文对，每对出现一次")
    sigma = values("ts", int)/1000.
    if (sigma <= 0).any() or (sigma > 1).any():
        raise ValueError("噪声强度越界")
    loss, grad = values("mse"), values("norm")
    window = min(10, max(1, number//2))
    peaks = max(1, len(loss)//100)
    item = dict(arm=name, steps=len(step), epochs=number, window=window,
                first_mean=float(loss[:window*size].mean()), last_mean=float(loss[-window*size:].mean()),
                mean=float(loss.mean()), step_std=float(loss.std()),
                epoch_std=float(loss.reshape(number,size).mean(1).std()),
                gradient_corr=float(np.corrcoef(loss,grad)[0,1]) if loss.std() and grad.std() else None,
                top_n=peaks, top_overlap=len(set(loss.argsort()[-peaks:]) & set(grad.argsort()[-peaks:])),
                r2_image=None, r2_sigma=None, r2_image_sigma=None, r2_image_sigma_epoch=None)
    if number >= 10 and len(loss) >= 100 and loss.std():
        # Same basis and consecutive folds as the original 50-epoch local study.
        bins = (epoch-1)*5//number
        img = np.eye(size)[ix,:-1]
        basis = np.column_stack([sigma] + [np.maximum(0., sigma-k) for k in KNOTS])
        age = (epoch - (number+1)/2)/number
        item.update(r2_image=_predict_score(loss, bins, img),
                    r2_sigma=_predict_score(loss, bins, basis),
                    r2_image_sigma=_predict_score(loss, bins, img, basis),
                    r2_image_sigma_epoch=_predict_score(loss, bins, img, basis, age))
    return item


def paired_images(records, report):
    """Average the fixed noise levels *within* each image before any resampling."""
    design = report["experiment"]
    times = design["probe_times"]
    ids = {"holdout": design["held_out"], "train": report["train_ids"]}
    arms = ("base", *report["weights"])
    data = {}
    for r in records:
        key = (r["arm"], r["role"], int(r["image"]), int(r["ts"]))
        v = np.array([float(r[k]) for k in METRICS])
        if key in data or not np.all(np.isfinite(v)) or (v < 0).any():
            raise ValueError("固定评估时出现重复或非法记录")
        if int(r["seed"]) != design["probe_seed"] + 997*(key[2]-1):
            raise ValueError("配对评估噪声种子不同")
        if not math.isclose(v[0], float(v[1:].sum()), abs_tol=2e-6, rel_tol=1e-5):
            raise ValueError("固定评估误差分解有误")
        data[key] = v
    expected = {(k,c,i,t) for c,group in ids.items() for i in group for t in times for k in arms}
    if set(data) != expected or set(ids["train"]).intersection(ids["holdout"]):
        raise ValueError("缺失、额外或重叠的图文条件")
    vs = list(dict.fromkeys((p["trial"],p["control"]) for p in report["paired"]))
    vs.extend((arm, "base") for arm in report["weights"])
    images, summaries = [], []
    for trial, control in vs:
        for role, group in ids.items():
            if not group:
                continue
            a,b = [np.array([[data[name,role,i,t] for t in times] for i in group])
                   for name in (control,trial)]
            changes = (a-b).mean(axis=1)
            for i, v in zip(group, changes, strict=True):
                images.append(dict(trial=trial, control=control, role=role, image=i,
                                   **dict(zip(("gain_"+k for k in METRICS), v, strict=True))))
            n = len(group)
            # One image is a unit, however many sigma probes were used.
            # A percentile range is descriptive only, especially at n=8.
            indices = np.random.default_rng(1201).integers(0,n,(10000,n))
            for j, metric in enumerate(METRICS):
                v = changes[:,j]
                low, high = np.quantile(v[indices].mean(axis=1), [.025,.975])
                leave = (v.sum()-v)/(n-1) if n>1 else [None]
                summaries.append(dict(trial=trial, control=control, role=role, metric=metric,
                                      images=n, wins=int((v>0).sum()), control_mean=a[:,:,j].mean(),
                                      trial_mean=b[:,:,j].mean(), gain=v.mean(), median=np.median(v),
                                      drop_one_min=min(leave), drop_one_max=max(leave),
                                      resample_p025=low, resample_p975=high))
    return images, summaries


def save(folder, name, values):
    with (folder/name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=values[0])
        writer.writeheader()
        writer.writerows(values)


def analyze(root, folder):
    report = json.loads((root/"comparison.json").read_text(encoding="utf-8"))
    d = report["experiment"]
    order = rows(root/"schedule.csv")
    if len(order) != d["steps"] or d["epochs"]*d["images"] != d["steps"]:
        raise ValueError("排程步数与实验设计不一致")
    records = []
    lr = None
    for arm in d["arms"]:
        steps = rows(root/arm/"observed.csv")
        key = "a" if arm in {"A","C0","D0"} else "b"
        if len(steps) != d["steps"] or any(r["image"]!=q["image"] or r["ts"]!=q[key]
              or int(r["image"]) in d["held_out"] for r,q in zip(steps,order,strict=True)):
            raise ValueError("逐步图文或噪声与预定计划不同")
        series = [float(r["lr"]) for r in steps]
        if lr is not None and series != lr:
            raise ValueError("学习率序列不一致")
        lr = series
        records.append(describe(steps, arm, d["images"]))
    if "historical" in report["weights"] and (root/"historical.csv").is_file():
        records.append(describe(rows(root/"historical.csv"),"historical",d["images"]))
    images, summary = paired_images(rows(root/"fixed.csv"), report)
    folder.mkdir(parents=True,exist_ok=False)
    save(folder, "loss.csv", records)
    save(folder, "by_image.csv", images)
    save(folder, "paired_images.csv", summary)
    return records, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在已有实验目录上复核 loss 波动与逐图差值")
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, help="默认输出到实验目录下的新 diagnostics 子目录")
    args = parser.parse_args()
    out = args.out or args.run/"diagnostics"
    analyze(args.run,out)
    print(out)
