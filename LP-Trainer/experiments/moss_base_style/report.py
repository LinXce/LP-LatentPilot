"""Build an offline report from completed experiment outputs, without model access."""
import csv
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def supplement(root, design, fixed):
    """Only a completed two-arm A/B review can add the post-training tables."""
    if design["arms"] != ["A", "B"]:
        raise ValueError("扩展复核只接受原始 A/B 实验")
    pair = rows(root/"diagnostics"/"paired_images.csv")
    history = rows(root/"milestones"/"curve.csv")
    losses = rows(root/"diagnostics"/"loss.csv")
    if [r["arm"] for r in losses] != ["A","B"] or any(int(r["steps"])!=design["steps"] for r in losses):
        raise ValueError("复核不属于本次实验")
    info = dict(losses=losses, review={})
    for role in ("holdout","train"):
        for index, metric in enumerate(("mse","detail","global","regional"), 4):
            def matches(row):
                return row["role"]==role and row["metric"]==metric
            stats, = [r for r in pair if matches(r) and r["trial"]=="B" and r["control"]=="A"]
            group = [r for r in history if matches(r)]
            last, = [r for r in group if r["noise"]=="primary" and int(r["epoch"])==design["epochs"]]
            for arm, column in (("A","control_mean"),("B","trial_mean")):
                items = [r[index] for r in fixed if r[0]==arm and r[1]==role]
                if (len(items) != int(stats["images"])*len(design["probe_times"]) or
                        abs(sum(items)/len(items)-float(stats[column]))>1e-8 or
                        int(stats["images"])!=int(last["images"])):
                    raise ValueError("逐图复核与固定条件不一致")
            info["review"][role+str(index)] = dict(stats=stats, history=group)
    return info


def render(root, *, review=False):
    report = json.loads((root/"comparison.json").read_text("utf-8"))
    d = report["experiment"]
    fixed = [[r["arm"], r["role"], int(r["image"]), int(r["ts"]),
              *[float(r[k]) for k in ("mse", "detail", "global", "regional")]]
             for r in rows(root/"fixed.csv")]
    expected = len(set(row[0] for row in fixed)) * len(d["probe_times"]) * (len(d["held_out"]) + len(report["train_ids"]))
    if len(fixed) != expected or len({tuple(row[:4]) for row in fixed}) != expected:
        raise ValueError("固定条件测量缺失或重复")
    curves = {}
    for arm in d["arms"]:
        steps = rows(root/arm/"observed.csv")
        if len(steps) != d["steps"] or any(int(r["step"]) != i for i,r in enumerate(steps,1)):
            raise ValueError("逐步记录不完整")
        curves[arm] = [round(float(r["mse"]), 8) for r in steps]
    if "historical" in report["weights"] and (root/"historical.csv").is_file():
        steps = rows(root/"historical.csv")
        if len(steps) == d["steps"]:
            curves["historical"] = [round(float(r["mse"]),8) for r in steps]
    options = list(dict.fromkeys((r["trial"],r["control"]) for r in report["paired"]))
    if not options:
        options = [(d["arms"][0], "base")]
    data = dict(design=d, metrics=report["trained"], curves=curves, fixed=fixed, pairs=options,
                supplementary=supplement(root,d,fixed) if review else None)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    html = template.replace("<!--EXPERIMENT_DATA-->",payload)
    path = root / ("review.html" if review else "report.html")
    with path.open("x",encoding="utf-8") as out:
        out.write(html)
    return path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="从完成的实验生成离线对照报告")
    parser.add_argument("run",type=Path)
    parser.add_argument("--review",action="store_true",help="合并 diagnostics 和 milestones 的复核结果")
    args = parser.parse_args()
    print(render(args.run,review=args.review))
