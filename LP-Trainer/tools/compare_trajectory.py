"""Compare a continuous and a resumed LP-Trainer run without changing either."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import compare_runs
else:
    import compare_runs


def updates(folder: Path):
    keys = ("step", "epoch", "examples", "total_steps", "loss", "lr", "grad_norm")
    with (folder / "events.jsonl").open(encoding="utf-8") as f:
        return [{k: e[k] for k in keys} for e in map(json.loads, f) if e["event"] == "progress"]


def compare(left: Path, right: Path, start: int, end: int, require_images=False):
    if not 0 < start < end:
        raise ValueError("require 0 < resume step < total steps")
    errors = []
    full, tail = updates(left), updates(right)
    for events, first in ((full, 1), (tail, start + 1)):
        if [e["step"] for e in events] != list(range(first, end + 1)):
            raise ValueError(f"expected steps {first}…{end}")
    for a, b in zip(full[start:], tail, strict=True):
        if a != b:
            errors.append(f"step {a['step']}: {[k for k in a if a[k] != b[k]]}")
    metrics = compare_runs.compare(left, right, end)
    counts = {}
    for name, stats in metrics.items():
        if stats["changed"]:
            errors.append(f"{name}: {stats['changed']} differences")
        if name != "state":
            counts[name] = stats["total"]

    def sample_steps(root):
        return {
            int(p.stem[5:13])
            for p in (root / "samples").glob("step_*.png")
            if start < int(p.stem[5:13]) <= end
        }

    steps = sample_steps(left) | sample_steps(right)
    if require_images and end not in steps:
        errors.append("missing final samples")
    pictures = []
    for step in sorted(steps):
        first = compare_runs.images(left, step)
        if first != compare_runs.images(right, step):
            errors.append(f"sample pixels at step {step}")
        pictures.extend(sorted(first))
    return dict(start=start, end=end, updates=len(tail), tensors=counts, images=pictures, differences=errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("continuous", type=Path)
    p.add_argument("resumed", type=Path)
    p.add_argument("--start", type=int, required=True, help="checkpoint step")
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--require-images", action="store_true")
    args = p.parse_args()
    summary = compare(args.continuous, args.resumed, args.start, args.end, args.require_images)
    print(json.dumps(summary, indent=2))
    raise SystemExit(int(bool(summary["differences"])))
