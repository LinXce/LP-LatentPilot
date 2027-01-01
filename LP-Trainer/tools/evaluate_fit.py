"""Check LoRA fitting at fixed noise and timesteps on cached training examples."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from lp_trainer.cache import Reader
from lp_trainer.files import UserError, read_json, sha256, unchanged
from lp_trainer.objectives import interpolate
from lp_trainer.run import reopen
from lp_trainer.runtime import offline, select_device


@torch.inference_mode()
def evaluate(model, reader, samples, device, times, seed):
    """Measure raw, unmasked velocity MSE. Draw identical noise for every adapter."""
    rng = torch.Generator().manual_seed(seed)
    scores = []
    for sample in samples:
        clean, context = reader.load(sample, device)
        values = []
        for step in times:
            noise = torch.randn(clean.shape, generator=rng).to(device)
            noisy, velocity = interpolate(clean.float(), noise, step / 1000)
            pred = model(noisy, torch.tensor([step], device=device), context).float()
            loss = (pred - velocity).square().mean()
            if not torch.isfinite(loss):
                raise UserError("固定噪声验证中出现非有限值")
            values.append(loss.item())
        scores.append(values)
    return {"per_example": scores, "mean": fmean(map(fmean, scores))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1703)
    parser.add_argument("--times", type=int, nargs="+", default=[200, 400, 600, 800, 950])
    args = parser.parse_args()
    if args.examples < 1 or any(t < 1 or t > 1000 for t in args.times):
        parser.error("examples must be positive and times must be between 1 and 1000")
    offline()
    info = read_json(args.run_dir / "resolved.json")
    run = reopen(info["config"], args.run_dir, info["run_id"])
    unchanged(run.parts)
    if (run.directory / "active.json").exists():
        raise UserError("请等待当前训练结束后再进行对照")
    for path in args.weights:
        meta = read_json(path.with_suffix(".json"))
        if (meta["run_id"] != run.run_id or path.name != meta["path"]
                or sha256(path) != meta["sha256"]):
            raise UserError(f"导出记录与输入权重不一致 {path}")
    reader = Reader(run)
    device = select_device(run.cfg)
    session, adapter = run.selection.build(run, device, tokens=reader.max_training_tokens)
    model = session.model.eval()
    samples = run.inputs["samples"][:args.examples]
    results = []
    for path in [None, *args.weights]:
        if path:
            adapter.initialize(path)
        report = evaluate(model, reader, samples, device, args.times, args.seed)
        results.append({"weights": path.name if path else None, **report})
    print(json.dumps({"seed": args.seed, "timesteps": args.times, "examples": len(samples),
                      "metric": "raw_velocity_mse", "results": results}, indent=2))


if __name__ == "__main__":
    main()
