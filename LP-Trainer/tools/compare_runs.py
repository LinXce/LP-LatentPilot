"""Offline, byte-exact comparison of two saved LP-Trainer updates."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from lp_trainer.artifacts import Archive
from lp_trainer.checkpoint import inspect_state, payloads
from lp_trainer.files import UserError, plain_path, read_json, sha256
from lp_trainer.plan import exports_ema


def _exports(run, step, state, include_ema):
    exports = {}
    for meta in plain_path(run / "exports").glob("*.json"):
        info = read_json(plain_path(meta))
        if info.get("step") != step:
            continue
        path = plain_path(meta.with_suffix(".safetensors"))
        shadow = info.get("ema", False)
        if (type(shadow) is not bool or shadow in exports or info["run_id"] != state["run_id"]
                or info["path"] != path.name or info["sha256"] != sha256(path)):
            raise UserError(f"导出记录或文件摘要不符 {meta}")
        exports[shadow] = path
    if set(exports) != ({False, True} if include_ema else {False}):
        raise UserError(f"找不到第 {step} 步的完整导出 {run}")
    return {"export-ema" if k else "export": v for k, v in exports.items()}


def snapshot(run: Path, step: int, *, checkpoint_only=False):
    directory = plain_path(run / "checkpoints" / f"step_{step:08d}")
    # New archives record the export policy separately from the EMA training
    # state. Keep support for older standalone pairs without resolved.json.
    archive = Archive.open(run) if (run / "resolved.json").exists() else None
    state = archive.checkpoint(directory) if archive else inspect_state(directory)
    if state["step"] != step:
        raise UserError(f"保存点步数不符 {directory}")
    ema = state.get("ema", False)
    names = payloads(state.get("optimizer_name", "adamw"), ema, state.get("dora_comfy", False))
    files = {key: directory / key for key in names if key.endswith(".safetensors")}
    if not checkpoint_only:
        include_ema = exports_ema(archive.config) if archive else ema
        files.update(_exports(run, step, state, include_ema))
    # Paths, preview settings and the run ID are expected to differ after resume.
    fields = ("state_version", "step", "epoch", "offset", "params", "optimizer",
              "optimizer_name", "optimizer_groups", "prodigy", "ema", "schedule", "python_random",
              "stage_updates", "dora_comfy", "extra_steps")
    return {k: state.get(k) for k in fields}, files


def tensors(path):
    result = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            value = f.get_tensor(key)
            raw = value.contiguous().reshape(-1).view(torch.uint8).numpy()
            result[key] = value.dtype, value.shape, hashlib.sha256(raw).digest()
    return result


def images(run, step):
    result = {}
    for path in plain_path(run / "samples").glob(f"step_{step:08d}-*.png"):
        with Image.open(plain_path(path)) as image:
            result[path.name] = image.mode, image.size, hashlib.sha256(image.tobytes()).digest()
    if not result:
        raise UserError(f"第 {step} 步没有可比较的采样图 {run}")
    return result


def _check_resume(left, right, start, step):
    """Bind a resumed run to its parent even when both folders have since moved."""
    if not 0 < start < step:
        raise UserError("续训起点必须大于 0 且早于对比步数")
    source, resumed = Archive.open(left), Archive.open(right)
    directory = plain_path(left / "checkpoints" / f"step_{start:08d}")
    source.checkpoint(directory)
    expected = {"state": sha256(plain_path(directory / "manifest.json"))}
    if (source.run_id == resumed.run_id or not resumed.config.get("resume", {}).get("state")
            or resumed.info.get("resume_source") != expected):
        raise UserError(f"右侧任务未从左侧第 {start} 步检查点续训")


def compare(left, right, step, samples=False, *, checkpoint_only=False, resume_from=None):
    if left.samefile(right):
        raise UserError("请提供两个不同的运行目录")
    if resume_from is not None:
        _check_resume(left, right, resume_from, step)
    a, first = snapshot(left, step, checkpoint_only=checkpoint_only)
    b, second = snapshot(right, step, checkpoint_only=checkpoint_only)
    if first.keys() != second.keys():
        raise UserError("两次训练的检查点或权重导出类型不匹配")
    results = {}

    def check(label, x, y):
        keys = x.keys() | y.keys()
        diff = sorted(k for k in keys if x.get(k) != y.get(k))
        results[label] = {"total": len(keys), "changed": len(diff), "examples": diff[:3]}

    check("state", a, b)
    for part in first:
        check(part, tensors(first[part]), tensors(second[part]))
    if samples:
        check("pixels", images(left, step), images(right, step))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--samples", action="store_true", help="also compare the PNG pixels")
    parser.add_argument("--checkpoint-only", action="store_true", help="skip exported weight comparison")
    parser.add_argument("--resume-from", type=int, help="verify that RIGHT resumed from this checkpoint of LEFT")
    args = parser.parse_args()
    try:
        report = compare(args.left, args.right, args.step, args.samples, checkpoint_only=args.checkpoint_only,
                         resume_from=args.resume_from)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(r["changed"] for r in report.values()))


if __name__ == "__main__":
    sys.exit(main())
