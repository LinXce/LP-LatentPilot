"""Offline, byte-exact comparison of two saved LP-Trainer updates."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from lp_trainer.checkpoint import inspect_state, payloads
from lp_trainer.files import UserError, plain_path, read_json, sha256


def snapshot(run: Path, step: int):
    directory = plain_path(run / "checkpoints" / f"step_{step:08d}")
    state = inspect_state(directory)
    if state["step"] != step:
        raise UserError(f"保存点步数不符 {directory}")
    ema = state.get("ema", False)
    names = payloads(state.get("optimizer_name", "adamw"), ema)
    files = {key: directory / key for key in names if key.endswith(".safetensors")}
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
    if set(exports) != ({False, True} if ema else {False}):
        raise UserError(f"找不到第 {step} 步的完整导出 {run}")
    files.update({"export-ema" if k else "export": v for k, v in exports.items()})
    # Paths, preview settings and the run ID are expected to differ after resume.
    fields = ("state_version", "step", "epoch", "offset", "params", "optimizer",
              "optimizer_name", "optimizer_groups", "prodigy", "ema", "schedule", "python_random")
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


def compare(left, right, step, samples=False):
    if left.samefile(right):
        raise UserError("请提供两个不同的运行目录")
    a, first = snapshot(left, step)
    b, second = snapshot(right, step)
    if first.keys() != second.keys():
        raise UserError("保存点的优化器或 EMA 设置不匹配")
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
    args = parser.parse_args()
    try:
        report = compare(args.left, args.right, args.step, args.samples)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(r["changed"] for r in report.values()))


if __name__ == "__main__":
    sys.exit(main())
