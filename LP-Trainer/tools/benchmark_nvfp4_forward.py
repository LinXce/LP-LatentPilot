"""Compensated frozen projections on local MOSS weights. No optimizer, dataset or trainer."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_frozen import compare, gradient, read
from lp_trainer.kernels import hardware, nvfp4_forward
from lp_trainer.models.moss_layout import PROJECTIONS
from lp_trainer.models.nvfp4_pack import encode, global_scale
from lp_trainer.models.nvfp4_storage import PackedProjection, enable_fast_decode, swizzle


def make_pair(folder, key, device):
    raw = read(folder, key, torch.device("cpu"))
    factor = global_scale([raw], key)
    codes, scale = encode(raw, factor)
    layers = torch.nn.ModuleList(
        PackedProjection(codes, block_scale=swizzle(scale).view(torch.float8_e4m3fn),
                         tensor_scale=factor, dtype=torch.bfloat16) for _ in range(2)
    ).to(device)
    if not enable_fast_decode(layers, device, print):
        raise SystemExit("对照组未启用向量解码")
    return layers[0], layers[1], nvfp4_forward.enable(layers[1], device, lambda *_a, **_k: None)


def case(pair, rows, device, args):
    base, fast, plan = pair
    x = torch.randn(rows, base.in_features, device=device, dtype=torch.bfloat16)
    if args.outlier > 1:
        x[:, ::128].mul_(args.outlier)
    x.requires_grad_()
    projection = {"decoded": lambda: base(x), "compensated": lambda: fast(x)}
    expected = projection["decoded"]().detach().float()
    before = plan.used, plan.chunks
    y = projection["compensated"]()
    used = plan.used == before[0] + 1
    if used != nvfp4_forward.worthwhile(rows, base.in_features, base.out_features):
        raise RuntimeError(f"四位路径与预期不符 {plan.summary()}")
    if not used and not torch.equal(y.detach().float(), expected):
        raise RuntimeError("回退 BF16 结果与原计算不一致")
    chunks = plan.chunks - before[1]
    if not torch.isfinite(y).all():
        raise RuntimeError("四位算子输出不全为有限数")
    forward = compare(projection, expected, args.rounds, args.reps)
    del y, projection, expected
    dy = torch.randn(rows, base.out_features, device=device, dtype=x.dtype)
    dx = {"decoded": gradient(base, x, dy), "compensated": gradient(fast, x, dy)}
    if not torch.equal(dx["decoded"](), dx["compensated"]()):
        raise RuntimeError("相同上游梯度下的输入梯度不一致")
    backward = compare(dx, dx["decoded"]().float(), args.rounds, args.reps)
    return dict(rows=rows, chunks=chunks, used=used, shape=[base.out_features, base.in_features],
                outlier=args.outlier, forward=forward, backward=backward, dx_equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transformer", type=Path)
    parser.add_argument("--layer", type=int, default=10)
    parser.add_argument("--rows", nargs="+", type=int, default=[512, 4217, 8386])
    parser.add_argument("--names", nargs="+", choices=PROJECTIONS, default=["q", "ffn_up_gate", "ffn_down"])
    parser.add_argument("--keys", nargs="+", help="其他底模的完整浮点主干矩阵键，优先于 --layer 和 --names")
    parser.add_argument("--outlier", type=float, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--reps", type=int, default=6)
    args = parser.parse_args()
    if not all(512 <= r <= 65535 for r in args.rows) or min(args.rounds, args.reps) < 1:
        parser.error("输入行数需在 512–65535 内，测量次数需为正整数")
    if not torch.cuda.is_available() or not hardware.nvfp4_forward(torch.cuda.get_device_capability()):
        parser.error("需要 SM 12.0 或 12.1")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(93451)
    print(json.dumps(dict(model=torch.cuda.get_device_name(), torch=torch.__version__, seed=93451,
                          rounds=args.rounds, reps=args.reps, layer=args.layer)))
    for name in args.keys or args.names:
        key = name if args.keys else f"layers.{args.layer}.proj.{name}.weight"
        pair = make_pair(args.transformer, key, device)
        for rows in args.rows:
            print(json.dumps(dict(projection=name, **case(pair, rows, device, args))), flush=True)
        del pair


if __name__ == "__main__":
    main()
