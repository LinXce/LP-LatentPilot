"""Local CUDA benchmark of an INT8 projection plus LoRA, including dX and both adapter gradients."""

import argparse
import json
import statistics

import torch

from lp_trainer.methods import lora_int8
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.models import cuda_ops, int8_kernels
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


def positive(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return value


def options(argv=None):
    parser = argparse.ArgumentParser(description="单层 INT8 + LoRA 前向与反向测速，仅生成随机张量")
    parser.add_argument("--rows", type=positive, default=4251, help="批量乘以每条序列的 token 数")
    parser.add_argument("--width", type=int, default=3072, choices=(3072, 6144, 8192, 16384))
    parser.add_argument("--out", type=int, default=3072, choices=(1536, 2048, 3072, 6144, 8192, 16384))
    parser.add_argument("--rank", type=positive, default=32)
    parser.add_argument("--rotation", type=int, choices=(0, 256), default=256)
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--runs", type=positive, default=30)
    args = parser.parse_args(argv)
    if args.rank > min(args.width, args.out):
        parser.error("Rank 超过投影维度")
    if args.rows * max(args.width, args.out) >= 2**31:
        parser.error("单张量超过 INT8 融合算子的索引范围")
    return args


def _time(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(runs + 1)]
    for event in events:
        event.record()
    torch.cuda.synchronize()
    events[0].record()
    for end in events[1:]:
        fn()
        end.record()
    events[-1].synchronize()
    times = [a.elapsed_time(b) * 1000 for a, b in zip(events[:-1], events[1:], strict=True)]
    return round(statistics.median(times), 2)


def _errors(results, reference):
    errors = {}
    for name, v, r in zip(("out", "dx", "down", "up"), results, reference, strict=True):
        v, r = v.float(), r.float()
        delta = (v - r).norm() / r.norm().clamp_min(1.e-30)
        if not torch.isfinite(delta):
            raise RuntimeError(f"{name} 的误差不是有限数")
        errors[name] = delta.item()
    return errors


def measure(args):
    """One process, one layer, identical inputs and nonzero adapters for every strategy."""
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("此项测试需要支持 BF16 的 NVIDIA CUDA 设备（SM80 及以上）")
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(81)
    records = []

    def event(key, **payload):
        records.append({"event": key, **payload})

    kernels = cuda_ops.build_kernels(device, True, event)
    if not kernels:
        raise RuntimeError("当前 PyTorch 不能编译 NVRTC 算子，无法比较融合路径")
    scale = torch.rand(args.out, device=device, generator=generator) * 0.0003 + 0.00002
    w = torch.randint(-127, 128, (args.out, args.width), dtype=torch.int8, device=device, generator=generator)
    base = FrozenProjection(w, scale=scale, rotation=args.rotation)
    x = torch.randn((1, args.rows, args.width), dtype=torch.bfloat16, device=device,
                    requires_grad=True, generator=generator)
    dy = torch.randn((1, args.rows, args.out), dtype=x.dtype, device=device, generator=generator)
    with torch.random.fork_rng(devices=[device.index]):
        torch.cuda.manual_seed(92)
        layer = LoRALinear(base, args.rank, 4 * args.rank, device, 0.)
    layer.fused_add = True
    with torch.no_grad():
        layer.up.normal_(std=0.02, generator=generator)

    def iteration():
        output = layer(x)
        grads = torch.autograd.grad(output, (x, layer.down, layer.up), dy)
        return output.detach(), *grads

    rows = []
    with training_math(True):
        for policy in ("legacy", "auto", "experimental"):
            records.clear()
            base.kernels = kernels
            layer.int8_up = None
            if policy != "legacy":
                lora_int8.enable([layer], device, event)
                int8_kernels.enable(layer, device, event, experimental=policy == "experimental")
            result = iteration()
            if policy == "legacy":
                reference = result
            error = _errors(result, reference)
            del result
            us = _time(iteration, args.warmup, args.runs)
            rows.append({"kernel_mode": policy, "median_us": us, "relative_l2": error, "events": records.copy()})
    return {"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "cuda": torch.version.cuda,
            "shape": vars(args), "results": rows}


if __name__ == "__main__":
    try:
        print(json.dumps(measure(options()), indent=2, ensure_ascii=False, allow_nan=False))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
