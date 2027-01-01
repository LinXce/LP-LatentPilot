"""Local CUDA benchmark of an INT8 projection plus LoRA, including dX and both adapter gradients."""

import argparse
import json
import statistics
from types import SimpleNamespace

import torch

from lp_trainer.kernels import int8_gemm, lora_grad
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
    parser.add_argument("--compare-dx", choices=("auto", "experimental"),
                        help="固定计算策略，交替比较原整矩阵转置与分块读取，检查输出及三份梯度")
    parser.add_argument("--compare-adapter", action="store_true",
                        help="配合 --compare-dx，两组都分块读取，单独比较合并 LoRA 输入梯度的收益")
    parser.add_argument("--compare-stream", action="store_true",
                        help="配合 --compare-dx，单独比较 MOSS FFN 上游梯度分段与整张编码")
    parser.add_argument("--gemm", choices=("auto", "fused"), default="auto",
                        help="仅用于 --compare-dx。未标定的 SM80+ 设备可显式选择 fused")
    args = parser.parse_args(argv)
    if args.compare_adapter and not args.compare_dx:
        parser.error("--compare-adapter 需要指定 --compare-dx")
    if args.compare_stream and (not args.compare_dx or args.compare_adapter
                                or (args.width, args.out) != (3072, 16384) or not 3072 <= args.rows <= 32768):
        parser.error("--compare-stream 需要 --compare-dx 和 3072 → 16384 投影，行数 3072～32768，单独对照")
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


def _compare_dx(args, device, layer, kernels, iteration, event):
    base = layer.base
    base.kernels = kernels
    lora_int8.enable([layer], device, event)
    int8_kernels.enable(layer, device, event, experimental=args.compare_dx == "experimental")
    plan = int8_gemm.enable(layer, device, {"int8_gemm": args.gemm}, event)
    if not plan:
        raise RuntimeError("此显卡不支持所选的 INT8 融合策略")
    adapter_dx = lora_grad.enable([layer], device, {"kernel_mode": args.compare_dx}, event)
    if args.rotation and base.kernels.get("convrot_impl") != ("mma" if args.compare_dx == "auto" else "butterfly"):
        raise RuntimeError("未命中请求的 ConvRot 路径")
    # Isolate one change per experiment. Never attribute the gains of a
    # different transpose layout to the adapter epilogue.
    if not args.compare_stream:
        plan.gradient_rows = 0
    if args.compare_adapter or args.compare_stream:
        previous = int8_gemm.Plan(device, event, plan.auto)
        previous.hardware = plan.hardware
        if args.compare_stream and plan.adapter_dx is not None:
            previous.adapter_dx = type(plan.adapter_dx)()
    else:
        previous = SimpleNamespace(project=plan.project)
        plan.adapter_dx = None
    variants = {"previous": previous, "direct": plan}
    base.gemm_plan = variants["previous"]
    ref = iteration()
    base.gemm_plan = plan
    new = iteration()
    if not all(torch.equal(a, b) for a, b in zip(ref, new, strict=True)):
        raise RuntimeError(f"输出或梯度不同，取消测速 {_errors(new, ref)}")
    del ref, new
    if not plan.direct.counts["used"]:
        raise RuntimeError(f"分块转置未命中 {plan.direct.summary()}")
    if args.compare_stream and (not plan.streamed or not previous.direct.counts["used"]):
        raise RuntimeError("当前设备或形状未命中分段反向")
    if args.compare_adapter:
        report = plan.summary().get("adapter_input", {})
        if not report.get("used") or not previous.direct.counts["used"]:
            raise RuntimeError(f"合并 LoRA 输入梯度或对照未命中 {report}")
    timings = {key: [] for key in variants}
    peaks = {}
    for i in range(4):
        for key in (reversed(variants) if i % 2 else variants):
            base.gemm_plan = variants[key]
            for _ in range(args.warmup if i == 0 else 1):
                iteration()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            initial = torch.cuda.memory_allocated()
            timings[key].append(_time(iteration, 0, args.runs))
            extra = round((torch.cuda.max_memory_allocated() - initial) / 2**20, 2)
            peaks[key] = max(extra, peaks.get(key, 0))
    return dict(gpu=torch.cuda.get_device_name(device), torch=torch.__version__, shape=vars(args),
                medians_us={key: round(statistics.median(times), 2) for key, times in timings.items()},
                samples_us=timings, peak_mib=peaks, exact=True, direct=plan.direct.summary(), streamed=plan.streamed,
                convrot=base.kernels.get("convrot_impl"), adapter_dx=adapter_dx.summary() if adapter_dx else None,
                adapter_input=plan.summary().get("adapter_input"))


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
        if args.compare_dx:
            return _compare_dx(args, device, layer, kernels, iteration, event)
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
