"""Time isolated frozen MOSS projections, including the real autograd dX path. No training or output files."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import torch

from lp_trainer.kernels import fp8_gemm, hardware
from lp_trainer.models import fp8_decode
from lp_trainer.models.quant import FrozenProjection, compress
from lp_trainer.models.weights import _reader
from lp_trainer.runtime import training_math


def read(folder, name, device):
    for file in ([folder] if folder.is_file() else sorted(folder.glob("*.safetensors"))):
        with _reader(file, stream=True) as shard:
            if name not in shard.keys():
                continue
            data = shard.get_tensor(name)
            if data.dtype not in (torch.float16, torch.bfloat16) or data.ndim != 2:
                raise SystemExit(f"{name} 须为 FP16 或 BF16 二维矩阵")
            return data.to(device=device, dtype=torch.bfloat16)
    raise SystemExit(f"未找到 {name}")


def compare(calls, reference, rounds, reps):
    """Warm each variant and alternate measurement order to reduce clock bias."""
    result = {}
    for name, op in calls.items():
        for _ in range(3):
            op()
        delta = op().detach().float().sub_(reference)
        error = float(delta.norm() / reference.norm().clamp_min(1.e-12))
        if not 0 <= error < float("inf"):
            raise SystemExit("遇到了非有限结果，停止计时")
        result[name] = dict(rel_l2=round(error, 7), samples_us=[], allocated_mib=0.)
        del delta
    return time_calls(calls, result, rounds, reps)


def time_calls(calls, result, rounds, reps):
    torch.cuda.synchronize()
    for turn in range(rounds):
        for name in (reversed(calls) if turn % 2 else calls):
            op = calls[name]
            row = result[name]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start.record()
            for _ in range(reps):
                op()
            end.record()
            end.synchronize()
            extra = (torch.cuda.max_memory_allocated() - base) / 2**20
            row["samples_us"].append(round(start.elapsed_time(end) * 1000 / reps, 2))
            row["allocated_mib"] = max(row["allocated_mib"], round(extra, 2))
    for row in result.values():
        row["median_us"] = round(median(row["samples_us"]), 2)
    return result


def gradient(layer, x, dy):
    y = layer(x)
    return lambda: torch.autograd.grad(y, x, dy, retain_graph=True)[0]


def compare_stream(args, plan, dx):
    """Same forward graph, activation precision, weights and upstream gradient."""
    tile = plan.gradient_rows

    def original():
        plan.gradient_rows = 0
        try:
            return dx()
        finally:
            plan.gradient_rows = tile

    ref = original()
    if not torch.equal(ref.view(torch.int16), dx().view(torch.int16)):
        raise SystemExit("分段输入梯度与单次计算不一致")
    return compare({"whole": original, "streamed": dx}, ref.float(), args.rounds, args.reps)


def layer_pair(weight, device):
    codes, scale = compress(weight, "fp8")
    pair = torch.nn.ModuleList(FrozenProjection(codes, scale=scale) for _ in range(2))

    def emit(kind, **data):
        if kind == "warning":
            print(data["message"], flush=True)

    if fp8_decode.enable(pair, device, emit) != 2:
        raise SystemExit("本机没有可比较的向量解码器")
    plan = fp8_gemm.enable(pair[1], device, "full", emit)
    if not plan:
        raise SystemExit("本机没有可比较的 FP8 矩阵乘法")
    return dict(decode=pair[0], fp8=pair[1]), plan


def measure(args, key, device):
    weight = read(args.transformer, key, device)
    n, k = weight.shape
    layers, plan = layer_pair(weight, device)
    x = torch.randn(args.rows, k, dtype=torch.bfloat16, device=device, requires_grad=True)
    dy = torch.randn(args.rows, n, dtype=torch.bfloat16, device=device).mul_(.0001)
    fwd = {name: (lambda op=layer: op(x)) for name, layer in layers.items()}
    baseline = fwd["decode"]().detach().float()
    wd = layers["decode"].matrix(device, torch.bfloat16)
    storage = float((wd.float() - weight.float()).norm() / weight.float().norm())
    del wd
    forward = compare(fwd, baseline, args.rounds, args.reps)
    del baseline
    bwd = {name: gradient(layer, x, dy) for name, layer in layers.items()}
    backward = compare(bwd, bwd["decode"]().float(), args.rounds, args.reps)
    hits = plan.summary()
    if not hits["forward"] or not hits["backward"] or hits["fallbacks"]:
        raise SystemExit(f"没有完整命中算子，停止比较 {hits}")
    result = dict(projection=key, shape=[args.rows, k, n], weight_rel_l2=round(storage, 7),
                  forward=forward, backward=backward, hits=hits)
    if args.compare_stream and plan.streamed:
        result["stream"] = compare_stream(args, plan, bwd["fp8"])
    return result


def packed_pair(weight, device):
    """Recreate the 0.6.19 scalar lookup only for this benchmark."""
    from lp_trainer.models import nvfp4_pack as pack
    from lp_trainer.models.nvfp4_storage import PackedProjection, enable_fast_decode
    from lp_trainer.models.nvrtc import compile_kernel

    kernel = compile_kernel(r"""
extern "C" __global__ void scalar(const unsigned char *data, const unsigned char *scales,
                                     const unsigned short *table, unsigned int *dst, int count) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair < count) {
        unsigned int byte = data[pair];
        unsigned int base = 16u * (scales[pair / 8] & 127u);
        unsigned int first = table[base + (byte >> 4)];
        unsigned int second = table[base + (byte & 15u)];
        dst[pair] = first | (second << 16);
    }
}
""", "scalar")

    class Scalar(PackedProjection):
        def matrix(self, device, dtype):
            data, block = self.stored_weight(device), self.block.to(device)
            if (not data.is_cuda or dtype != torch.bfloat16 or self.table.device != data.device
                    or not data.is_contiguous() or data.numel() >= 2**31):
                raise SystemExit("标量解码不支持当前布局")
            n = data.numel()
            out = torch.empty((self.out_features, self.in_features), device=device, dtype=dtype)
            kernel(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1),
                   args=[data, block, self.table, out, n])
            return out

    w = weight.cpu()
    factor = pack.global_scale([w], "projection")
    codes, scales = pack.encode(w, factor)
    info = dict(weight=codes, block_scale=pack.swizzle(scales).view(torch.float8_e4m3fn),
                tensor_scale=factor, dtype=torch.bfloat16)
    old, new = (cls(**info).to(device) for cls in (Scalar, PackedProjection))
    if not enable_fast_decode(new, device, print):
        raise SystemExit("NVFP4 解码器不可用")
    grid = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=device, dtype=torch.bfloat16)
    old.table = new.table[:, None] * torch.cat([grid, -grid])
    return {"scalar": old, "vector": new}


def byte_projections(args, device, key=None, source=None):
    """Read packed weights and metadata through the production loader."""
    from lp_trainer.models.inputs import inspect_part
    from lp_trainer.models import int8_weight, w4_decode
    from lp_trainer.models.weights import tensors

    grouped = bool(args.grouped_config)
    enable = w4_decode.enable if grouped else int8_weight.enable
    part = inspect_part("transformer", [args.grouped_config or args.int8_config, args.transformer])
    if source is not None:
        source.update(part["projection_formats"])

    def one(name):
        if not key or name == key or (key.endswith(".q.weight") and name == key.removesuffix("q.weight") + "qkv.weight"):
            return name
        return None

    for name, value, rotation, extras in tensors(part, "transformer", select=one, stream=True):
        if (key and name != key or value.dtype != torch.int8 or "scale" not in extras
                or ("relative" in extras) != grouped):
            continue
        w = value.to(device)
        fields = {k: v.to(device) for k, v in extras.items()}
        ref, trial = (FrozenProjection(w, rotation=rotation, **fields) for _ in range(2))
        if not enable(trial, device, {"compute_mode": "fast_bf16"}, lambda *a, **kw: None, scope="transformer"):
            raise SystemExit(f"快速解码不可用 {name}")
        if not grouped:
            out = torch.empty_like(w, dtype=torch.bfloat16)
            if not trial.int8_decoder.accepts(w, trial.scale, out):
                raise SystemExit(f"INT8 权重未命中向量解码 {name}")
            del out
        yield name, {"native": ref, "vector": trial}


def check_all_bytes(args, device):
    checked = 0
    source = {}
    for name, layers in byte_projections(args, device, source=source):
        reference = layers["native"].matrix(device, torch.bfloat16)
        actual = layers["vector"].matrix(device, torch.bfloat16)
        if not torch.equal(reference.view(torch.int16), actual.view(torch.int16)):
            raise SystemExit(f"解码不一致 {name}")
        checked += 1
        del reference, actual, layers
    if not checked:
        raise SystemExit("未找到匹配的投影")
    key = "checked_grouped" if args.grouped_config else "checked_int8"
    print(json.dumps({key: checked, "source": source}), flush=True)


def projection_pair(args, key, device):
    if args.nvfp4:
        return packed_pair(read(args.transformer, key, device), device)
    layers = next((pair for _, pair in byte_projections(args, device, key)), None)
    if not layers:
        raise SystemExit(f"未找到符合要求的 {key}")
    return layers


def measure_packed(args, key, device):
    layers = projection_pair(args, key, device)
    n, k = layers["vector"].out_features, layers["vector"].in_features
    original = next(iter(layers))
    x = torch.randn(args.rows, k, dtype=torch.bfloat16, device=device, requires_grad=True)
    dy = torch.randn(args.rows, n, dtype=torch.bfloat16, device=device).mul_(.0001)
    ops = {
        "decode": {name: (lambda op=layer: op.matrix(device, torch.bfloat16)) for name, layer in layers.items()},
        "forward": {name: (lambda op=layer: op(x)) for name, layer in layers.items()},
        "backward": {name: gradient(layer, x, dy) for name, layer in layers.items()},
    }
    results = dict(projection=key, shape=[args.rows, k, n])
    for label, calls in ops.items():
        reference = calls[original]().detach()
        if not torch.equal(reference.view(torch.int16), calls["vector"]().detach().view(torch.int16)):
            raise SystemExit(f"{key} 的 {label} 结果不一致")
        results[label] = compare(calls, reference.float(), args.rounds,
                                 max(32, args.reps) if label == "decode" else args.reps)
    return results


def measure_grouped(args, key, device):
    """Compare identical stored weights. No files are written for floating sources."""
    from lp_trainer.kernels import grouped_gemm
    from lp_trainer.models import w4_decode, w6_pack

    def emit(event, **data):
        if event == "warning":
            raise SystemExit(data["message"])

    if args.grouped_config:
        layers = projection_pair(args, key, device)
        base, trial = layers["vector"], layers["native"]
        trial.w4_decoder = base.w4_decoder
    else:
        weight = read(args.transformer, key, "cpu")
        c, g, r = (v.to(device) for v in w6_pack.encode(weight, key))
        base, trial = (FrozenProjection(c, scale=r, relative=g, rotation=256) for _ in range(2))
        w4_decode.enable(base, device, dict(compute_mode="fast_bf16"), emit, scope="transformer")
        trial.w4_decoder = base.w4_decoder
    plan = grouped_gemm.enable(trial, device, args.grouped_gemm, emit)
    if not plan:
        raise SystemExit("此投影未启用分组矩阵乘法")
    n, k = base.out_features, base.in_features
    x = torch.randn(args.rows, k, dtype=torch.bfloat16, device=device, requires_grad=True)
    dy = torch.randn(args.rows, n, dtype=torch.bfloat16, device=device).mul_(.001)
    results = dict(projection=key, shape=[args.rows, k, n], mode=args.grouped_gemm)
    for label, calls in (("forward", {"bf16": lambda: base(x), "trial": lambda: trial(x)}),
                         ("backward", {"bf16": gradient(base, x, dy), "trial": gradient(trial, x, dy)})):
        results[label] = compare(calls, calls["bf16"]().detach().float(), args.rounds, args.reps)
    results["dispatch"] = plan.summary()
    if args.compare_stream and plan.gemm.streamed:
        results["stream"] = compare_stream(args, plan.gemm, gradient(trial, x, dy))
    if not plan.gemm.forward or (args.grouped_gemm == "full" and not plan.gemm.backward):
        raise SystemExit("当前投影未命中目标算子，请检查形状与设备")
    if args.grouped_gemm == "forward" and results["backward"]["trial"]["rel_l2"]:
        raise SystemExit("仅前向模式改变了同一上游梯度对应的输入梯度")
    return results


def measure_convrot_qkv(args, device):
    from lp_trainer.models.cuda_ops import share_input

    layers = [projection_pair(args, f"layers.{args.block}.proj.{key}.weight", device)["vector"] for key in "qkv"]
    if any(m.rotation != 256 for m in layers):
        raise SystemExit("需要三路 ConvRot-256 权重")
    x = torch.randn((1, args.rows, layers[0].in_features), device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = tuple(torch.randn(1, args.rows, m.out_features, device=device, dtype=x.dtype) for m in layers)

    def project(shared, back):
        with share_input(x) if shared else nullcontext():
            y = tuple(m(x) for m in layers)
        return (*y, *torch.autograd.grad(y, x, dy)) if back else y

    baseline, trial = project(False, True), project(True, True)
    if not all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(baseline, trial, strict=True)):
        raise SystemExit("QKV 输出或输入梯度与分开旋转的结果存在差异")
    del baseline, trial
    result = dict(rows=args.rows, block=args.block, bitwise_equal=True)
    for key, back in (("forward", False), ("forward_dx", True)):
        calls = {"separate": lambda: project(False, back), "shared": lambda: project(True, back)}
        for _ in range(3):
            for fn in calls.values():
                fn()
        stats = {name: dict(samples_us=[], allocated_mib=0.) for name in calls}
        result[key] = time_calls(calls, stats, args.rounds, args.reps)
    return result


def main():
    parser = argparse.ArgumentParser(description="只读原始 MOSS 分片中的三份投影。输入与上游梯度由固定随机种子生成。")
    parser.add_argument("transformer", type=Path)
    parser.add_argument("--block", type=int, default=10)
    parser.add_argument("--rows", type=int, default=4217)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--reps", type=int, default=4)
    codec = parser.add_mutually_exclusive_group()
    codec.add_argument("--nvfp4", action="store_true", help="对比原标量解码和向量解码，逐位核对前向与输入梯度")
    codec.add_argument("--int8-config", type=Path, help="提供主干 config.json，位置参数传入单文件 INT8 / ConvRot")
    codec.add_argument("--grouped-config", type=Path, help="提供主干 config.json，位置参数传入 W4A8 或 W6A8 文件")
    parser.add_argument("--grouped-gemm", choices=("forward", "full"),
                        help="从浮点分片现场压缩为 W6A8，或配合 --grouped-config 比较已有分组文件")
    parser.add_argument("--compare-stream", action="store_true", help="逐位核对命中的分段输入梯度并比较额外显存")
    parser.add_argument("--check-all-grouped", action="store_true", help="核对全部分组投影的 BF16 解码")
    parser.add_argument("--check-all-int8", action="store_true", help="逐一核对全部支持的 INT8 投影")
    parser.add_argument("--convrot-qkv", action="store_true", help="比较三路 BF16 输入的独立旋转与共享旋转")
    args = parser.parse_args()
    if args.compare_stream and (args.grouped_gemm != "full" and
                                (args.grouped_gemm or args.grouped_config or args.nvfp4 or args.int8_config)):
        parser.error("--compare-stream 需要默认的 FP8 矩阵乘法或 --grouped-gemm full")
    if args.grouped_gemm and (args.convrot_qkv or args.int8_config or args.nvfp4):
        parser.error("--grouped-gemm 仅适用于原始浮点分片或 --grouped-config")
    if args.check_all_grouped and not args.grouped_config:
        parser.error("--check-all-grouped 需要 --grouped-config")
    if args.check_all_int8 and not args.int8_config:
        parser.error("--check-all-int8 需要 --int8-config")
    if args.convrot_qkv and not (args.int8_config or args.grouped_config):
        parser.error("--convrot-qkv 需要 --int8-config 或 --grouped-config")
    if not 512 <= args.rows <= 65535 or args.block < 0 or min(args.rounds, args.reps) < 1:
        parser.error("请提供有效层号、行数和次数")
    if args.nvfp4 or args.int8_config or args.grouped_config or args.grouped_gemm:
        if not torch.cuda.is_available() or not hardware.native_bf16(torch.cuda.get_device_capability()):
            parser.error("需要支持 CUDA BF16 的设备")
    elif not torch.cuda.is_available() or not hardware.fp8_gemm(torch.cuda.get_device_capability()):
        parser.error("需要支持 CUDA 的 SM 8.9 或以上设备")
    torch.set_num_threads(2)
    torch.manual_seed(87)
    device = torch.device("cuda", torch.cuda.current_device())
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
                          seed=87, rounds=args.rounds, reps=args.reps)), flush=True)
    with training_math(True):
        if args.check_all_int8 or args.check_all_grouped:
            check_all_bytes(args, device)
        if args.convrot_qkv:
            print(json.dumps(measure_convrot_qkv(args, device)))
            return
        for projection in ("q", "ffn_up_gate", "ffn_down"):
            key = f"layers.{args.block}.proj.{projection}.weight"
            run = measure_packed if args.nvfp4 or args.int8_config or args.grouped_config else measure
            if args.grouped_gemm:
                run = measure_grouped
            print(json.dumps(run(args, key, device)), flush=True)


if __name__ == "__main__":
    main()
