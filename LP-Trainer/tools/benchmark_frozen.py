"""Time isolated frozen MOSS projections, including the real autograd dX path. No training or output files."""

import argparse
import json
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
    return dict(projection=key, shape=[args.rows, k, n], weight_rel_l2=round(storage, 7),
                forward=forward, backward=backward, hits=hits)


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


def measure_packed(args, key, device):
    weight = read(args.transformer, key, device)
    n, k = weight.shape
    layers = packed_pair(weight, device)
    x = torch.randn(args.rows, k, dtype=torch.bfloat16, device=device, requires_grad=True)
    dy = torch.randn(args.rows, n, dtype=torch.bfloat16, device=device).mul_(.0001)
    ops = {
        "decode": {name: (lambda op=layer: op.matrix(device, torch.bfloat16)) for name, layer in layers.items()},
        "forward": {name: (lambda op=layer: op(x)) for name, layer in layers.items()},
        "backward": {name: gradient(layer, x, dy) for name, layer in layers.items()},
    }
    results = dict(projection=key, shape=[args.rows, k, n])
    for label, calls in ops.items():
        reference = calls["scalar"]().detach()
        if not torch.equal(reference.view(torch.int16), calls["vector"]().detach().view(torch.int16)):
            raise SystemExit(f"NVFP4 的 {label} 结果不一致")
        results[label] = compare(calls, reference.float(), args.rounds,
                                 max(32, args.reps) if label == "decode" else args.reps)
    return results


def main():
    parser = argparse.ArgumentParser(description="只读原始 MOSS 分片中的三份投影。输入与上游梯度由固定随机种子生成。")
    parser.add_argument("transformer", type=Path)
    parser.add_argument("--block", type=int, default=10)
    parser.add_argument("--rows", type=int, default=4217)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--nvfp4", action="store_true", help="对比原标量解码和向量解码，逐位核对前向与输入梯度")
    args = parser.parse_args()
    if not 512 <= args.rows <= 65535 or args.block < 0 or min(args.rounds, args.reps) < 1:
        parser.error("请提供有效层号、行数和次数")
    if args.nvfp4:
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
        for projection in ("q", "ffn_up_gate", "ffn_down"):
            key = f"layers.{args.block}.proj.{projection}.weight"
            run = measure_packed if args.nvfp4 else measure
            print(json.dumps(run(args, key, device)), flush=True)


if __name__ == "__main__":
    main()
