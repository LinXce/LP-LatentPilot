"""Compare on-demand copies and two NVFP4 layer windows, without a training run."""
import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from lp_trainer.models.moss_layout import PROJECTIONS
from lp_trainer.models.nvfp4_pack import encode, global_scale, swizzle
from lp_trainer.models.nvfp4_storage import PackedProjection, enable_fast_decode
from lp_trainer.models.paging import available_host_bytes, enable_prefetch


def weights(folder, first, count):
    keys = [f"layers.{i}.proj.{name}.weight" for i in range(first, first + count) for name in PROJECTIONS]
    items = {}
    for shard in sorted(folder.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as data:
            for key in set(keys) & set(data.keys()):
                raw = data.get_tensor(key)
                if raw.dtype not in (torch.float16, torch.bfloat16):
                    raise ValueError("要求浮点 MOSS 分片")
                factor = global_scale([raw], key)
                packed, scales = encode(raw, factor)
                items[key] = dict(weight=packed, block_scale=swizzle(scales).view(torch.float8_e4m3fn),
                                  tensor_scale=factor, dtype=torch.bfloat16)
                del packed, scales, raw
    if missing := set(keys) - items.keys():
        raise ValueError(f"找不到未合并投影 {min(missing)}")
    return [[items[key] for key in keys[i:i + len(PROJECTIONS)]] for i in range(0, len(keys), len(PROJECTIONS))]


def compile_case(items, device, mode):
    model = torch.nn.ModuleList(torch.nn.ModuleList(PackedProjection(**p) for p in group) for group in items)
    if not enable_fast_decode(model, device, print):
        raise RuntimeError("NVFP4 解码加速不可用")
    window = None
    if mode != "direct":
        window = enable_prefetch(model, len(items), device, print, groups=model, staging=mode == "staged")
        if not window or window.staging != (mode == "staged"):
            raise RuntimeError("本机内存不足，预取未按计划安装")
    return model, window


def cycle(case, x, checks=None):
    """One forward order and one reverse order. No optimizer or dataset."""
    model, window = case
    if window:
        window.begin_batch()
    for blocks, transpose in ((model, False), (reversed(model), True)):
        for group in blocks:
            for layer in (reversed(group) if transpose else group):
                w = layer.matrix(layer.table.device, torch.bfloat16)
                y = x[w.shape[0]] @ w if transpose else x[w.shape[1]] @ w.T
                if checks is not None:
                    checks.append(y[:2, :128].clone())
                del y, w
    if window:
        window.end_batch(False)


def compare(cases, rows, rounds, device):
    widths = {size for group in cases["direct"][0] for m in group for size in (m.in_features, m.out_features)}
    x = {k: torch.randn(rows, k, device=device, dtype=torch.bfloat16) for k in sorted(widths)}
    times = {name: [] for name in cases}
    peaks = {}
    reference = None
    for name, case in cases.items():
        sample = []
        cycle(case, x, sample)
        output = torch.stack(sample)
        if reference is None:
            reference = output
        elif not torch.equal(output, reference):
            raise RuntimeError(f"{name} 输出抽查不一致")
        cycle(case, x)
    torch.cuda.synchronize(device)
    for i in range(rounds):
        for name in (cases if i % 2 == 0 else reversed(cases)):
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
            start = time.perf_counter()
            cycle(cases[name], x)
            torch.cuda.synchronize(device)
            times[name].append(round((time.perf_counter() - start) * 1e3, 3))
            peak = torch.cuda.max_memory_allocated(device) - base
            peaks[name] = max(peaks.get(name, 0), peak)
    result = {"rows": rows}
    for name, values in times.items():
        model, window = cases[name]
        gpu = host = 0
        if window:
            gpu = sum(slot.data.nbytes for slot in window.slots)
            host = gpu if window.staging else sum(src.nbytes for src in window.sources)
        result[name] = dict(median_ms=round(median(values), 3), samples_ms=values,
                            device_ring_mib=round(gpu / 2**20, 2), host_payload_mib=round(host / 2**20, 2),
                            extra_mib=round((peaks[name] + gpu) / 2**20, 2))
    return result


def main():
    parser = argparse.ArgumentParser(description="只读 MOSS 浮点分片，对照 NVFP4 搬运路径")
    parser.add_argument("transformer", type=Path)
    parser.add_argument("--first", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=4, choices=range(2, 9))
    parser.add_argument("--rows", type=int, default=[512, 4217], nargs="+")
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    if min(args.rows) < 16 or max(args.rows) > 8192 or args.rounds < 2 or args.first < 0:
        parser.error("请核对输入尺寸及重复次数")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error("需要支持 BF16 的 NVIDIA 显卡")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.mem_get_info(device)[0] < 3 * 2**30 or available_host_bytes() < 6 * 2**30:
        parser.error("请在显存与系统内存空闲时比较")
    torch.manual_seed(87)
    torch.set_num_threads(2)
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(device), torch=torch.__version__, first=args.first,
                          blocks=args.blocks, rounds=args.rounds)), flush=True)
    items = weights(args.transformer, args.first, args.blocks)
    cases = {name: compile_case(items, device, name) for name in ("direct", "staged", "pinned")}
    for rows in args.rows:
        print(json.dumps(compare(cases, rows, args.rounds, device)), flush=True)


if __name__ == "__main__":
    main()
