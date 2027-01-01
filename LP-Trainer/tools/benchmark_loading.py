"""Time local MOSS DiT loading only. Never start the service, train, download, or write weights."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from lp_trainer.components.registry import REGISTRY
from lp_trainer.models.load_compression import LoadEncoder
from lp_trainer.models.moss import load_dit
from lp_trainer.models.quant import FrozenProjection


def sample(part, device, mode, fused, offload, *, all_bytes=False, prepare=True):
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    encoder = LoadEncoder(device, mode, prepare=prepare) if fused else None
    start = perf_counter()
    model = load_dit(part, device, torch.bfloat16, offload, mode,
                     accelerate_compression=True, encoder=encoder)
    torch.cuda.synchronize(device)
    result = dict(fused=fused, seconds=round(perf_counter() - start, 6),
                  allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
                  reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20, 2))
    layers = [layer for layer in model.modules() if isinstance(layer, FrozenProjection)]
    if encoder and (not encoder.used or encoder.used != len(layers)):
        raise SystemExit(f"融合路径未完整命中，停止比较。{encoder.used}/{len(layers)}，{dict(encoder.misses)}")
    result["projections"] = len(layers)
    result["pinned_ring"] = bool(encoder and encoder.uploads)
    if mode == "nvfp4":
        result["prepared"] = encoder.prepared if encoder else 0
    if not layers:
        raise SystemExit("模型没有可比较的投影")
    if all_bytes:
        # After timing. Stream the digest rather than retaining two copies on host.
        import hashlib

        digest = hashlib.sha256()
        for layer in layers:
            for value in layer.buffers():
                digest.update(value.detach().reshape(-1).view(torch.uint8).cpu().contiguous().numpy().data)
        result["sha256"] = digest.hexdigest()
        check = [torch.tensor(list(digest.digest()), dtype=torch.uint8)]
    else:
        indices = sorted({min(len(layers) - 1, i) for i in (0, 5, 72, len(layers) // 2 - 1, len(layers) - 1)})
        check = [v.reshape(-1).view(torch.uint8)[:65536].cpu().clone()
                 for i in indices for v in layers[i].buffers()]
    return result, check


def main():
    parser = argparse.ArgumentParser(description="只读本机 MOSS 浮点分片，交替比较两条 CUDA 加载路径。请在设备空闲时运行。")
    parser.add_argument("transformer", type=Path, help="含 config.json、索引和分片的 transformer 目录")
    parser.add_argument("--mode", choices=("int8", "fp8", "nvfp4"), default="int8")
    parser.add_argument("--check-all", action="store_true", help="计时结束后，核对所有投影和比例的完整字节摘要")
    parser.add_argument("--runs", type=int, default=3, help="每条路径的计时次数，不含各一次预热")
    parser.add_argument("--offload", type=int, default=0, help="卸载到 CPU 的前 N 个块")
    parser.add_argument("--compare-preparation", action="store_true",
                        help="仅 NVFP4。在相同 CUDA 编码器上交替比较串行和提前一份计算比例。")
    args = parser.parse_args()
    if args.compare_preparation and args.mode != "nvfp4":
        parser.error("并行准备只适用于 NVFP4")
    if args.runs < 1 or args.offload < 0:
        parser.error("计时次数必须为正整数，卸载块数不能为负")
    folder = args.transformer.resolve()
    if not (folder / "config.json").is_file():
        parser.error("未找到 transformer/config.json")
    part = REGISTRY.models["moss_image_base"].inspect_transformer(
        [folder / "config.json", *sorted(folder.glob("*.index.json")), *sorted(folder.glob("*.safetensors"))])
    if not part.get("projection_formats") or set(part["projection_formats"]) - {"BF16", "FP16"}:
        parser.error("仅比较原始 BF16 或 FP16 投影")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("需要支持 BF16 的 CUDA 设备")
    torch.set_num_threads(2)
    device = torch.device("cuda", torch.cuda.current_device())
    print(json.dumps(dict(device=torch.cuda.get_device_name(device), torch=torch.__version__,
                          mode=args.mode, offload=args.offload)), flush=True)
    baseline = None
    results = {True: [], False: []}
    for i in range(args.runs + 1):
        for candidate in ((False, True) if i % 2 == 0 else (True, False)):
            record, check = sample(part, device, args.mode, candidate or args.compare_preparation,
                                   args.offload, all_bytes=args.check_all,
                                   prepare=candidate or not args.compare_preparation)
            if args.compare_preparation and candidate != bool(record["prepared"]):
                raise SystemExit("并行准备未按预期启用，请检查主存余量和底模类型")
            if baseline is None:
                baseline = check
            elif not all(torch.equal(x, y) for x, y in zip(check, baseline, strict=True)):
                raise SystemExit("编码或尺度抽查不一致，停止比较")
            print(json.dumps(dict(round=i, **record)), flush=True)
            if i:
                results[candidate].append(record)
    for candidate, rows in results.items():
        keys = ("seconds", "allocated_mib", "reserved_mib")
        tag = "prepare" if args.compare_preparation else "fused"
        print(json.dumps({tag: candidate, "median": {k: median(r[k] for r in rows) for k in keys}}))


if __name__ == "__main__":
    main()
