"""Read-only frozen loading benchmark, with no queue jobs or optimizer updates."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import file_stamp
from lp_trainer.models.frozen_reuse import Slot, building, queued
from lp_trainer.models.load_compression import LoadEncoder
from lp_trainer.models.nvfp4_storage import PackedProjection
from lp_trainer.models.paging import available_host_bytes
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.speed_probe import release


def source(base, path):
    if base == "moss_image_base":
        from lp_trainer.models.moss import load_dit

        files = [path / "config.json", *sorted(path.glob("*.index.json")), *sorted(path.glob("*.safetensors"))]
    elif base == "anima":
        from lp_trainer.components.anima.backbone import load_dit

        files = [path]
    else:
        from lp_trainer.components.krea2.backbone import load_dit

        files = [path]
    return load_dit, files


def digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(str((name, str(tensor.dtype), list(tensor.shape))).encode("utf8"))
        h.update(tensor.detach().reshape(-1).view(torch.uint8).cpu().contiguous().numpy().data)
    return h.hexdigest()


def measure(part, loader, base, mode, slot, phase, offload, verify):
    release(True)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats(device)
    messages = []
    run = SimpleNamespace(parts={"transformer": part}, stopping=lambda: False,
                          cfg={"components": {"base_model": base}, "runtime": {"compute_mode": "fast_bf16"}},
                          emit=lambda event, **row: messages.append(row) if event == "model_reuse" else None)
    encoder = LoadEncoder(device, mode) if mode != "native" else None
    keep = phase in ("capture", "repeat")
    start = perf_counter()
    with queued(slot, keep), building(run):
        model = loader(part, device, torch.bfloat16, offload, mode,
                       accelerate_compression=True, encoder=encoder)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    layers = [m for m in model.modules() if isinstance(m, FrozenProjection)]
    if not layers or len(messages) != 1 or messages[0]["hit"] != (phase in ("repeat", "last")):
        raise RuntimeError(f"复用行为不符，检查内存余量与底模格式。{messages}")
    if bool(slot.size) != keep:
        raise RuntimeError(f"冻结副本保留状态不符。{messages}")
    if phase in ("repeat", "last") and encoder and encoder.used:
        raise RuntimeError("命中后仍在执行量化")
    result = dict(phase=phase, offload=offload, projections=len(layers),
                  host_projections=sum(not m.weight.is_cuda for m in layers),
                  packed=sum(isinstance(m, PackedProjection) for m in layers),
                  encoded=encoder.used if encoder else 0, seconds=round(elapsed, 5),
                  copy_mib=round(slot.size / 2**20, 2),
                  allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
                  reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20, 2))
    if verify:
        result["digest"] = digest(model)
    del model, layers, encoder
    gc.collect()
    torch.cuda.synchronize(device)
    result["retained_mib"] = round(torch.cuda.memory_allocated(device) / 2**20, 2)
    return result


def main():
    parser = argparse.ArgumentParser(description="只读底模，测试相邻任务的冻结投影复用。只在空闲设备上运行。")
    parser.add_argument("path", type=Path, help="MOSS 的 transformer 目录，或 Anima / Krea 2 的 DiT 文件")
    parser.add_argument("--model", choices=("moss_image_base", "anima", "krea2"), default="moss_image_base")
    parser.add_argument("--mode", choices=("nvfp4", "native", "int8", "fp8"), default="nvfp4")
    parser.add_argument("--offload", type=int, default=2)
    parser.add_argument("--move", type=int, help="复用时改为卸载这些块，默认与第一次相同")
    parser.add_argument("--runs", type=int, default=3, help="每组首轮完整核对字节，之后报告用时中位数")
    args = parser.parse_args()
    if args.runs < 1 or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("需要正计时次数和支持 BF16 的空闲 CUDA 设备")
    torch.set_num_threads(2)
    loader, files = source(args.model, args.path.resolve())
    stamps = [file_stamp(p.stat()) for p in files]
    part = REGISTRY.models[args.model].inspect_transformer(files)
    device = torch.cuda.current_device()
    if available_host_bytes() < (14 if args.model == "krea2" else 9) * 2**30:
        raise SystemExit("本机系统内存余量不足")
    print(json.dumps(dict(model=args.model, mode=args.mode, device=torch.cuda.get_device_name(device),
                          torch=torch.__version__, formats=part.get("projection_formats"))), flush=True)
    move = args.move if args.move is not None else args.offload
    slot = Slot()
    groups = {"standalone": [], "capture": [], "repeat": [], "last": []}
    expected = None
    for i in range(args.runs + 1):
        for phase in groups:
            count = move if phase in ("repeat", "last") else args.offload
            row = measure(part, loader, args.model, args.mode, slot, phase, count, i == 0)
            if [file_stamp(p.stat()) for p in files] != stamps:
                raise SystemExit("文件已变化")
            if i:
                groups[phase].append(row)
            else:
                expected = expected or row["digest"]
                if expected != row["digest"]:
                    raise SystemExit("权重或比例字节不一致")
            print(json.dumps(dict(round=i, **row)), flush=True)
    for phase, records in groups.items():
        keys = ("seconds", "allocated_mib", "reserved_mib", "copy_mib", "retained_mib")
        print(json.dumps(dict(phase=phase, median={k: median(r[k] for r in records) for k in keys})))


if __name__ == "__main__":
    main()
