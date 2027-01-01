"""Compare two paths of the same local MOSS text encoder. No training or model downloads."""
import argparse
import json
import os
import time
from pathlib import Path
from statistics import median

import torch

from lp_trainer.files import file_stamp
from lp_trainer.models.encoders import Captions
from lp_trainer.models.inputs import inspect_part
from lp_trainer.models.quant import FrozenProjection

_PROMPTS = ("a blue lighthouse against the evening sky, rocks along the shore",
            "a harbor full of birds, " * 20)


def inputs(root, weight):
    config = root / "text_encoder" / "config.json"
    tokenizer = root / "tokenizer"
    files = [tokenizer / key for key in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
    if not all(p.is_file() for p in [weight, config, *files]):
        raise SystemExit("需要本地 Qwen3.5 权重、text_encoder/config.json 和完整 tokenizer 目录")
    part = inspect_part("text_encoder", [config, weight])
    if not any(entry["format"] == "asym_w4a8_int8" for entry in part["quantization"].values()):
        raise SystemExit("该文件不含 W4A8 投影")
    return ({"text_encoder": part, "tokenizer": {"files": [{"path": str(p)} for p in files]}},
            [weight, config, *files])


def measure(captions, samples):
    # The same token IDs are prepared before each timed call.
    captions.preflight(samples, lambda: False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = time.perf_counter()
    result = captions.batch(samples)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    if not all(torch.isfinite(t).all() for t in result):
        raise SystemExit("文本特征出现非有限值，停止比较")
    info = dict(ms=round(elapsed * 1000, 4), allocated_mib=round(peak / 2**20, 3),
                temporary_mib=round((peak - baseline) / 2**20, 3))
    return info, result


def compare(captions, samples, switch, rounds):
    timings = {True: [], False: []}
    reference = None
    for trial in range(1 + rounds):
        for active in ((True, False) if trial % 2 else (False, True)):
            switch(active)
            record, out = measure(captions, samples)
            if reference is None:
                reference = out
            elif any(not torch.equal(x.view(torch.int16), y.view(torch.int16))
                     for x, y in zip(out, reference, strict=True)):
                raise SystemExit("文本特征与原路径不一致，停止比较")
            if trial:
                timings[active].append(record)
    for active, rows in timings.items():
        print(json.dumps(dict(tokens=reference[0].size(0), active=active, samples=rows, bf16_equal=True,
                              median={k: median(r[k] for r in rows) for k in rows[0]})), flush=True)


def decoder_switch(text, device, verify, compare_staging=False):
    pairs = [(m, m.w4_decoder) for m in text.modules() if type(m) is FrozenProjection and m.relative is not None]
    if not pairs or not all(dec for _, dec in pairs):
        raise SystemExit("快速路径没有覆盖全部 W4A8 投影，请检查设备与输入格式")
    if verify:
        for i, (module, decoder) in enumerate(pairs):
            module.w4_decoder = None
            baseline = module.matrix(device, torch.bfloat16)
            module.w4_decoder = decoder
            test = module.matrix(device, torch.bfloat16)
            if not torch.equal(baseline.view(torch.int16), test.view(torch.int16)):
                raise SystemExit(f"第 {i} 个 W4A8 投影与原路径不一致")
            del baseline, test
        print(json.dumps({"verified_matrices": len(pairs)}), flush=True)

    if compare_staging and any(dec.staging is None or not layer.low_vram for layer, dec in pairs):
        raise SystemExit("未获得分块中转内存，请检查主存和显存余量")

    def switch(enabled):
        for layer, decoder in pairs:
            if compare_staging and decoder.staging.disabled:
                raise SystemExit("中转已回退，本次计时无效")
            off = decoder._replace(staging=None) if compare_staging else None
            layer.w4_decoder = decoder if enabled else off
    return switch


def graph_trials(enc, device, runs, report):
    """Rotate order, include warm-up, both parity checks and graph creation in each pass."""
    from lp_trainer.models.text_graph import candidate, prepare

    for prompt in _PROMPTS:
        samples = [dict(text=str(i), prompt=chr(65+i) + " " + prompt, caption="test", image="test")
                   for i in range(24)]
        enc.batch(samples[:1])  # do not charge process-wide compilation to the first pass
        ref = None
        for turn in range(runs):
            for enabled in ((False, True) if turn % 2 == 0 else (True, False)):
                enc.replay = None
                torch.cuda.empty_cache()
                enc.preflight(samples, lambda: False)
                shape = candidate(enc.tokens, enc.cfg["runtime"])
                if not shape or shape[1] != len(samples):
                    raise SystemExit("提示词长度不一致，无法比较")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                outputs, times = [], []
                start = time.perf_counter()
                if enabled:
                    enc.replay = prepare(enc.model, shape, device, enc.cfg["runtime"], report)
                for sample in samples:
                    t0 = time.perf_counter()
                    outputs.extend(enc.batch([sample]))
                    times.append(time.perf_counter() - t0)
                elapsed = time.perf_counter() - start
                result = torch.stack(outputs).view(torch.int16)
                if ref is None:
                    ref = result
                if not torch.equal(result, ref):
                    raise SystemExit("不同输入的重放结果未通过逐位检查")
                print(json.dumps(dict(turn=turn, tokens=shape[0], graph=enabled,
                                      used=enc.replay.uses if enc.replay else 0, bitwise_equal=True,
                                      seconds=round(elapsed, 4), steady_ms=round(1000 * median(times[4:]), 3),
                                      allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                                      reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2))), flush=True)
                enc.replay = None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="本地 W4A8 文本编码器对比。请用空闲设备。")
    parser.add_argument("root", type=Path, help="包含 tokenizer 和 text_encoder 的 MOSS 目录")
    parser.add_argument("weight", type=Path, help="单文件 W4A8 Qwen3.5 权重")
    parser.add_argument("--check-all", action="store_true", help="逐矩阵核对所有 BF16 位")
    parser.add_argument("--compact", action="store_true", help="使用极低显存的分块传输")
    parser.add_argument("--compare-staging", action="store_true", help="保持融合解码，单独比较中转与普通换入")
    parser.add_argument("--compare-graph", action="store_true", help="比较 24 条不同的同长度文本，含捕获与核对")
    parser.add_argument("--runs", type=int, default=3, help="每组计时次数，不含首次预热")
    args = parser.parse_args()
    if args.compare_staging and not args.compact:
        parser.error("比较中转需要同时指定 --compact")
    if args.compare_graph and args.compact:
        parser.error("极低显存模式不捕获 CUDA 图")
    if args.runs < 1:
        parser.error("计时次数必须为正整数")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("需要支持 BF16 的 CUDA 设备")
    torch.set_num_threads(2)
    device = torch.device("cuda", torch.cuda.current_device())
    parts, paths = inputs(args.root.resolve(), args.weight.resolve())
    before = [file_stamp(p.stat()) for p in paths]
    cfg = dict(runtime=dict(device="cuda", text_reserve_gib=2, low_vram=args.compact,
                            compute_mode="fast_bf16", kernel_mode="auto"), data={"max_tokens": 512})

    def report(name, **kw):
        if name in ("text_encoder", "w4a8_decode", "text_graph", "warning"):
            print(json.dumps(dict(event=name, **kw), ensure_ascii=False), flush=True)

    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__, compact=args.compact,
                          formats=parts["text_encoder"].get("text_projection_formats"))), flush=True)
    enc = Captions(parts, cfg, device, report)
    enc._load()
    switch = decoder_switch(enc.model, device, args.check_all, args.compare_staging)
    if args.compare_graph:
        graph_trials(enc, device, args.runs, report)
    else:
        for prompt in _PROMPTS:
            compare(enc, [dict(text=prompt, prompt=prompt, caption="test", image="test")], switch, args.runs)
    switch(True)
    if before != [file_stamp(p.stat()) for p in paths]:
        raise SystemExit("测试期间底模文件发生变化，结果无效")


if __name__ == "__main__":
    main()
