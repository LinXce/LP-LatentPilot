"""Separate experiment entry point. The normal CLI, GUI and registry never import this."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
TRAINER = HERE.parents[2]
sys.path.insert(0, str(TRAINER/"src"))

from lp_trainer.files import exclusive_lock, plain_path, read_json, sha256
from lp_trainer.pins import using_runtime
from lp_trainer.runtime import offline
from lp_service.processes import locks

from design import ARMS, create


def gpu_available(min_free):
    # A just-exited CUDA worker can still be counted in the last sampling window.
    for attempt in range(5):
        if attempt:
            time.sleep(1.5)
        status = subprocess.check_output(["nvidia-smi", "--id=0",
            "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        free, load = (float(v.strip()) for v in status.strip().split(","))
        if load <= 35 and free >= min_free:
            return
    raise ValueError(f"显卡正忙或空闲显存低于设置值。当前空闲 {free:.0f} MiB，负载 {load:.0f}%，保留已完成结果。")


def worker(root, arm, digest):
    file = plain_path(root/"experiment.json")
    if sha256(file) != digest:
        raise ValueError("实验计划已经改变")
    spec = read_json(file)
    device = spec["config"]["runtime"]["device"]
    with exclusive_lock(locks(device)[1]):
        if arm == "measure":
            from measure import evaluate
            evaluate(root, spec)
        else:
            from worker import train_arm
            train_arm(root, spec, arm)


def execute(root, spec, min_free):
    from lp_trainer.control import request_stop

    device = spec["config"]["runtime"]["device"]
    digest = sha256(root/"experiment.json")
    with exclusive_lock(locks(device)[0]):
        for arm in [*spec["design"]["arms"], "measure"]:
            if device == "cuda":
                gpu_available(min_free)
            path = root/(arm+".log")
            print(f"阶段 {arm}，日志 {path}", flush=True)
            args = [sys.executable, "-B", "-u", "-X", "utf8", str(HERE), "_worker", str(root), arm, digest]
            with path.open("x", encoding="utf-8") as output, subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    cwd=root, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                stopping = False
                last = 0
                while proc.poll() is None:
                    try:
                        if stopping:
                            if arm != "measure" and (root/arm/"active.json").exists():
                                try:
                                    request_stop(root/arm)
                                except (ValueError, OSError):
                                    pass
                        log = root/arm/"events.jsonl"
                        if log.is_file():
                            with log.open("rb") as f:
                                f.seek(max(0, log.stat().st_size - 8192))
                                tail = f.read().splitlines()
                            for line in reversed(tail):
                                if line.startswith(b"{") and b'"event":"progress"' in line and line.endswith(b"}"):
                                    event = json.loads(line)
                                    if event["step"] != last:
                                        last = event["step"]
                                        print(f"  {arm} {last}/{event['total_steps']}  loss {event['loss']:.6f}", flush=True)
                                    break
                        time.sleep(.5)
                    except KeyboardInterrupt:
                        stopping = True
                        print("已请求安全停止，后续组不会启动。", flush=True)
                if stopping or proc.returncode == 130:
                    return 130
                if proc.returncode:
                    print(path.read_text("utf-8", errors="replace")[-1500:], file=sys.stderr)
                    return 2
    print("对照完成", root/"comparison.json", flush=True)
    from report import render
    print("打开结果图表", render(root), flush=True)
    return 0


def main(argv):
    offline()
    if argv[:1] == ["_worker"]:
        _, root, arm, digest = argv
        worker(plain_path(Path(root)), arm, digest)
        return 0
    parser = argparse.ArgumentParser(description="独立 MOSS Base 画风实验。plan 只生成对照表，run 才训练。")
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True, help="新实验的父目录，每次创建独立子目录")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=["A", "B"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--holdout", type=float, default=8/52)
    parser.add_argument("--split-seed", type=int, default=179)
    parser.add_argument("--plan-seed", type=int, default=48163)
    parser.add_argument("--seed", type=int, help="可选，覆盖训练种子")
    parser.add_argument("--short", type=Path, help="图片 SHA-256 到中文短句的 JSON 映射")
    parser.add_argument("--expected-data", help="固定图文、图序与验证划分的指纹")
    parser.add_argument("--reference", type=Path, help="核对来源任务的配置与底模指纹")
    parser.add_argument("--min-free-mib", type=int, default=0)
    args = parser.parse_args(argv)
    if args.min_free_mib < 0:
        parser.error("空闲显存不可为负")
    parent = plain_path(args.parent)
    tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root = parent / f"{args.action}-{'-'.join(args.arms)}-{args.epochs}e-{tag}"
    print("独立实验目录", root, flush=True)
    spec = create(args.config, root, arms=args.arms, epochs=args.epochs,
                  split=args.holdout, seed=args.split_seed, plan_seed=args.plan_seed,
                  short_path=args.short, expected_data=args.expected_data, train_seed=args.seed,
                  reference=args.reference)
    d = spec["design"]
    print(f"每组 {d['images']} 张训练图，{len(d['held_out'])} 张验证图，{d['steps']} 步，"
          f"预热 {d['warmup']} 步。分段累计最大差 {d['max_prefix_gap']}。", flush=True)
    if args.action == "plan":
        print("仅生成方案，未启动训练。", flush=True)
        return 0
    return execute(root, spec, args.min_free_mib)


if __name__ == "__main__":
    try:
        with using_runtime():
            raise SystemExit(main(sys.argv[1:]))
    except (KeyboardInterrupt, InterruptedError):
        raise SystemExit(130)
    except (OSError, ValueError) as error:
        print("实验未完成。", error, file=sys.stderr)
        raise SystemExit(2)
