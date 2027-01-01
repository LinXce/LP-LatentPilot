"""Public command line and process isolation. Static checks never import torch."""

import argparse
import json
import os
import signal
import subprocess
import sys
import traceback
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

from . import __version__
from .control import STAGES, ManagedStop, StageRequest, request_stop
from .files import UserError
from .runtime import configure, event, offline
from .stages import acknowledge_stage, verify_stage


def _selection_flags(cmd):
    cmd.add_argument("--base-model", help="底模组件 ID，使用 components 查看列表")
    cmd.add_argument("--adapter", help="微调算法 ID，须与所选底模兼容")


def add_serve(sub):
    def local_dir(raw):
        if not raw.strip() or "\0" in raw:
            raise argparse.ArgumentTypeError("本地目录不能为空")
        return Path(raw)

    serve = sub.add_parser("serve", help="启动独立本地训练服务")
    serve.add_argument("--home", type=local_dir)
    serve.add_argument("--canvas", type=local_dir, help="已构建的 LP-Canvas dist 目录")
    serve.add_argument("--port", type=int, default=7357)
    serve.add_argument("--no-picker", action="store_true", help="禁用本机目录授权对话框")
    serve.add_argument("--open", action="store_true", help="服务启动后打开本机浏览器")
    serve.add_argument("--dev-port", type=int, help="信任一个本机开发代理端口")
    for role in ("models", "data", "cache", "output", "imports", "restore"):
        serve.add_argument("--" + role, action="append", type=local_dir, default=[], help="登记一个本机目录，可重复")


class _Parser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        opts = super().parse_args(args, namespace)
        # A missing external workspace must not block --home, doctor or recovery.
        if opts.command in ("serve", "agent") and opts.home is None:
            from lp_service.paths import default_home

            try:
                opts.home = default_home()
            except (OSError, ValueError) as exc:
                self.error(str(exc))
        return opts


def parser():
    p = _Parser(prog="lp-trainer", description="LP-Trainer 单卡微调引擎")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--debug", action="store_true", help="失败时显示完整错误栈")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="离线诊断依赖，可选检测 CUDA").add_argument(
        "--cuda", action="store_true", help="导入 PyTorch 并探测当前设备")
    # Engine-only checkouts intentionally omit the optional service package.
    # Their schema, training and recovery commands must stay self-contained.
    if find_spec("lp_service") is not None:
        from lp_service.agent import add_parser

        add_serve(sub)
        add_parser(sub)
    sub.add_parser("components", help="列出底模、微调算法和兼容矩阵")
    schema = sub.add_parser("schema", help="输出底模与微调算法的参数描述")
    _selection_flags(schema)
    sub.add_parser("stop", help="请求当前阶段正常停止").add_argument(
        "--run-dir", type=Path, required=True)
    sub.add_parser("report", help="只读核查任务状态、保存点、导出与预览").add_argument(
        "--run-dir", type=Path, required=True)
    recover = sub.add_parser("export", help="从完整保存点在新目录重新导出权重")
    recover.add_argument("--state", type=Path, required=True)
    recover.add_argument("--output", type=Path, required=True, help="尚未创建的目标目录")
    sub.add_parser("inspect", help="验证完整保存点").add_argument(
        "--state", type=Path, required=True)
    for name, desc in (
        ("dataset", "只读检查数据集和批次，无需模型"), ("verify", "离线完整核验本地模型及分件"),
        ("plan", "只读列出本地模型路径、缺件与下载大小"), ("fetch", "仅补齐并校验训练模型"),
        ("check", "只读校验本地文件与配置"), ("prepare", "分配独占目录并记录输入"),
        ("run", "自动运行图像编码、文本编码和训练"),
        ("cache-latents", "生成图像缓存"), ("cache-text", "生成文本缓存"),
        ("train", "从已验证缓存训练并导出"),
    ):
        cmd = sub.add_parser(name, help=desc)
        cmd.add_argument("--config", type=Path, required=True)
        _selection_flags(cmd)
        if name in ("check", "plan", "fetch", "verify", "dataset"):
            continue
        cmd.add_argument("--run-id", required=name in STAGES)
        cmd.add_argument("--control-dir", type=Path)
        if name == "prepare" or name in STAGES:
            cmd.add_argument("--managed", action="store_true",
                             help="接收管理器预留的空输出目录，阶段成功后在控制目录写校验记录")
        if name in STAGES:
            cmd.add_argument("--run-dir", type=Path)
        if name == "cache-latents":
            cmd.add_argument("--resume-sha256", help="核对管理器提交时保存的恢复来源摘要")
        if name in STAGES[:2]:
            cmd.add_argument("--refresh", action="store_true",
                             help="首次训练前显式重新扫描输入，未变化的缓存继续复用")
    return p


def check(cfg):
    from .data.report import summarize
    from .validation import preflight

    out = cfg["output"]["directory"]
    if out and os.path.lexists(out):
        raise UserError(f"输出目录已存在 {out}")
    checked = preflight(cfg, token_report=True, emit=lambda kind, **kw: event("check", kind, **kw))
    event("check", "checked", **checked.selection.ids,
          items=len(checked.samples), **asdict(checked.plan),
          buckets=sorted({tuple(s["bucket"]) for s in checked.samples}),
          target_layers=checked.target_count, estimates=checked.estimates,
          dataset=summarize(checked.samples, cfg["data"]), token_stats=checked.token_stats)


def sequence(run, path, debug):
    """The parent owns no torch objects. Each stage exits before the next loads."""
    with run.coordinate() as session:
        return _workers(run, path, debug, session)


def _workers(run, path, debug, session):
    previous = {}
    stopping = False

    def interrupt(*_):
        nonlocal stopping
        stopping = True

    try:
        for sig in (signal.SIGINT, getattr(signal, "SIGBREAK", None)):
            if sig is not None:
                previous[sig] = signal.signal(sig, interrupt)
        for name in STAGES:
            if stopping or run.stopping():
                run.emit("stopped", stage=name, saved=False)
                return 130
            # -P excludes the caller's working directory. Pin the exact package
            # containing this coordinator, including editable source installs.
            cmd = [sys.executable, "-P", "-u", "-m", "lp_trainer"]
            if debug:
                cmd.append("--debug")
            cmd.extend([name, "--config", str(path.resolve()), "--base-model", run.component.id,
                        "--adapter", run.adapter.id, "--run-dir", str(run.directory),
                        "--run-id", run.run_id, "--control-dir", str(run.control)])
            env = os.environ.copy()
            env["LP_TRAINER_SEQUENCE"] = session
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            # With CREATE_NO_WINDOW, relying on the implicit console handles can
            # drop every stage event when the parent itself runs through a pipe.
            with subprocess.Popen(cmd, env=env, shell=False, stdin=subprocess.DEVNULL,
                                  stdout=sys.stdout, stderr=sys.stderr,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
                delivered = False
                while True:
                    if stopping and not delivered:
                        try:
                            request_stop(run.directory)
                            delivered = True
                        except FileNotFoundError:
                            pass
                    try:
                        code = child.wait(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            if code:
                if code != 130:
                    run.emit("worker_exit", stage=name, exit_code=code)
                return code
            try:
                verify_stage(run, name)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                run.emit("error", stage=name, message=str(exc), error_type=type(exc).__name__)
                return 2
        return 0
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def execute(args, *, stage_ready=None):
    if args.command == "agent":
        from lp_service.agent.cli import run

        return run(args)
    if args.command == "serve":
        from lp_service.options import serve
        return serve(args)

    if args.command == "doctor":
        from .doctor import diagnose

        report = diagnose(cuda=args.cuda)
        event("doctor", "environment", **report)
        return 0 if report["ok"] else 2
    if args.command == "stop":
        request_stop(args.run_dir)
        return 0

    from . import config
    from .components import registry

    if args.command in ("components", "schema"):
        info = (registry.REGISTRY.catalog() if args.command == "components"
                else config.schema(args.base_model, args.adapter))
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    if args.command == "report":
        from .report import summarize_run

        record = summarize_run(args.run_dir)
        event(record.pop("run_id"), "run_report", **record)
        return 2 if record["issues"] else 0
    if args.command == "export":
        from .recovery import recover_exports

        offline()
        record = recover_exports(args.state, args.output)
        event(record.pop("run_id"), "export_recovered", directory=str(args.output.absolute()), **record)
        return 0
    if args.command == "inspect":
        from .artifacts import inspect_only
        from .checkpoint import inspect_state
        from .identity import inspect_components

        state = inspect_state(args.state)
        event(state["run_id"], "verified", step=state["step"], epoch=state["epoch"],
              offset=state["offset"], state_version=state["state_version"],
              execution=state["identity"].get("execution"),
              inspect_only=inspect_only(state),
              **inspect_components(state["identity"]))
        return 0

    cfg = config.load(args.config, models_only=args.command in ("plan", "fetch", "verify"),
                      data_only=args.command == "dataset",
                      base_model=args.base_model, adapter=args.adapter)
    if args.command == "dataset":
        from .data.report import summarize
        from .data.samples import scan
        from .plan import training_plan, uses_tokens

        selection = registry.REGISTRY.resolve(cfg)
        samples = scan(cfg["data"], stride=selection.model.stride)
        event("dataset", "dataset_checked", **selection.ids, items=len(samples),
              **({"plan_pending": "请用 check 读取本地分词器，计算精确批次"}
                 if uses_tokens(cfg["training"]) else asdict(training_plan(cfg["training"], samples))),
              dataset=summarize(samples, cfg["data"]))
        return 0
    if args.command in ("plan", "fetch", "verify"):
        selection = registry.REGISTRY.resolve(cfg)
        component = selection.model
        plan = component.plan(cfg["model"])
        if args.command == "plan":
            event("plan", "model_plan", **selection.ids, **plan.summary())
        else:
            parts = component.resolve(cfg["model"], full=True, acquire=args.command == "fetch", plan=plan,
                                      emit=lambda kind, **kw: event(args.command, kind, **kw))
            event(args.command, "models_ready", **selection.ids,
                  components={k: p["digest"] for k, p in parts.items()})
        return 0
    if args.command == "check":
        check(cfg)
        return 0
    from .run import prepare, reopen

    if args.command in ("prepare", "run"):
        run = prepare(cfg, run_id=args.run_id, managed=getattr(args, "managed", False),
                      control=args.control_dir)
        args.run_id = run.run_id
        return sequence(run, args.config, args.debug) if args.command == "run" else 0

    directory = args.run_dir or cfg["output"]["directory"]
    if not directory:
        raise UserError("分阶段启动需要 --run-dir 或 output.directory")
    directory = Path(directory)
    token = os.environ.pop("LP_STAGE_TOKEN", "") if args.managed else ""
    request = None
    if token:
        request = StageRequest(directory, args.run_id, args.command, args.control_dir, token)
        request.check()
    if args.command == "cache-latents" and args.managed and (directory / "resolved.json").exists():
        raise UserError("管理器已分配的输出目录含有历史任务，拒绝复用")
    if args.command == "cache-latents" and not (directory / "resolved.json").exists():
        if not cfg["output"]["directory"] or Path(cfg["output"]["directory"]) != directory.absolute():
            raise UserError("请先运行 prepare 分配目录")
        run = prepare(cfg, run_id=args.run_id, managed=args.managed, control=args.control_dir,
                      stage_request=request, resume_sha256=args.resume_sha256)
    else:
        run = reopen(cfg, directory, args.run_id, args.control_dir,
                     refresh=getattr(args, "refresh", False))
    offline()
    run.stage_request = request
    sequence_id = None if args.managed else os.environ.get("LP_TRAINER_SEQUENCE")
    with run.stage(args.command, sequence_id=sequence_id):
        # The host can attach its own documents only after we have exclusively
        # claimed the directory and checked the run identity, before any work.
        if stage_ready is not None:
            stage_ready(run)
        if run.stopping():
            run.emit("stopped", stage=args.command, saved=False)
            return 130
        if args.command == "train":
            from .core import train
            status = train(run)
        else:
            from .cache import encode
            status = encode(run, args.command.removeprefix("cache-"))
        if status == 0 and args.managed:
            acknowledge_stage(run, args.command)
        return status


def main(argv=None, *, stage_ready=None):
    from .pins import using_runtime

    configure()
    args = parser().parse_args(argv)
    try:
        with using_runtime():
            return execute(args, stage_ready=stage_ready)
    except (KeyboardInterrupt, ManagedStop):
        event(getattr(args, "run_id", None) or "cli", "stopped", saved=False)
        return 130
    except Exception as exc:
        event(getattr(args, "run_id", None) or "cli", "error", stage=args.command,
              message=str(exc), error_type=type(exc).__name__)
        if args.debug:
            traceback.print_exc()
        return 2
