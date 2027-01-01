"""Windows installation UI and CLI. Run with -I -B -X utf8 from a trusted local kit."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

from provision import actions, language  # noqa: E402
from provision.language import diagnostic, show  # noqa: E402
from provision.install import available, install  # noqa: E402

from lp_trainer.files import UserError  # noqa: E402


def arguments(argv):
    p = language.parser(argv, project=ROOT, description="LP-LatentPilot 首次安装与环境修复")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help=show("检查环境，不启动服务"))
    mode.add_argument("--install", "--repair", action="store_true", help=show("新建运行环境并替换已核验的旧安装"))
    mode.add_argument("--storage", metavar="DIR", help=show("选择首次存储位置或找回原工作区"))
    mode.add_argument("--scan", metavar="DIR", help=show("只读扫描所选模型目录"))
    mode.add_argument("--register", metavar="DIR", help=show("将所选模型登记到资源库"))
    p.add_argument("--source", choices=["offline", "local", "online"], help=show("online 表示同意下载固定的训练依赖"))
    p.add_argument("--official", action="store_true", help=show("仅使用官方源"))
    p.add_argument("--qwen", default="", help=show("可选的 Krea 2 文本编码器目录"))
    p.add_argument("--selection", help=show("确认登记的模型编号和扫描 proof 的 JSON 对象"))
    p.add_argument("--files", action="store_true", help=show("逐一校验独立环境文件"))
    p.add_argument("--cuda", action="store_true", help=show("在单独的进程里实际探测 CUDA"))
    p.add_argument("--report", type=Path, help=show("保存只含环境摘要的 JSON，使用绝对路径"))
    args = p.parse_args(argv)
    if args.official and args.source != "online":
        p.error(show("--official 需要 --source online"))
    if args.source and not args.install:
        p.error(show("--source 需要 --install"))
    if (args.report or args.cuda or args.files) and not args.check:
        p.error(show("--report、--cuda 和 --files 仅用于 --check"))
    if args.qwen and not (args.scan or args.register):
        p.error(show("--qwen 仅用于 --scan 或 --register"))
    if bool(args.selection) != (args.register is not None):
        p.error(show("请同时指定 --register 和 --selection"))
    if args.storage is not None and not args.storage.strip():
        p.error(show("存储目录不能为空"))
    return args


def main(argv=None):
    raw = sys.argv[1:] if argv is None else argv
    if raw[:1] == ["--package"]:
        from provision.first import start

        return start(ROOT, raw[1:])
    args = arguments(argv)
    if args.install:
        source = args.source or next((k for k in available(ROOT) if k != "online"), None)
        if not source:
            raise UserError("没有可用的本地依赖，请使用离线整合包或显式指定 --source online")
        result = install(ROOT, source, lambda m: print(show(diagnostic(m)), file=sys.stderr, flush=True),
                         use_mirrors=not args.official)
        if (ROOT / "suite.json").is_file() and args.lang:
            language.remember(ROOT)
    elif args.storage:
        actions.storage(ROOT, args.storage)
        result = {"storage": "custom"}
    elif args.scan is not None or args.register is not None:
        selected = json.loads(args.selection) if args.selection else None
        if args.register is not None and not isinstance(selected, dict):
            raise UserError("请提供需要登记的底模与扫描标识")
        folder = args.scan if args.scan is not None else args.register
        if not folder.strip():
            raise UserError("请先指定本地模型目录")
        result = actions.models(ROOT, folder, args.qwen, selected)
    elif args.check:
        result = actions.audit(ROOT, files=args.files, cuda=args.cuda)
        if args.report:
            actions.export_report(args.report, result)
    else:
        from provision.wizard import run

        return run(ROOT)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.check and (result["state"] != "ready" or result["storage"] == "missing" or not result["canvas"]):
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.TimeoutExpired) as exc:
        print(show(language.Text("设置失败。{0}", diagnostic(exc))), file=sys.stderr)
        sys.exit(1)
