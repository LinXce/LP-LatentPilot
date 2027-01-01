"""The small Install.exe's destination screen, followed by the existing environment wizard."""

import argparse
import json
import subprocess
import sys
import tkinter as tk
from pathlib import Path

from lp_trainer.files import UserError, plain_path

from . import deploy, language, release, switch
from .language import Text, diagnostic, show
from .window import BLUE, GOOD, MUTED, PAPER, Window, caption, folder, line, panel


class Destination(Window):
    def __init__(self, root, source, home):
        super().__init__(root, steps=("安装位置", "确认"))
        self.source = source
        self.info = release.read(source)
        self.path = tk.StringVar(root, str(home))
        self.official = tk.BooleanVar(root, False)
        self.next_setup = None
        self.choose()

    def choose(self):
        self.show(0, "安装 LP-LatentPilot", release.describe(self.info))
        folder(self.body, "安装目录", self.path)
        line(self.body, "选择可写的空目录，或选中已有的安装目录进行升级。建议预留 12 GiB 空间。", color=MUTED)
        details = panel(self.body)
        line(details, "首次安装", bold=True)
        line(details, "内含独立 Python 和训练画布。训练依赖可联网获取，也可以使用已有的完整离线 ZIP。")
        line(details, "从旧版升级", bold=True)
        line(details, "保留工作流、模型和训练记录。安装完成后可在「设置 → 软件更新」中使用更新包。")
        self.back("取消", self.close)
        self.next("检查目录", self.review)

    def review(self):
        try:
            target = deploy.location(self.path.get())
            interrupted = plain_path(target / switch.PENDING).exists()
            current = None if interrupted else deploy.inspect(target)
            newer = current and release.compare(current, self.info)
        except (OSError, ValueError) as exc:
            self.warn(exc)
            return
        self.show(1, "确认安装位置", Text("{0}", target))
        details = panel(self.body)
        self.back("更换目录", self.choose)
        if interrupted:
            line(details, "上一次更新未完成。先还原原程序，再重新检查目录。", bold=True)
            self.next("恢复原程序", lambda: self.work("恢复程序", lambda _: deploy.restore(target),
                                                      lambda _: self.review(), self.choose))
            return
        if current:
            line(details, Text("已安装    {0}", release.describe(current)))
        line(details, Text("安装包    {0}", release.describe(self.info)), bold=True, color=BLUE)
        if current and not newer and (target / release.KIT).is_dir():
            line(self.body, "现有版本与安装包一致。可继续配置或修复运行环境。")
            self.next("打开安装向导", lambda: self.continue_setup(target))
            return
        changed = bool(current and current["lock"] != self.info["lock"])
        if not current:
            line(self.body, "本步只安装程序。下一步选择训练依赖的安装方式和工作区位置。")
        elif changed:
            line(self.body, "需要联网准备新版训练依赖，默认优先使用镜像。原程序和环境将先备份。")
            caption(tk.Checkbutton(self.body, variable=self.official, bg=PAPER),
                    "仅使用官方源").pack(anchor="w")
        else:
            line(self.body, "保留现有训练环境。请先退出桌面和本机服务。", color=GOOD)
        label = ("联网升级" if changed else "恢复安装组件" if current and not newer
                 else "更新程序" if current else "安装并继续")

        def done(result):
            if (result.get("installed") or (target / "local/setup-pending").exists()
                    or not (target / "local/runtime/python.exe").is_file()):
                self.continue_setup(target)
                return
            self.show(1, "程序已更新", release.describe(self.info))
            line(panel(self.body), Text("{0}", target), color=BLUE)
            self.back("关闭", self.close)
            self.next("打开训练器", lambda: self.launch(target))

        def apply():
            mirrors = not self.official.get()
            self.work(label, lambda notify: deploy.from_installer(
                self.source, target, notify, online=changed, use_mirrors=mirrors), done, self.choose,
                pause_downloads=changed)

        self.next(label, apply)

    def continue_setup(self, target):
        self.next_setup = target
        self.close()

    def launch(self, target):
        subprocess.Popen([target / release.LAUNCHER], cwd=target, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=subprocess.CREATE_NO_WINDOW)
        self.close()


def start(source, argv):
    parser = language.parser(argv, prog="LP-LatentPilot-Install.exe")
    # The .NET host supplies its own location. It is not a CLI argument for users.
    parser.add_argument("installer", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--deploy", type=Path, help=show("安装程序到空目录，或升级已有的安装目录"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--online", action="store_true", help=show("确认联网安装固定训练依赖"))
    mode.add_argument("--offline-zip", type=Path, help=show("复用旧版完整离线 ZIP 中的训练依赖"))
    mode.add_argument("--recover", action="store_true", help=show("还原被中断的更新"))
    parser.add_argument("--official", action="store_true", help=show("仅使用官方源"))
    args = parser.parse_args(argv)
    if args.official and not args.online:
        parser.error(show("--official 需要 --online"))
    if args.deploy:
        if args.recover:
            result = {"restored": deploy.restore(args.deploy)}
        else:
            result = deploy.from_installer(source, args.deploy, lambda msg: print(
                show(diagnostic(msg)), file=sys.stderr, flush=True),
                online=args.online, archive=args.offline_zip, use_mirrors=not args.official)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.recover or args.online or args.offline_zip:
        raise UserError("请同时指定 --deploy 安装目录")
    location = args.installer.parent
    if not (location / release.MANIFEST).is_file():
        location = location / release.PRODUCT
    root = tk.Tk()
    screen = Destination(root, source, location)
    root.mainloop()
    if screen.next_setup:
        from .wizard import run

        return run(screen.next_setup)
    return 0
