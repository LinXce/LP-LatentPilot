"""Linux entry point. Bind all lifecycle requests to the verified local instance."""

import http.client
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from provision import language
from provision.language import Text, show
from lp_service import launcher
from lp_trainer.files import UserError, atomic_file, lock_held, plain_path
from lp_trainer.pins import using_runtime

NAME = "LP-LatentPilot"
MARKER = "X-LatentPilot-Launcher=1"


def shortcut(root):
    data = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share")
    if not data.is_absolute():
        raise UserError("XDG_DATA_HOME 需为绝对路径")
    applications = plain_path(data / "applications")
    applications.mkdir(parents=True, exist_ok=True)
    dest = plain_path(applications / "lp-latentpilot.desktop")
    if dest.exists() and MARKER not in dest.read_text(encoding="utf8").splitlines():
        raise UserError(f"已存在其他快捷方式，已保留原文件 {dest}")
    if any(ord(c) < 32 for c in str(root)):
        raise UserError("请从不含控制字符的目录创建快捷方式")
    program = str(root / NAME).replace("%", "%%")
    for char in ('\\', '"', '$', chr(96)):
        program = program.replace(char, "\\" + char)
    program = program.replace("\\", "\\\\")
    icon = str(root / "LP-Canvas/dist/mark.svg").replace("\\", "\\\\")
    text = (f"[Desktop Entry]\nType=Application\nName={NAME}\nComment=LoRA training workflows\n"
            "Comment[zh_CN]=LoRA 训练工作流\n"
            f'Exec="{program}"\nIcon={icon}\nTerminal=false\nCategories=Graphics;\n{MARKER}\n')
    with atomic_file(dest) as tmp:
        tmp.write_text(text, encoding="utf8")
    print(show(Text("已创建应用菜单快捷方式  {0}", dest)))


def stop_idle(args, instance):
    # A shutdown request with an empty expected set cannot stop or cancel a training job.
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=5)
    try:
        conn.request("GET", "/api/v1/session", headers={"X-LP-Canvas": "1"})
        response = conn.getresponse()
        info = json.loads(response.read(4096))
        if (response.status != 200 or info.get("api") != 1 or info.get("instance") != instance
                or not info.get("token") or info.get("closing")):
            raise UserError("服务实例已变化，取消关闭")
        conn.request("POST", "/api/v1/service/shutdown", json.dumps({"confirm": True, "ids": [], "queued": 0}),
                     {"X-LP-Session": info["token"], "Content-Type": "application/json"})
        result = conn.getresponse()
        result.read(4096)
        if result.status != 202:
            raise UserError("服务暂时无法关闭。请检查训练队列，以及正在进行的量化、测速或生图采样。")
    finally:
        conn.close()
    for _ in range(100):
        if not lock_held(args.home / "service.lock"):
            print(show("服务已停止"))
            return
        time.sleep(0.1)
    raise UserError("已请求正常关闭，服务仍在退出。请稍后通过 --status 检查。")


def open_canvas(url, args):
    if args.no_open or not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return
    if not args.browser and os.geteuid() != 0:
        for name in ("chromium", "chromium-browser", "google-chrome-stable", "google-chrome"):
            if program := shutil.which(name):
                profile = plain_path(args.home / "desktop-chromium")
                profile.mkdir(mode=0o700, exist_ok=True)
                command = [program, "--no-first-run", "--no-default-browser-check", "--disable-background-mode",
                           "--user-data-dir=" + str(profile), "--app=" + url]
                if not args.gpu_ui:
                    command.append("--disable-gpu")
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, start_new_session=True)
                try:
                    if not child.wait(timeout=0.8):
                        return
                except subprocess.TimeoutExpired:
                    return
                break
    opener = shutil.which("xdg-open")
    if opener:
        subprocess.Popen([opener, url], start_new_session=True)
    else:
        print(show("请使用支持现代网页的浏览器打开上述本机地址。"))


def main(argv):
    cli = language.parser(argv, prog=NAME, project=ROOT)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true", help=show("核对本机服务"))
    action.add_argument("--stop", action="store_true", help=show("关闭空闲的本机服务"))
    action.add_argument("--diagnose", action="store_true", help=show("检查 CUDA 和已安装依赖"))
    action.add_argument("--shortcut", action="store_true", help=show("创建或修复当前用户的应用菜单入口"))
    action.add_argument("--serve", action="store_true", help=show("前台运行，支持 --models、--data 等目录授权"))
    cli.add_argument("--port", type=int, default=7357)
    cli.add_argument("--home", type=launcher.directory)
    cli.add_argument("--no-picker", action="store_true", help=show("禁用本机目录选择"))
    cli.add_argument("--no-open", action="store_true", help=show("只启动后台服务"))
    cli.add_argument("--monitor", action="store_true", help=show("打开轻量监视页"))
    cli.add_argument("--browser", action="store_true", help=show("用默认浏览器打开"))
    cli.add_argument("--gpu-ui", action="store_true", help=show("允许独立画布窗口使用 GPU"))
    roles = ("models", "data", "output", "cache", "imports", "restore")
    for role in roles:
        cli.add_argument("--" + role, action="append", default=[], metavar="DIR")
    args = cli.parse_args(argv)
    if not 1 <= args.port <= 65535:
        cli.error(show("端口必须在 1 到 65535 之间"))
    if args.shortcut:
        shortcut(ROOT)
        return 0
    if args.diagnose:
        from lp_service.environment import report

        health = report(cuda=True)
        print(json.dumps(health, ensure_ascii=False, indent=2))
        lock = health["lock"]
        return int(not health["ok"] or not lock or bool(lock["differences"]) or bool(lock["lock_changed"]))
    args.canvas = ROOT / "LP-Canvas/dist"
    args.desktop = False
    args.home = args.home or launcher.default_home()
    grants = any(getattr(args, role) for role in roles)
    if any(not path.strip() for role in roles for path in getattr(args, role)):
        cli.error(show("授权目录不能为空"))
    if grants and not args.serve:
        cli.error(show("目录授权需要与 --serve 一起使用"))
    if args.serve:
        from lp_service.options import serve

        args.dev_port = None
        args.open = False
        for role in roles:
            setattr(args, role, list(map(Path, getattr(args, role))))
        print(show(Text("前台运行  http://127.0.0.1:{0}/", args.port)), flush=True)
        return serve(args)
    if args.status or args.stop:
        instance = launcher.ready(args)
        if not instance:
            if lock_held(args.home / "service.lock"):
                raise UserError("无法核对服务身份，请检查端口和服务启动日志")
            print(show("服务未运行"))
            return 0 if args.stop else 3
        if args.stop:
            stop_idle(args, instance)
        else:
            print(show(Text("服务运行中  http://127.0.0.1:{0}/", args.port)))
        return 0
    url, existing, _ = launcher.ensure(args)
    if args.monitor:
        url += "monitor.html"
    print(show("已连接" if existing else "已启动") + f"  {url}")
    command = [str(ROOT / NAME), "--stop", "--port", str(args.port), "--home", str(args.home)]
    print(show(Text("关闭画布后，空闲时可停止服务  {0}", shlex.join(command))), flush=True)
    open_canvas(url, args)
    return 0


if __name__ == "__main__":
    try:
        with using_runtime():
            sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, http.client.HTTPException) as exc:
        sys.exit(show(language.diagnostic(exc)))
