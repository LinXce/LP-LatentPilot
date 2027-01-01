"""Local service lifecycle and Windows executable companion. Only stdlib and core file helpers."""

import argparse
import http.client
import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from lp_trainer.files import UserError, exclusive_lock, lock_held, plain_path
from lp_trainer.pins import using_runtime

from .instance import descriptor
from .paths import canvas_english, check_ready, default_home

START_TIMEOUT = 30


def directory(text):
    if not text.strip() or '"' in text or not Path(text).is_absolute():
        raise argparse.ArgumentTypeError("请指定完整的本机目录")
    path = Path(os.path.abspath(text))
    if path == path.parent:
        raise argparse.ArgumentTypeError("请选择单独的目录，不能使用磁盘根目录")
    return path


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="LP-LatentPilot.exe", allow_abbrev=False,
        epilog="单独使用 --setup 打开安装向导，或使用 --diagnose 查看环境摘要。")
    parser.add_argument("canvas", type=directory, help=argparse.SUPPRESS)
    parser.add_argument("--home", type=directory, help="服务数据目录")
    parser.add_argument("--port", type=int, default=7357, help="本机端口，默认 7357")
    parser.add_argument("--desktop", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--monitor", action="store_true", help="仅打开原生轻量监视窗口")
    parser.add_argument("--gpu-ui", action="store_true", help="允许画布硬件加速，不影响训练设备")
    parser.add_argument("--no-open", action="store_true", help="仅启动或确认本机服务，不打开窗口")
    parser.add_argument("--no-picker", action="store_true", help="禁用系统目录选择器")
    args = parser.parse_args(argv)
    if args.home is None:
        args.home = default_home()
    if not 1 <= args.port <= 65535:
        raise UserError("端口必须在 1 到 65535 之间")
    return args


@contextmanager
def one_launcher(home):
    # Serialize double clicks even before the service has acquired its own lock.
    until = time.monotonic() + START_TIMEOUT
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(exclusive_lock(home / "launcher.lock"))
                break
            except UserError:
                if time.monotonic() >= until:
                    raise
                time.sleep(0.1)
        yield


def ready(args, previous=None):
    if not lock_held(args.home / "service.lock"):
        return False
    record = descriptor(args.home)
    if not record or record == previous:
        return False
    if (
        record.get("port") != args.port
        or not isinstance(record.get("canvas"), str)
        or not isinstance(record.get("python"), str)
        or Path(record["canvas"]) != args.canvas
        or Path(record["python"]) != Path(os.path.abspath(sys.executable))
    ):
        raise UserError("该服务目录已由其他端口、画布或引擎使用。请回到原服务，或指定另一组目录和端口。")
    if args.no_picker and record.get("picker") is not False:
        raise UserError("已运行的服务允许选择目录，不能用 --no-picker 更改现有服务。")
    instance = record["instance"]
    # No redirects, proxy settings, path, cookie or session secret sent to an unknown listener.
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=0.8)
    try:
        conn.request("GET", "/api/v1/session", headers={"X-LP-Canvas": "1"})
        response = conn.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "application/json":
            raise UserError("该端口未返回 LP-Trainer 本机会话。")
        body = json.loads(response.read(4096))
    except ValueError as exc:
        raise UserError("收到无法识别的本机会话，未打开窗口。") from exc
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()
    if (
        not isinstance(body, dict)
        or body.get("api") != 1
        or body.get("instance") != instance
        or not isinstance(body.get("token"), str)
        or not body["token"]
    ):
        raise UserError("本机端口与服务目录中的实例不匹配。原服务保持运行。")
    if body.get("closing"):
        raise UserError("服务正在正常退出，请等待保存完成。")
    return instance


def spawn(args, log):
    command = [
        sys.executable,
        "-I",
        "-B",
        "-X",
        "utf8",
        "-m",
        "lp_trainer",
        "serve",
        "--canvas",
        str(args.canvas),
        "--home",
        str(args.home),
        "--port",
        str(args.port),
    ]
    if args.no_picker:
        command.append("--no-picker")
    return subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        close_fds=True,
        cwd=args.home,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        start_new_session=os.name != "nt",
    )


def ensure(args):
    check_ready()
    if not (plain_path(args.canvas) / "index.html").is_file():
        raise UserError("缺少 LP-Canvas 的构建文件。请在总项目目录执行 npm --prefix LP-Canvas run build。")
    if args.monitor and (args.no_open or not args.desktop) and not (args.canvas / "monitor.html").is_file():
        raise UserError("请更新画布构建文件，当前版本缺少轻量监视页。")
    home = plain_path(args.home)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with one_launcher(home):
        existing = lock_held(home / "service.lock")
        trace = plain_path(home / ("startup-" + uuid.uuid4().hex + ".log"))
        child = None
        previous = None
        if not existing:
            # A crash can leave a stale record until the new server replaces it.
            previous = descriptor(home)
            with trace.open("xb") as log:
                child = spawn(args, log)
        limit = time.monotonic() + (5 if existing else START_TIMEOUT)
        while time.monotonic() < limit:
            if child and child.poll() is not None:
                with trace.open("rb") as log:
                    log.seek(max(0, trace.stat().st_size - 1000))
                    detail = log.read().decode("utf8", "replace").strip()
                raise UserError(f"服务启动失败，请检查端口 {args.port} 和服务依赖。\n{detail}\n日志 {trace}")
            if instance := ready(args, previous):
                return f"http://127.0.0.1:{args.port}/", existing, instance
            time.sleep(0.1)
        if existing:
            raise UserError("该服务目录已被使用，无法核对服务身份。请使用原服务地址，已有任务不受影响。")
        raise UserError(f"服务尚未就绪，未尝试停止。请检查日志 {trace}")


def launch(args):
    url, existing, instance = ensure(args)
    if args.desktop and not args.no_open:
        # Only the launcher consumes this private pipe. No session secret, free-form
        # navigation target, model paths or training data cross the boundary.
        return json.dumps(
            {
                "desktop": 1,
                "port": args.port,
                "instance": instance,
                "monitor": args.monitor,
                "gpu_ui": args.gpu_ui,
                "no_picker": args.no_picker,
                **({"english": True} if canvas_english(args.canvas) else {}),
                "profile": str(plain_path(args.home / "desktop-webview")),
            },
            ensure_ascii=False,
        )
    if args.monitor:
        url += "monitor.html"
    return ("已连接" if existing else "已启动") + " LP Canvas  " + url


if __name__ == "__main__":
    try:
        with using_runtime():
            print(launch(arguments(sys.argv[1:])))
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
