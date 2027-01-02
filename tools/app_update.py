"""Private desktop protocol. The editor cannot supply a command, a URL or a process ID."""

import argparse
import ctypes
import json
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

from provision import deploy, language, release, switch, updates  # noqa: E402

from lp_trainer.files import UserError, plain_path  # noqa: E402
from lp_trainer.pins import runtime_busy  # noqa: E402


def send(value):
    if "message_en" not in value and (message := value.get("message")):
        translated = language.english(language.diagnostic(message))
        if translated != message:
            value["message_en"] = translated[:500]
    print(json.dumps(value, ensure_ascii=False, separators=(",", ":")), flush=True)


def wait_for_exit(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if handle:
        try:
            if kernel.WaitForSingleObject(handle, 30000):
                raise UserError("原窗口尚未退出，未替换程序")
        finally:
            kernel.CloseHandle(handle)
    elif ctypes.get_last_error() != 87:  # Already exited before this interpreter started.
        raise UserError("无法确认原窗口已退出")
    deadline = time.monotonic() + 20
    while runtime_busy(ROOT) and time.monotonic() < deadline:
        time.sleep(0.2)


def announce(error):
    ctypes.windll.user32.MessageBoxW(None, language.show(language.diagnostic(error))[:500],
                                   language.show("LP-LatentPilot · 更新未完成"), 0x30)


def restart(args):
    launcher = [str(ROOT / release.LAUNCHER)]
    if args.profile:
        profile = plain_path(args.profile)
        if profile.name != "desktop-webview" or not profile.is_absolute():
            raise UserError("无法定位原工作区")
        launcher.extend(["--home", str(profile.parent), "--port", str(args.port)])
    if args.gpu_ui:
        launcher.append("--gpu-ui")
    if args.no_picker:
        launcher.append("--no-picker")
    try:
        wait_for_exit(args.parent)
        if args.action == "recover":
            deploy.restore(ROOT)
        else:
            updates.run(ROOT, "apply", token=args.token)
    except Exception as exc:
        announce(exc)
    if not (ROOT / switch.PENDING).exists():
        subprocess.Popen(launcher, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("status", "local", "github", "download", "stage", "verify", "apply", "recover"))
    parser.add_argument("--file", type=Path)
    parser.add_argument("--token", default="")
    parser.add_argument("--parent", type=int)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--port", type=int, default=7357)
    parser.add_argument("--gpu-ui", action="store_true")
    parser.add_argument("--no-picker", action="store_true")
    parser.add_argument("--lang", choices=language.LANGUAGES)
    args = parser.parse_args()
    if args.action in ("apply", "recover"):
        language.select(args.lang or language.default(ROOT))
        if not args.parent or args.parent < 1:
            raise UserError("缺少桌面更新进程标识")
        restart(args)
        return
    try:
        result = updates.run(ROOT, args.action, token=args.token, selected=args.file,
                             notify=lambda text: send({"state": "progress", "message": text}))
    except Exception as exc:
        message = language.diagnostic(exc)
        send({"state": "error", "message": str(message)[:400] or "请检查版本清单或网络连接",
              "message_en": language.english(message)[:500] or "Check the version manifest and network connection."})
        return 1
    send(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
