"""Exercise the small installer, local update UI, training guard and process handoff on a private desktop."""

import argparse
import ctypes as c
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check import ROOT, endpoint
from check_close import control
from check_desktop import Desktop, Process, enumerate_window, kernel, send, text, user, wait
from check_setup import cli
from check_tray import finish_jobs, prepare, submit


def picker(desk, process, update):
    dlg = wait(lambda: next((h for h in desk.windows(process.pid) if text(h, classname=True) == "#32770"
                             and user.IsWindowVisible(h) and "程序更新包" in text(h)), None))
    msg = user.SendMessageTimeoutW
    msg.argtypes = [c.c_void_p, c.c_uint, c.c_size_t, c.c_wchar_p, c.c_uint, c.c_uint, c.c_void_p]
    field = wait(lambda: user.GetDlgItem(dlg, 1148) or user.GetDlgItem(dlg, 1152))
    assert msg(field, 0x000C, 0, str(update), 2, 5000, None)
    send(user.GetDlgItem(dlg, 1), 0xF5)
    wait(lambda: not user.IsWindowVisible(dlg))


def disabled(desk, hwnd, name):
    program = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = r"""
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName UIAutomationClient
    Add-Type -AssemblyName UIAutomationTypes
    $handle = [System.IntPtr]::new([long]$env:LP_TEST_HWND)
    $match = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty,$env:LP_TEST_BUTTON)
    $until = [DateTime]::UtcNow.AddSeconds(10)
    do {
        $window = [System.Windows.Automation.AutomationElement]::FromHandle($handle)
        $item = $window.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$match)
        if ($item -and !$item.Current.IsEnabled) {exit 0}
        Start-Sleep -Milliseconds 120
    } while ([DateTime]::UtcNow -lt $until)
    exit 1
    """
    helper = Process(desk.name, ["-NoProfile", "-NonInteractive", "-Command", script], desk.home,
                     dict(os.environ, LP_TEST_HWND=str(hwnd), LP_TEST_BUTTON=name), executable=program)
    try:
        assert helper.wait(18) == 0, "Update continued with a pending training job"
    finally:
        kernel.CloseHandle(helper.handle)


def editor(desk):
    found = []

    @enumerate_window
    def collect(hwnd, _):
        if user.IsWindowVisible(hwnd) and text(hwnd, classname=True).startswith("LPLatentPilot."):
            if "LP Canvas" in text(hwnd):
                found.append(hwnd)
        return True

    user.EnumDesktopWindows(desk.handle, collect, 0)
    return next(iter(found), None)


def exercise(app, update):
    with zipfile.ZipFile(update) as package:
        expected = json.loads(package.read("suite.json"))
    prior = json.loads((app / "suite.json").read_bytes())
    assert expected["revision"] > prior["revision"] and expected["lock"] == prior["lock"]
    marker = app / "local/runtime/lp-runtime.json"
    unchanged = marker.stat().st_ino, marker.read_bytes()
    sentinel = app / "output" / f"保留记录-{uuid4().hex}.txt"
    sentinel.parent.mkdir(exist_ok=True)
    with sentinel.open("x", encoding="utf-8") as fp:
        fp.write("模型和训练记录")
    desk = Desktop()
    try:
        config = prepare(desk).replace("max_steps = 512", "max_steps = 96")

        def launch():
            process = Process(desk.name, ["--home", desk.home, "--port", str(desk.port), "--no-picker"],
                              app.parent, desk.env, executable=app / "LP-LatentPilot.exe")
            desk.clients.append(process)
            main = desk.window(process)
            wait(lambda: "LP Canvas" in text(main), 30)
            control(desk, process, main, "设置")
            control(desk, process, main, "软件更新")
            return process, main

        process, hwnd = launch()
        control(desk, process, hwnd, "选择更新包")
        picker(desk, process, update)
        for label in ("准备更新", "安装并重启", "稍后再说"):
            control(desk, process, hwnd, label)
        assert (app / "local/updates/ready.json").is_file()
        send(hwnd, 0x10)
        desk.exited(process, 35)
        print("PASS local ZIP selection, verification and defer", flush=True)
        process, hwnd = launch()
        token = desk.prove()

        def api(path, body=None):
            return endpoint(desk.port, path, token, body)

        api("queue", {"paused": True})
        job = submit(api, config)
        disabled(desk, hwnd, "安装并重启")
        assert api("monitor?counts=true")["active"] == 1 and prior == json.loads((app / "suite.json").read_bytes())
        api("queue", {"paused": False})
        wait(lambda: api("monitor?counts=true")["queued"] == 0, 30)
        if api("monitor?counts=true")["active"]:
            disabled(desk, hwnd, "安装并重启")
        wait(lambda: api("monitor?counts=true")["active"] == 0, 180)
        done = api("runs/" + job["id"])
        assert done["status"] == "succeeded" and done["result"]["integrity"] == "verified", done["status"]
        print("PASS queued job prevented restart, CPU training completed without interruption", flush=True)
        control(desk, process, hwnd, "安装并重启")
        control(desk, process, hwnd, "确认重启")
        assert process.wait(50) == 0
        previous, desk.instance = desk.instance, None
        new = wait(lambda: editor(desk), 100)
        desk.prove()
        assert desk.instance != previous and text(new, classname=True) == "LPLatentPilot." + desk.instance
        try:
            assert json.loads((app / "suite.json").read_bytes())["revision"] == expected["revision"]
            assert not (app / "local/update-pending.json").exists()
            assert not (app / "local/updates/ready.json").exists()
            assert (marker.stat().st_ino, marker.read_bytes()) == unchanged
            assert sentinel.read_text(encoding="utf-8") == "模型和训练记录"
            assert endpoint(desk.port, "runs/" + job["id"], desk.prove())["status"] == "succeeded"
            for name, checksum in expected["sha256"].items():
                assert hashlib.sha256((app / name).read_bytes()).hexdigest() == checksum, name
        finally:
            send(new, 0x10)
            wait(lambda: not editor(desk) and not (desk.home / "canvas-instance.json").exists(), 35)
        print("PASS new desktop, same home and port, runtime reused, training history and outputs retained")
    finally:
        finish_jobs(desk)


def check(installer, archive, update):
    work = (ROOT / "local").resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="lp-test-update-") as folder:
        assert Path(folder).resolve().parent == work
        app = Path(folder) / "测试 & 安装"
        result = json.loads(cli(app, installer, "--deploy", app, "--offline-zip", archive))
        assert result["installed"] and result["runtime"]["source"] == "archive"
        exercise(app, update)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("installer", "archive", "update"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    check(args.installer.resolve(), args.archive.resolve(), args.update.resolve())
