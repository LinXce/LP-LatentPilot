"""Sample the window's private working set and per-process GPU counters on Windows."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from check_desktop import Desktop, send, text, user, wait


def measure(pid, mode):
    result = subprocess.check_output(
        [
            "pwsh.exe",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            Path(__file__).with_name("footprint.ps1"),
            "-WindowProcess",
            str(pid),
        ],
        timeout=35,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    values = json.loads(result)
    print(mode, values, flush=True)
    return values


def benchmark(gpu_ui=False):
    desk = Desktop()
    print(desk.home)
    try:
        only = desk.launch("--monitor")
        hwnd = desk.window(only)
        wait(lambda: user.IsWindowEnabled(user.GetDlgItem(hwnd, 101)))
        time.sleep(2)
        assert "轻量监视" in text(hwnd) and "中断" not in text(hwnd)
        assert measure(only.pid, "standalone monitor")["webview"] == 0
        send(hwnd, 0x10)
        assert only.wait(10) == 0
        process = desk.launch("--gpu-ui") if gpu_ui else desk.launch()
        hwnd = desk.window(process)
        wait(lambda: "LP Canvas" in text(hwnd), 25)
        time.sleep(5)
        assert measure(process.pid, "editor")["webview"] > 0
        send(hwnd, 0x112, 0xF020)
        wait(lambda: user.IsIconic(hwnd))
        time.sleep(6)
        measure(process.pid, "minimized")
        send(hwnd, 0x112, 0xF120)
        wait(lambda: not user.IsIconic(hwnd))
        time.sleep(1)
        assert desk.launch("--monitor").wait(12) == 0
        wait(lambda: user.GetDlgItem(hwnd, 100))
        time.sleep(5)
        assert measure(process.pid, "editor to monitor")["webview"] == 0
        send(hwnd, 0x10)
        assert process.wait(10) == 0
        desk.prove()
        print("PASS no WebView2 descendants when monitoring, service intact")
    finally:
        desk.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu-ui", action="store_true", help="Compare default WebView2 hardware acceleration"
    )
    benchmark(parser.parse_args().gpu_ui)
