"""Exercise single-click desktop shutdown in isolation, with dequeue disabled.

Run from the suite root. Unlike check_close.py this test never starts a worker.
"""

import argparse
import ctypes as c
import time
from ctypes import wintypes as w

from check import endpoint
from check_close import acknowledge_warning, control, draft_warning
from check_desktop import Desktop, choose_native, enumerate_window, restore_canvas, send, text, user, wait
from check_tray import prepare, submit


def alt_f4(hwnd):
    send(hwnd, 0x104, 0x73, 0x203E0001)


def click_close_corner(hwnd):
    """Check both Windows and WebView hit testing, without moving the user's mouse."""
    user.SetThreadDpiAwarenessContext.restype = w.HANDLE
    user.SetThreadDpiAwarenessContext.argtypes = [w.HANDLE]
    previous = user.SetThreadDpiAwarenessContext(-4)  # Same physical coordinates as the launcher.
    try:
        _click_visible_corner(hwnd)
    finally:
        user.SetThreadDpiAwarenessContext(previous)


def _click_visible_corner(hwnd):
    user.EnumChildWindows.argtypes = [w.HWND, enumerate_window, w.LPARAM]
    user.GetClientRect.argtypes = [w.HWND, c.POINTER(w.RECT)]
    user.ClientToScreen.argtypes = user.ScreenToClient.argtypes = [w.HWND, c.POINTER(w.POINT)]
    user.SendMessageTimeoutW.argtypes = [
        w.HWND, w.UINT, w.WPARAM, w.LPARAM, w.UINT, w.UINT, c.POINTER(c.c_size_t),
    ]
    views = []

    @enumerate_window
    def view(child, _):
        if text(child, classname=True) == "Chrome_RenderWidgetHostHWND" and user.IsWindowVisible(child):
            views.append(child)
        return True

    def point(x, y):
        return (x & 0xffff) | ((y & 0xffff) << 16)

    user.EnumChildWindows(hwnd, view, 0)
    assert len(views) == 1, views
    renderer = views[0]
    # At fractional scale Chromium can round its inner surface up a pixel
    # beyond the visible WebView. Test the final *visible* button pixel and
    # the adjacent native resize corner independently.
    area = w.RECT()
    assert user.GetClientRect(hwnd, c.byref(area))
    pos = w.POINT(area.right - 1, 0)
    assert user.ClientToScreen(hwnd, c.byref(pos))
    result = c.c_size_t()
    if not user.IsZoomed(hwnd):
        assert user.SendMessageTimeoutW(hwnd, 0x84, 0, point(pos.x, pos.y), 2, 2000, c.byref(result))
        assert result.value == 14, "The outline must keep HTTOPRIGHT"
        pos.x -= 1
        pos.y += 1
    assert user.SendMessageTimeoutW(hwnd, 0x84, 0, point(pos.x, pos.y), 2, 2000, c.byref(result))
    assert result.value == 1, "WM_NCHITTEST intercepted the close button"
    assert user.ScreenToClient(renderer, c.byref(pos))
    assert user.GetClientRect(renderer, c.byref(area))
    assert pos.y == 0 and 0 <= pos.x < area.right
    local = point(pos.x, pos.y)
    # UI Automation Invoke bypasses the resize strips and cannot detect this bug.
    send(renderer, 0x200, 0, local)
    send(renderer, 0x201, 1, local)
    time.sleep(0.16)  # Let a pressed animation finish before releasing at the edge.
    send(renderer, 0x202, 0, local)


def check(cycles=1, minimized_seconds=0):
    desk = Desktop()
    print(desk.home, flush=True)
    try:
        native = prepare(desk)

        def start():
            process = desk.launch()
            hwnd = desk.window(process)
            wait(lambda: "LP Canvas" in text(hwnd), 30)
            return process, hwnd, desk.prove()

        def api(path, body=None):
            return endpoint(desk.port, path, key, body)

        def ui(label, **options):
            control(desk, p, h, label, **options)

        p, h, key = start()
        ui("最小化到任务栏")
        wait(lambda: user.IsIconic(h))
        assert user.IsWindowVisible(h)
        if minimized_seconds:
            print("Minimized WebView suspension check", minimized_seconds, flush=True)
            time.sleep(minimized_seconds)
        assert desk.prove() == key
        restore_canvas(h)
        ui("关闭窗口", invoke=False)
        click_close_corner(h)
        desk.exited(p)
        print("PASS single X corner click after restore, process and service released", flush=True)
        p, h, key = start()
        ui("新建工作流")
        name = "正在编辑的工作流"
        ui("新工作流名称", value=name)
        for via_key in (False, True):
            if via_key:
                alt_f4(h)
            else:
                ui("关闭窗口")
            dialog = draft_warning(desk, p)
            assert not api("monitor?counts=true")["closing"]
            send(dialog, 0x111, 7)  # IDNO. Never discard the edit.
            wait(lambda: not user.IsWindowVisible(dialog))
            ui("新工作流名称", value=name, invoke=False)
        ui("取消")
        alt_f4(h)
        desk.exited(p)
        print("PASS single X over dialog, Alt+F4, decline discard, original input and idle exit", flush=True)

        p, h, key = start()
        api("queue", {"paused": True})
        assert api("monitor?counts=true")["paused"]
        job = submit(api, native)["id"]

        def verify():
            counts = api("monitor?counts=true")
            assert counts["paused"] and counts["active"] == counts["queued"] == 1
            assert not counts["closing"] and api("runs/" + job)["status"] == "queued"

        verify()
        for n in range(cycles):
            if n % 2:
                alt_f4(h)
            else:
                ui("关闭窗口")
            ui("停止并退出", invoke=False)
            ui("取消")
            verify()
        print("PASS queued task, canceled exit cycles", cycles, flush=True)
        alt_f4(h)
        ui("停止并退出", invoke=False)
        # Replacing the only queued job by one with the same name and counts
        # must invalidate the original consent, even between two rapid exits.
        api("runs/" + job + "/control", {"action": "cancel"})
        job = submit(api, native)["id"]
        ui("停止并退出")
        acknowledge_warning(desk, p)
        verify()
        ui("关闭窗口")
        ui("停止并退出")
        desk.exited(p)
        print("PASS queue replacement rejected, fresh single X confirmation", flush=True)

        p, h, key = start()
        verify()
        alt_f4(h)
        ui("最小化到托盘")
        wait(lambda: user.IsIconic(h))
        send(h, 0x10)
        choose_native(desk, p, 2)
        verify()
        restore_canvas(h)
        wait(lambda: "LP Canvas" in text(h))
        alt_f4(h)
        ui("停止并退出")
        desk.exited(p)
        p, h, key = start()
        verify()
        api("runs/" + job + "/control", {"action": "cancel"})
        assert api("monitor?counts=true")["active"] == 0
        ui("关闭窗口")
        desk.exited(p)
        print("PASS tray cancellation, Alt+F4 confirmation, paused restart and idle close", flush=True)
    finally:
        # Failure cleanup is limited to our temporary home and session. Never
        # call finish_jobs(), which would resume the queue and start training.
        try:
            if desk.instance and (desk.home / "canvas-instance.json").is_file():
                key = desk.prove()
                for row in api("runs")["runs"]:
                    if row["status"] == "queued":
                        api("runs/" + row["id"] + "/control", {"action": "cancel"})
        finally:
            desk.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--minimized-seconds", type=int, default=0)
    args = parser.parse_args()
    check(args.cycles, args.minimized_seconds)
