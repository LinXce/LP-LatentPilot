"""Exercise the built EXE on a private Windows desktop, without opening a user browser."""

import ctypes as c
import json
import os
import socket
import subprocess
import tempfile
import time
from ctypes import wintypes as w
from pathlib import Path
from uuid import uuid4

from check import EXE, ROOT, endpoint, free_port

user = c.WinDLL("user32", use_last_error=True)
user.CreateDesktopW.restype = w.HANDLE
user.CreateDesktopW.argtypes = [w.LPCWSTR, w.LPCWSTR, w.LPVOID, w.DWORD, w.DWORD, w.LPVOID]
user.CloseDesktop.argtypes = [w.HANDLE]
enumerate_window = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
user.EnumDesktopWindows.argtypes = [w.HANDLE, enumerate_window, w.LPARAM]
user.GetDlgItem.restype = w.HWND
user.GetDlgItem.argtypes = [w.HWND, c.c_int]
user.GetWindowThreadProcessId.argtypes = [w.HWND, c.POINTER(w.DWORD)]
user.PostMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
user.GetClassNameW.argtypes = user.GetWindowTextW.argtypes = [w.HWND, w.LPWSTR, c.c_int]
user.IsIconic.argtypes = user.IsWindowEnabled.argtypes = [w.HWND]


kernel = c.WinDLL("kernel32", use_last_error=True)
kernel.CloseHandle.argtypes = [w.HANDLE]
kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
kernel.GetExitCodeProcess.argtypes = [w.HANDLE, c.POINTER(w.DWORD)]
kernel.TerminateProcess.argtypes = [w.HANDLE, w.UINT]


class Startup(c.Structure):
    _fields_ = [
        ("size", w.DWORD),
        ("reserved", w.LPWSTR),
        ("desktop", w.LPWSTR),
        ("title", w.LPWSTR),
        ("options", w.DWORD * 8),
        ("show", w.WORD),
        ("reserved2", w.WORD),
        ("reserved3", w.LPVOID),
        ("handles", w.HANDLE * 3),
    ]


class Process(c.Structure):
    _fields_ = [
        ("handle", w.HANDLE),
        ("thread", w.HANDLE),
        ("pid", w.DWORD),
        ("tid", w.DWORD),
    ]

    def __init__(self, desktop, args, cwd, env, *, executable=None):
        super().__init__()
        config = Startup(size=c.sizeof(Startup), desktop=desktop)
        program = executable or EXE
        command = c.create_unicode_buffer(subprocess.list2cmdline([program, *args]))
        block = c.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in sorted(env.items())))
        if not kernel.CreateProcessW(
            str(program),
            command,
            None,
            None,
            False,
            subprocess.CREATE_NO_WINDOW | 0x400,
            block,
            str(cwd),
            c.byref(config),
            c.byref(self),
        ):
            raise c.WinError(c.get_last_error())
        kernel.CloseHandle(self.thread)

    def poll(self):
        status = w.DWORD()
        if not kernel.GetExitCodeProcess(self.handle, c.byref(status)):
            raise c.WinError(c.get_last_error())
        return None if status.value == 259 else status.value

    def wait(self, timeout):
        if kernel.WaitForSingleObject(self.handle, int(timeout * 1000)) != 0:
            raise subprocess.TimeoutExpired(EXE, timeout)
        return self.poll()

    def terminate(self):
        kernel.TerminateProcess(self.handle, 1)


def wait(read, timeout=12):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        result = read()
        if result:
            return result
        time.sleep(0.08)
    raise TimeoutError(f"Timed out at {read.__code__.co_filename}:{read.__code__.co_firstlineno}")


def text(hwnd, *, classname=False):
    value = c.create_unicode_buffer(256)
    (user.GetClassNameW if classname else user.GetWindowTextW)(hwnd, value, len(value))
    return value.value


def send(hwnd, message, wparam=0, lparam=0):
    if not hwnd or not user.PostMessageW(hwnd, message, wparam, lparam):
        raise c.WinError(c.get_last_error())


class Desktop:
    def __init__(self):
        self.name = "LPTest" + uuid4().hex
        self.handle = user.CreateDesktopW(self.name, None, None, 0, 0x1FF, None)
        if not self.handle:
            raise c.WinError(c.get_last_error())
        self.home = ROOT / "local"
        self.home.mkdir(exist_ok=True)
        self.home = Path(tempfile.mkdtemp(prefix="桌面 & 窗口 ", dir=self.home))
        self.port = free_port()
        self.instance = None
        self.env = dict(os.environ)
        self.clients = []

    def windows(self, pid):
        found = []

        @enumerate_window
        def collect(hwnd, _):
            owner = w.DWORD()
            user.GetWindowThreadProcessId(hwnd, c.byref(owner))
            if owner.value == pid:
                found.append(hwnd)
            return True

        user.EnumDesktopWindows(self.handle, collect, 0)
        return found

    def launch(self, *args):
        p = Process(
            self.name,
            ["--home", self.home, "--port", str(self.port), "--no-picker", *args],
            self.home.parent,
            self.env,
        )
        self.clients.append(p)
        return p

    def window(self, p):
        def find():
            assert p.poll() is None, p.poll()
            return next(
                (h for h in self.windows(p.pid) if text(h, classname=True).startswith("LPLatentPilot.")),
                None,
            )

        hwnd = wait(find, 40)
        self.prove()
        assert text(hwnd, classname=True) == "LPLatentPilot." + self.instance
        return hwnd

    def prove(self):
        session = endpoint(self.port, "session")
        record = json.loads((self.home / "canvas-instance.json").read_bytes())
        assert session["instance"] == record["instance"] and record["port"] == self.port
        assert self.instance is None or self.instance == session["instance"]
        roots = endpoint(self.port, "resources", session["token"])["roots"]
        assert any(row["role"] == "output" and row["path"] == str(self.home / "output") for row in roots)
        self.instance = session["instance"]
        return session["token"]

    def exited(self, process, timeout=15):
        """Closing the visible app must also release the service and port."""
        assert process.wait(timeout) == 0
        assert not (self.home / "canvas-instance.json").exists(), "service outlived desktop"
        with socket.socket() as probe:
            probe.settimeout(2)
            assert probe.connect_ex(("127.0.0.1", self.port)) != 0, "port still accepting connections"
        self.instance = None

    def close(self):
        try:
            for p in self.clients:
                if p.poll() is None:
                    for hwnd in self.windows(p.pid):
                        if text(hwnd, classname=True).startswith("LPLatentPilot."):
                            send(hwnd, 0x10)
                    try:
                        p.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        # Only the owned UI process, never the service or its worker.
                        p.terminate()
                        p.wait(timeout=5)
            if (self.home / "canvas-instance.json").is_file():
                key = self.prove()
                if endpoint(self.port, "monitor", key)["active"] == 0:
                    endpoint(self.port, "service/shutdown", key, {"confirm": True, "ids": []})
                    wait(lambda: not (self.home / "canvas-instance.json").exists())
        finally:
            for client in self.clients:
                kernel.CloseHandle(client.handle)
            user.CloseDesktop(self.handle)


def assert_custom_frame(hwnd):
    outer, client = w.RECT(), w.RECT()
    assert user.GetWindowRect(hwnd, c.byref(outer))
    assert user.GetClientRect(hwnd, c.byref(client))
    assert (client.right, client.bottom) == (outer.right - outer.left, outer.bottom - outer.top)
    assert client.right > 0 and client.bottom > 0


def choose_native(desk, process, button):
    """Restrict every test interaction to our own process on the private desktop."""
    def locate():
        return next((h for h in desk.windows(process.pid)
                     if text(h, classname=True) == "#32770" and user.IsWindowVisible(h)
                     and text(h) in ("退出应用和服务 · LP-LatentPilot", "关闭失效窗口 · LP-LatentPilot")), None)

    dialog = wait(locate)
    send(dialog, 0x400 + 102, button)  # TDM_CLICK_BUTTON
    wait(lambda: process.poll() is not None or not locate())


def restore_canvas(hwnd):
    # Explorer normally does not run on a private desktop. The window must
    # stay accessible in the taskbar when no tray is available.
    if user.IsWindowVisible(hwnd):
        send(hwnd, 0x112, 0xF120)
    else:
        send(hwnd, 0x8008, 0, 0x10203)  # TrayEvent, icon 1, WM_LBUTTONDBLCLK
    wait(lambda: not user.IsIconic(hwnd) and user.IsWindowVisible(hwnd))


def check():
    desk = Desktop()
    print(desk.home)
    try:
        started = time.monotonic()
        native = desk.launch("--monitor")
        hwnd = desk.window(native)
        refresh = wait(lambda: user.GetDlgItem(hwnd, 101))
        wait(lambda: user.IsWindowEnabled(refresh))
        print("Monitor", native.pid, text(hwnd), round(time.monotonic() - started, 3))
        assert "轻量监视 · LP-LatentPilot" in text(hwnd) and "中断" not in text(hwnd)
        profile = desk.home / "desktop-webview"
        assert not profile.exists()
        assert_custom_frame(hwnd)
        send(user.GetDlgItem(hwnd, 103), 0xF5)
        wait(lambda: user.IsZoomed(hwnd))
        send(user.GetDlgItem(hwnd, 103), 0xF5)
        wait(lambda: not user.IsZoomed(hwnd))
        send(user.GetDlgItem(hwnd, 102), 0xF5)  # custom monitor minimize
        wait(lambda: user.IsIconic(hwnd))
        assert user.IsWindowVisible(hwnd)
        restore_canvas(hwnd)
        assert user.GetDlgItem(hwnd, 100) and not profile.exists()
        send(hwnd, 0x112, 0xF020)
        wait(lambda: user.IsIconic(hwnd))
        assert desk.launch("--monitor").wait(10) == 0
        wait(lambda: not user.IsIconic(hwnd))
        assert hwnd == desk.window(native) and not profile.exists()
        print("PASS no WebView profile, minimize and single-instance monitor")
        send(user.GetDlgItem(hwnd, 100), 0xF5)  # BM_CLICK
        wait(lambda: text(hwnd) == "LP-LatentPilot · LP Canvas")
        assert profile.is_dir()
        print("Editor", native.pid, text(hwnd))
        assert desk.launch().wait(10) == 0
        assert hwnd == desk.window(native)
        time.sleep(0.3)  # let the posted activation finish
        send(hwnd, 0x112, 0xF020)
        wait(lambda: user.IsIconic(hwnd))
        time.sleep(1.2)  # let the WebView suspend
        assert user.IsWindowVisible(hwnd)
        assert not user.GetDlgItem(hwnd, 100)  # idle, not training
        restore_canvas(hwnd)
        assert_custom_frame(hwnd)
        send(hwnd, 0x112, 0xF030)
        wait(lambda: user.IsZoomed(hwnd))
        send(hwnd, 0x112, 0xF120)
        wait(lambda: not user.IsZoomed(hwnd))
        assert desk.launch("--monitor").wait(10) == 0
        wait(lambda: user.GetDlgItem(hwnd, 100), 15)
        assert "轻量监视" in text(hwnd)
        print("PASS native to editor to native, same HWND, suspend/restore and save bridge")
        send(user.GetDlgItem(hwnd, 104), 0xF5)  # custom monitor close
        desk.exited(native)
        full = desk.launch()
        hwnd = desk.window(full)
        wait(lambda: "LP Canvas" in text(hwnd))
        send(hwnd, 0x104, 0x73, 0x203E0001)  # Alt+F4 / WM_SYSKEYDOWN with context bit
        desk.exited(full)
        print("PASS idle monitor X and editor Alt+F4 stop the service and release the port")
        # A fast second activation may arrive before the catalog and bridge are ready.
        rapid = desk.launch()
        hwnd = desk.window(rapid)
        assert desk.launch("--monitor").wait(10) == 0
        wait(lambda: user.GetDlgItem(hwnd, 100))
        assert "轻量监视" in text(hwnd)
        wait(lambda: user.IsWindowEnabled(user.GetDlgItem(hwnd, 101)))
        print("PASS monitor request during a fresh window launch")
        # Reuse the same test port. The original monitor must not silently follow
        # another instance or navigate into it when the user chooses the editor.
        token = desk.prove()
        assert endpoint(desk.port, "monitor", token)["active"] == 0
        endpoint(desk.port, "service/shutdown", token, {"confirm": True, "ids": []})
        wait(lambda: not (desk.home / "canvas-instance.json").exists())
        previous = desk.instance
        desk.instance = None
        assert desk.launch("--no-open").wait(30) == 0
        desk.prove()
        assert previous != desk.instance
        send(user.GetDlgItem(hwnd, 100), 0xF5)
        wait(lambda: "连接中断" in text(hwnd))
        assert user.GetDlgItem(hwnd, 100)
        send(hwnd, 0x10)
        choose_native(desk, rapid, 2)  # The original service cannot be verified.
        assert rapid.poll() is None
        send(hwnd, 0x10)
        choose_native(desk, rapid, 1402)
        assert rapid.wait(10) == 0
        desk.prove()
        print("PASS replacement service on the same port is refused by the original monitor")
    finally:
        desk.close()


if __name__ == "__main__":
    check()
