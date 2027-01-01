"""Select a saved workflow with the local file manager, without a shell command."""

import ctypes
import os
import shutil
import subprocess
import sys


def available():
    return sys.platform == "win32" or bool(
        sys.platform == "linux" and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
        and shutil.which("gdbus") and os.getenv("DBUS_SESSION_BUS_ADDRESS")
    )


def _select(shell, item):
    # With zero child items, the absolute PIDL identifies the single item to select.
    select = shell.SHOpenFolderAndSelectItems
    select.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_ulong)
    select(item, 0, None, 0)


def reveal(path):
    if sys.platform == "linux":
        try:
            subprocess.run(["gdbus", "call", "--session", "--dest", "org.freedesktop.FileManager1",
                            "--object-path", "/org/freedesktop/FileManager1",
                            "--method", "org.freedesktop.FileManager1.ShowItems",
                            f"['{path.as_uri()}']", ""], stdin=subprocess.DEVNULL, capture_output=True,
                           check=True, timeout=5)
        except subprocess.SubprocessError as exc:
            raise OSError("文件管理器未响应") from exc
        return
    shell = ctypes.OleDLL("shell32")
    ole = ctypes.OleDLL("ole32")
    parse = shell.SHParseDisplayName
    ptr = ctypes.c_void_p
    parse.argtypes = (ctypes.c_wchar_p, ptr, ctypes.POINTER(ptr), ctypes.c_ulong, ptr)
    item = ptr()
    ole.CoInitializeEx(None, 2)  # COM is per request worker thread.
    try:
        parse(str(path), None, ctypes.byref(item), 0, None)
        try:
            _select(shell, item)
        finally:
            ctypes.windll.ole32.CoTaskMemFree(item)
    finally:
        ctypes.windll.ole32.CoUninitialize()
