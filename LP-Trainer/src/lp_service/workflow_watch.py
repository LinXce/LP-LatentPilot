"""Observe only the workflow tree. No polling or model/cache I/O on an idle Windows desktop."""

import ctypes
import logging
import sqlite3
import sys
import threading
from contextlib import ExitStack, contextmanager

from .workflow_location import available

_LOG = logging.getLogger(__name__)


def _windows(root, stop, wake):
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    first = kernel.FindFirstChangeNotificationW
    first.argtypes = (w.LPCWSTR, w.BOOL, w.DWORD)
    first.restype = w.HANDLE
    next_change = kernel.FindNextChangeNotification
    next_change.argtypes = (w.HANDLE,)
    close = kernel.FindCloseChangeNotification
    close.argtypes = (w.HANDLE,)
    wait = kernel.WaitForMultipleObjects
    wait.argtypes = (w.DWORD, ctypes.POINTER(w.HANDLE), w.BOOL, w.DWORD)
    wait.restype = w.DWORD
    # File/directory names, sizes and last writes. Reading a graph does not notify us.
    handle = first(str(root), True, 1 | 2 | 8 | 16)
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        handles = (w.HANDLE * 2)(wake, handle)
        while not stop.is_set():
            result = wait(2, handles, False, 0xFFFFFFFF)
            if result == 0:  # shutdown, including an idle directory
                return
            if result != 1 or not next_change(handle):
                raise ctypes.WinError(ctypes.get_last_error())
            if not stop.wait(0.18):
                yield
    finally:
        close(handle)


def _events(root, stop, wake):
    if wake:
        try:
            yield from _windows(root, stop, wake)
            return
        except OSError:
            _LOG.warning("工作流目录通知不可用，改用定时检查")
    while not stop.wait(5):
        yield


@contextmanager
def _watch(index):
    stop = threading.Event()
    wake = None
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateEventW.restype = ctypes.c_void_p
        kernel.SetEvent.argtypes = kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        wake = kernel.CreateEventW(None, True, False, None)

    def run():
        for _ in _events(index.root, stop, wake):
            try:
                index.sync()
            except (OSError, ValueError, sqlite3.Error) as exc:
                _LOG.warning("工作流索引暂未刷新 %s", exc)

    thread = threading.Thread(target=run, name="lp-workflow-index", daemon=True)
    thread.start()
    index.observed = True
    try:
        yield
    finally:
        index.observed = False
        stop.set()
        if wake:
            kernel.SetEvent(wake)
        thread.join(timeout=2)
        if wake:
            kernel.CloseHandle(wake)


@contextmanager
def observe(index):
    # Settings can rebind the library while the service is running. Stop the
    # previous handle before watching the new subtree, including on shutdown.
    gate = threading.Lock()
    with ExitStack() as stack:
        def reset():
            with gate:
                stack.close()
                if index.rewatch and available(index.root):
                    stack.enter_context(_watch(index))

        index.rewatch = reset
        reset()
        try:
            yield
        finally:
            with gate:
                index.rewatch = None
                stack.close()
