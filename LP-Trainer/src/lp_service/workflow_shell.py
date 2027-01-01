"""Select a single absolute shell item without building an Explorer command line."""

import ctypes
import sys


def available():
    return sys.platform == "win32"


def _select(shell, item):
    # With zero child items, the absolute PIDL identifies the single item to select.
    select = shell.SHOpenFolderAndSelectItems
    select.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_ulong)
    select(item, 0, None, 0)


def reveal(path):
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
