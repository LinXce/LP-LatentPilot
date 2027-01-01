"""Windows IFileOpenDialog multi-folder picker, used only by the isolated picker process."""

import ctypes as ct
from contextlib import contextmanager
from uuid import UUID

_PTR = ct.c_void_p
_UINT = ct.c_uint32


def _checked(result):
    if result < 0:
        raise OSError(f"Windows 目录选择器返回 0x{result & 0xffffffff:08x}")


def _call(obj, slot, *args):
    address = ct.cast(obj, ct.POINTER(ct.POINTER(_PTR)))[0][slot]
    method = ct.WINFUNCTYPE(ct.c_int32, _PTR, *(type(arg) for arg in args))(address)
    return method(obj, *args)


@contextmanager
def _output(func, *args):
    item = _PTR()
    _checked(func(*args, ct.pointer(item)))
    if not item.value:
        raise OSError("目录选择器未返回对象")
    try:
        yield item
    finally:
        _call(item, 2)  # IUnknown::Release


def choose(owner):
    ole = ct.WinDLL("ole32")
    _checked(ole.CoInitializeEx(None, 2))  # COINIT_APARTMENTTHREADED
    try:
        clsid = ct.create_string_buffer(UUID("dc1c5a9c-e88a-4dde-a5a1-60f82a20aef7").bytes_le)
        iid = ct.create_string_buffer(UUID("d57c7288-d4ad-4768-be02-9d969532d960").bytes_le)
        with _output(ole.CoCreateInstance, clsid, None, 1, iid) as dialog:
            options = _UINT()
            _checked(_call(dialog, 10, ct.pointer(options)))
            # FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_ALLOWMULTISELECT | FOS_PATHMUSTEXIST
            _checked(_call(dialog, 9, _UINT(options.value | 0x20 | 0x40 | 0x200 | 0x800)))
            _checked(_call(dialog, 17, ct.c_wchar_p("选择模型目录 · 可按 Ctrl 或 Shift 多选")))
            result = _call(dialog, 3, _PTR(owner))
            if result & 0xffffffff == 0x800704c7:
                return []
            _checked(result)
            paths = []
            with _output(_call, dialog, 27) as items:  # GetResults
                count = _UINT()
                _checked(_call(items, 7, ct.pointer(count)))
                for index in range(count.value):
                    with _output(_call, items, 8, _UINT(index)) as item:
                        name = _PTR()
                        _checked(_call(item, 5, _UINT(0x80058000), ct.pointer(name)))  # SIGDN_FILESYSPATH
                        try:
                            paths.append(ct.wstring_at(name))
                        finally:
                            ole.CoTaskMemFree(name)
            return paths
    finally:
        ole.CoUninitialize()
