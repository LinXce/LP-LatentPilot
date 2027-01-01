"""Read only a Windows safetensors index before mapping approved ranges.

Windows charges copy-on-write commit for the *full* view. Even pread
construction in safetensors 0.8.0 temporarily maps the file. Keep these
checks in sync with the public format and the differential reader tests.
Nothing here imports Torch, loads a model class or reads a weight payload.
"""

import json
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .files import UserError, file_stamp

_WINDOW_THRESHOLD = 128 * 2**20
_BITS = {name: bits for bits, names in (
    (4, "F4"), (6, "F6_E2M3 F6_E3M2"),
    (8, "BOOL I8 U8 F8_E4M3 F8_E5M2 F8_E8M0 F8_E4M3FNUZ F8_E5M2FNUZ"),
    (16, "I16 U16 F16 BF16"), (32, "I32 U32 F32"), (64, "F64 I64 U64 C64"),
) for name in names.split()}


def windowed(path):
    if sys.platform != "win32":
        return False
    path = Path(path)
    return path.is_file() and path.stat().st_size >= _WINDOW_THRESHOLD


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise UserError("权重文件头包含重复字段")
    return result


@dataclass
class Header:
    tensors: dict
    metadata: dict
    offset: int
    size: int
    raw: bytes


def _require(condition):
    if not condition:
        raise UserError("权重清单、精度、形状或数据范围无效，请检查文件是否完整")


def _validate(tensors, total):
    # Scalars have rank zero. Empty tensors can share a boundary with the
    # next nonempty tensor. Sorting both endpoints puts the empty ones first.
    intervals = []
    for name, spec in tensors.items():
        name.encode("utf-8")
        _require(isinstance(spec, dict) and set(spec) == {"dtype", "shape", "data_offsets"})
        dtype, shape, bounds = spec["dtype"], spec["shape"], spec["data_offsets"]
        _require(isinstance(dtype, str) and dtype in _BITS)
        _require(type(shape) is list and len(shape) <= 64)
        _require(all(type(n) is int and 0 <= n <= sys.maxsize for n in shape))
        _require(type(bounds) is list and len(bounds) == 2 and all(type(n) is int for n in bounds))
        first, end = bounds
        _require(0 <= first <= end <= total)
        bits = math.prod(shape) * _BITS[dtype]
        _require(bits == (end - first) * 8 and bits <= 2**64 - 1)
        intervals.append((first, end))
    cursor = 0
    for start, end in sorted(intervals):
        _require(cursor == start)
        cursor = end
    _require(cursor == total)


def _read(stream, size):
    raw_length = stream.read(8)
    length = int.from_bytes(raw_length, "little")
    _require(len(raw_length) == 8 and 2 <= length <= min(size - 8, 100_000_000))
    raw = stream.read(length)
    _require(len(raw) == length and raw.startswith(b"{"))
    try:
        tensors = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
        _require(type(tensors) is dict)
        meta = tensors.pop("__metadata__", {})
        _require(type(meta) is dict and all(type(v) is str for v in meta.values()))
        for name, value in meta.items():
            name.encode("utf-8")
            value.encode("utf-8")
        _validate(tensors, size - 8 - length)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise UserError("无法读取 safetensors 文件头，请检查文件是否完整") from exc
    return Header(tensors, meta, 8 + length, size, raw)


class _Slice:
    def __init__(self, spec):
        self.spec = spec

    def get_dtype(self):
        return self.spec["dtype"]

    def get_shape(self):
        return list(self.spec["shape"])


class Index:
    def __init__(self, stream, info):
        self.stream = stream
        self.info = info

    def metadata(self):
        return self.info.metadata.copy()

    def keys(self):
        return sorted(self.info.tensors)

    def get_slice(self, key):
        return _Slice(self.info.tensors[key])

    def get_tensor(self, key):
        # The header-only callers need only small inline quantization records.
        import numpy as np

        spec = self.info.tensors[key]
        start, end = spec["data_offsets"]
        _require(spec["dtype"] == "U8" and 0 < end - start <= 8192)
        self.stream.seek(self.info.offset + start)
        value = self.stream.read(end - start)
        _require(len(value) == end - start)
        return np.frombuffer(value, dtype=np.uint8).reshape(spec["shape"])


@contextmanager
def open_index(path, factory=Index):
    path = Path(path)
    with path.open("rb", buffering=0) as stream:
        handle = os.fstat(stream.fileno())
        before = file_stamp(handle)
        try:
            index = factory(stream, _read(stream, handle.st_size))
        except UserError as exc:
            raise UserError(f"无法读取模型权重头 {path}。{exc}") from exc
        yield index
        # Windows stat() and fstat() need not agree on ctime. Check file
        # identity across APIs, then check handle timestamps against themselves.
        if not os.path.samestat(handle, path.stat()) or file_stamp(os.fstat(stream.fileno())) != before:
            raise UserError(f"读取期间底模文件已变化，请重新预检 {path}")
