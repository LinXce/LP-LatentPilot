"""Bounded-memory safetensors inspection and byte-preserving key conversion."""

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from ..files import UserError, atomic_file, plain_path, sha256


@dataclass
class Header:
    tensors: dict
    metadata: dict
    offset: int
    size: int
    raw: bytes


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise UserError("权重文件头包含重复字段")
    return result


def header(path: Path) -> Header:
    from safetensors import SafetensorError, safe_open

    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise UserError("请选择已有的 .safetensors 权重文件")
    try:
        with path.open("rb") as stream:
            size = path.stat().st_size
            length = struct.unpack("<Q", stream.read(8))[0]
            # Same header ceiling as safetensors. Never deserialize a pickle.
            if length > min(size - 8, 100_000_000):
                raise UserError("权重文件头长度无效，文件可能不完整")
            raw = stream.read(length)
        with safe_open(path, framework="numpy") as file:
            content = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
            metadata = content.pop("__metadata__", {})
            if metadata != (file.metadata() or {}) or set(content) != set(file.keys()):
                raise UserError("读取期间权重清单发生变化")
            # Validate against the library's shape and offset checks before
            # reading any scalar or carrying a byte range into another file.
            for name, info in content.items():
                view = file.get_slice(name)
                if info["shape"] != view.get_shape() or info["dtype"] != view.get_dtype():
                    raise UserError("权重文件头与张量不一致")
    except UserError:
        raise
    except (SafetensorError, struct.error, ValueError, TypeError, KeyError, RecursionError, OverflowError) as exc:
        raise UserError("无法读取 safetensors 文件头，请检查文件是否完整") from exc
    return Header(content, metadata, 8 + length, size, raw)


def scalar(stream, info: Header, key: str):
    spec = info.tensors[key]
    dtype = spec["dtype"]
    codes = {"F16": "e", "F32": "f", "F64": "d", "I64": "q", "I32": "i", "BF16": "f"}
    if spec["shape"] not in ([], [1]) or dtype not in codes:
        raise UserError("Alpha 应当是一个标量")
    start, end = spec["data_offsets"]
    width = 2 if dtype == "BF16" else struct.calcsize("<" + codes[dtype])
    if (type(start) is not int or type(end) is not int or end - start != width
            or start < 0 or info.offset + end > info.size):
        raise UserError("Alpha 数据范围无效")
    stream.seek(info.offset + start)
    data = stream.read(end - start)
    if dtype == "BF16":
        data = b"\x00\x00" + data
    try:
        value = float(struct.unpack("<" + codes[dtype], data)[0])
    except struct.error as exc:
        raise UserError("Alpha 数据不完整") from exc
    if not math.isfinite(value):
        raise UserError("Alpha 不是有限数值")
    return value


def rewrite(source: Path, target: Path, info: Header, names: dict, digest: str):
    """Keep every byte after the header. Publish only after a fresh parse and hash."""
    if (set(names) != set(info.tensors) or len(set(names.values())) != len(names)
            or not names or "__metadata__" in names.values()):
        raise UserError("转换会遗漏张量或产生重名，已取消")
    target = plain_path(target)
    if target.suffix.lower() != ".safetensors" or target.exists():
        raise UserError("请使用新的 safetensors 文件名")
    tensors = {names[k]: v for k, v in info.tensors.items()}
    fields = {"__metadata__": info.metadata, **tensors} if info.metadata else tensors
    raw = json.dumps(fields, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    raw += b" " * (-len(raw) % 8)
    if len(raw) > 100_000_000:
        raise UserError("转换后文件头过大，请减少投影数量")
    prefix = struct.pack("<Q", len(raw)) + raw
    before, after = hashlib.sha256(), hashlib.sha256(prefix)
    with atomic_file(target, replace=False) as tmp:
        with source.open("rb") as src, tmp.open("xb") as dst:
            original = src.read(info.offset)
            if original != struct.pack("<Q", len(info.raw)) + info.raw:
                raise UserError("源文件头已更改，请重新检查")
            before.update(original)
            dst.write(prefix)
            while block := src.read(2**20):
                before.update(block)
                after.update(block)
                dst.write(block)
        if before.hexdigest() != digest:
            raise UserError("源文件内容已更改，请重新检查")
        from safetensors import safe_open

        with safe_open(tmp, framework="numpy") as file:
            if set(file.keys()) != set(tensors) or (file.metadata() or {}) != info.metadata:
                raise UserError("转换后张量清单核验失败")
        if sha256(tmp) != after.hexdigest():
            raise UserError("转换后文件摘要核验失败")
        size = tmp.stat().st_size
    return {"bytes": size, "sha256": after.hexdigest(), "path": str(target)}
