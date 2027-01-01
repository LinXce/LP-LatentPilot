"""CPU conversion of an approved plan into a private staging directory."""

import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from ..files import UserError, plain_path
from .packing import Plan, validate
from .quant import compress, rotate_groups

_DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}
_ELEMENTS = 2**21  # <= 8 MiB of input even for FP32. No whole-model mapping.


class _Progress:
    def __init__(self, plan, emit):
        self.emit = emit
        self.count = 0
        self.total = plan.file_size
        self.last = 0.
        self.signal = self.noise = 0.
        self.samples = 0

    def update(self, done):
        now = time.monotonic()
        if now - self.last >= 0.2 or done == self.total:
            self.emit("converting", done=done, total=self.total, matrices=self.count)
            self.last = now

    def compare(self, reference, restored):
        # Diagnostic of the storage encoding, independent of training quality.
        self.noise += (reference - restored).double().square_().sum().item()
        self.signal += reference.double().square_().sum().item()
        self.samples += reference.numel()


def _read(src, n):
    buffer = bytearray(n)
    if src.readinto(buffer) != n:
        raise UserError("读取底模未完成，文件可能发生变化")
    return buffer


def _blocks(src, tensor):
    height, width = tensor.shape
    rows = max(1, _ELEMENTS // width)
    dtype = _DTYPES[tensor.dtype]
    src.seek(tensor.offset)
    for start in range(0, height, rows):
        size = min(height - start, rows)
        buffer = _read(src, size * width * dtype.itemsize)
        yield torch.frombuffer(buffer, dtype=dtype).view(size, width)


def _samples(values):
    return slice(None, None, max(1, math.ceil(values.size(0) / 4)))


def _four_bit(src, out, tensor, progress):
    from .nvfp4_pack import diagnostic, encode, global_scale, swizzle

    factor = global_scale(_blocks(src, tensor), tensor.name)
    height, width = tensor.shape
    # Keep only the side tensor (1 byte / 16 weights). A row chunk may
    # end in the middle of a 128-row scale tile, so swizzle after assembly.
    logical = torch.empty((height, width // 16), dtype=torch.uint8)
    start = 0
    for values in _blocks(src, tensor):
        codes, scales = encode(values, factor)
        logical[start:start + len(values)] = scales.view(torch.uint8)
        start += len(values)
        rows = _samples(values)
        progress.compare(values[rows].float(), diagnostic(codes[rows], scales[rows], factor))
        out.write(codes.numpy())
        progress.update(out.tell())
        del codes, scales, values
    out.write(swizzle(logical).numpy())
    out.write(factor.numpy().tobytes())


def _six_bit(src, out, tensor, progress):
    from .quant import unpack_w6
    from .w6_pack import ROTATION, encode

    relative = bytearray()
    channels = bytearray()
    for values in _blocks(src, tensor):
        codes, groups, scales = encode(values, tensor.name)
        rows = _samples(values)
        decoded = unpack_w6(codes[rows], groups[rows]) * scales[rows]
        progress.compare(values[rows].float(), rotate_groups(decoded, ROTATION))
        out.write(codes.numpy())
        relative.extend(groups.view(torch.uint8).numpy().tobytes())
        channels.extend(scales.numpy().tobytes())
        progress.update(out.tell())
        del values, codes, groups, scales
    out.write(relative)
    out.write(channels)


def _eight_bit(src, out, tensor, plan, progress):
    precision = "fp8" if plan.mode == "fp8" else "int8"
    rotation = 256 if plan.mode == "int8_convrot" else 0
    scale_bytes = bytearray()
    for values in _blocks(src, tensor):
        packed_input = rotate_groups(values.float(), rotation) if rotation else values
        codes, scales = compress(packed_input, precision)
        if not torch.isfinite(scales).all():
            raise UserError(f"底模投影含非有限数值或旋转溢出 {tensor.name}")
        rows = _samples(values)
        progress.compare(values[rows].float(), rotate_groups(codes[rows].float() * scales[rows], rotation))
        out.write(codes.view(torch.uint8).numpy())
        scale_bytes.extend(scales.numpy().tobytes())
        progress.update(out.tell())
        del values, packed_input, codes, scales
    out.write(scale_bytes)


def _copy(src, out, size, progress):
    while size:
        chunk = min(8 * 1024**2, size)
        out.write(_read(src, chunk))
        size -= chunk
        progress.update(out.tell())


@torch.inference_mode()
def write(model, plan: Plan, directory: Path, emit=lambda *args, **kwargs: None):
    """Only write into a fresh directory. The caller owns cleanup and publication."""
    if sys.byteorder != "little":
        raise UserError("当前设备不支持 little-endian 底模编码")
    plan.check()
    directory = plain_path(directory)
    directory.mkdir(exist_ok=False)
    progress = _Progress(plan, emit)
    path = directory / plan.filename
    if plan.config:
        with plan.config.open("rb") as src, (directory / "config.json").open("xb") as dst:
            shutil.copyfileobj(src, dst)
    with path.open("xb") as out:
        out.write(plan.header)
        for shard, tensors in plan.parts:
            with shard.open("rb") as src:
                for tensor in tensors:
                    if tensor.pack:
                        if plan.mode == "nvfp4":
                            _four_bit(src, out, tensor, progress)
                        elif plan.mode == "w6a8":
                            _six_bit(src, out, tensor, progress)
                        else:
                            _eight_bit(src, out, tensor, plan, progress)
                        out.write(plan.marker)
                        progress.count += 1
                    else:
                        src.seek(tensor.offset)
                        _copy(src, out, tensor.size, progress)
        if out.tell() != plan.file_size:
            raise UserError("副本字节数与预览不符")
        progress.update(out.tell())
        out.flush()
        os.fsync(out.fileno())
    plan.check()
    emit("verifying")
    validate(model, plan, directory)
    relative = math.sqrt(progress.noise / progress.signal) if progress.signal else 0.
    if not math.isfinite(relative):
        raise UserError("回读检查发现无法表示的权重")
    return {"samples": progress.samples, "relative_rmse": relative, "matrices": progress.count}
