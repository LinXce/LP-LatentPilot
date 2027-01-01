"""Bound Windows copy-on-write reservations to the requested tensor ranges."""

import math
import mmap

import torch

from ..files import UserError
from ..tensor_index import Index

_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E4M3FN": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
    "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
    "C64": torch.complex64, "F8_E4M3FNUZ": torch.float8_e4m3fnuz, "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    "F8_E8M0": getattr(torch, "float8_e8m0fnu", None),
    "U16": torch.uint16, "U32": torch.uint32, "U64": torch.uint64, "BOOL": torch.bool,
}


def _buffer(stream, start, size, itemsize):
    # Small tensors would each hold an OS handle and a partial allocation
    # unit. Read those few bytes instead. Never expose a read-only buffer
    # to PyTorch or allow an in-place operation to modify the source.
    if size >= 65536 and start % itemsize == 0:
        skip = start % mmap.ALLOCATIONGRANULARITY
        try:
            return mmap.mmap(stream.fileno(), length=skip + size, offset=start - skip,
                             access=mmap.ACCESS_COPY), skip
        except (OSError, ValueError):
            # E.g. network filesystems without support for private mappings.
            pass
    data = bytearray(size)
    stream.seek(start)
    if stream.readinto(data) != size:
        raise UserError("读取期间底模文件已变化，无法读取完整张量")
    return data, 0


class TensorViews(Index):
    def get_tensor(self, key):
        spec = self.info.tensors[key]
        shape = spec["shape"]
        dtype = _DTYPES.get(spec["dtype"])
        if dtype is None:
            raise UserError(f"无法直接读取该张量的精度 {key} {spec['dtype']}")
        start, end = spec["data_offsets"]
        elements = math.prod(shape)
        size = elements * dtype.itemsize
        if (type(start) is not int or type(end) is not int or start < 0 or end - start != size
                or end + self.info.offset > self.info.size):
            raise UserError(f"底模张量范围无效 {key}")
        if not elements:
            return torch.empty(shape, dtype=dtype, device="cpu")
        data, offset = _buffer(self.stream, start + self.info.offset, size, dtype.itemsize)
        # frombuffer retains the view until the last slice is released. This
        # includes split QKV and offloaded host tensors after the reader exits.
        return torch.frombuffer(data, dtype=dtype, count=elements, offset=offset).view(shape)
