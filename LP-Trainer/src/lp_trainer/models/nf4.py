"""NormalFloat4 storage for frozen projections, no bitsandbytes runtime dependency.

64 values per block. One FP32 absolute maximum plus 32 bytes of codes.
The upper nibble comes first. Pad only a short final block in each row.
"""
from functools import lru_cache
from statistics import NormalDist

import torch
from torch.nn import functional as F

from ..files import UserError
from .quant import FrozenProjection


def normal_levels():
    # QLoRA's asymmetric normal quantiles leave one exact code for zero.
    normal = NormalDist()
    tail = .9677083
    peak = normal.inv_cdf(tail)

    def quantile(i, n):
        return normal.inv_cdf(.5 + (tail - .5) * i / n) / peak

    return tuple([-quantile(i, 7) for i in range(7, 0, -1)] + [quantile(i, 8) for i in range(9)])


@lru_cache(maxsize=8)
def tables(device):
    with torch.inference_mode(False):
        levels = torch.tensor(normal_levels(), device=device, dtype=torch.float32)
        return levels, (levels[1:] + levels[:-1]) * .5, torch.cartesian_prod(levels, levels)


def pack(source, destination, *, scratch_device=None):
    rows, width = source.shape
    groups = (width + 63) // 64
    pad = groups * 64 - width
    codes = torch.empty((rows, groups * 32), dtype=torch.uint8, device=destination)
    scales = torch.empty((rows, groups), dtype=torch.float32, device=destination)
    scratch = torch.device(scratch_device or destination)
    if scratch.type == "cuda" and scratch.index is None:
        scratch = torch.device("cuda", torch.cuda.current_device())
    boundaries = tables(scratch)[1]
    chunk = max(1, 2**22 // (groups * 64))
    for start in range(0, rows, chunk):
        take = slice(start, start + chunk)
        src = source[take].to(scratch).float()
        values = (F.pad(src, (0, pad)) if pad else src).reshape(-1, groups, 64)
        maximum = values.abs().amax(-1)
        scaled = values / maximum.masked_fill(maximum == 0, 1).unsqueeze(-1)
        indices = torch.bucketize(scaled, boundaries, out_int32=True).byte().flatten(1)
        codes[take].copy_(indices[:, 0::2] << 4 | indices[:, 1::2])
        scales[take].copy_(maximum)
        del src, values, maximum, scaled, indices
    if not torch.isfinite(scales).all():
        raise UserError("NF4 量化的底模投影含非有限数值")
    return codes, scales.view(torch.uint8)


def decode(data, block, width, dtype):
    scales = block.view(torch.float32).reshape(-1, 1)
    pairs = tables(data.device)[2]
    values = F.embedding(data.int(), pairs).reshape(-1, 64)
    return values.mul_(scales).reshape(data.size(0), -1)[:, :width].to(dtype)


class NF4Projection(FrozenProjection):
    def __init__(self, weight, block, width, dtype):
        if (weight.ndim != 2 or weight.dtype != torch.uint8 or block.dtype != torch.uint8
                or width <= 0 or weight.size(1) != (width + 63) // 64 * 32
                or block.shape != (weight.size(0), weight.size(1) // 8) or block.device != weight.device):
            raise UserError("NF4 投影形状或比例格式不正确")
        super().__init__(weight, dtype=dtype)
        self.register_buffer("block", block)
        self.in_features = width
        self.unpack = self.usage = None

    def decoded_rows(self, rows, device):
        data, block = self.weight[rows].to(device), self.block[rows].to(device)
        if data.ndim == 1:
            return decode(data[None, :], block[None, :], self.in_features, torch.float32)[0]
        return decode(data, block, self.in_features, torch.float32)

    def matrix(self, device, dtype):
        data = self.stored_weight(device)
        if self.page is not None:
            window, layer, offset = self.page
            block = window.resolve(layer, offset + self.weight.numel(), self.block, device)
        else:
            block = self.block.to(device)
        dense = torch.empty(self.out_features, self.in_features, device=device, dtype=dtype)
        if (self.unpack is not None and data.is_cuda and dtype == torch.bfloat16
                and self.in_features % 64 == 0 and data.numel() < 2**31
                and data.is_contiguous() and block.is_contiguous()
                and data.data_ptr() % 4 == block.data_ptr() % 4 == 0):
            from .nf4_decode import run

            run(self.unpack, data, block, dense)
            if self.training:
                self.usage.used += 1
            return dense
        if self.usage is not None and self.training:
            self.usage.skipped += 1
        chunk = max(1, 2**21 // self.in_features)
        for start in range(0, self.out_features, chunk):
            take = slice(start, start + chunk)
            dense[take].copy_(decode(data[take], block[take], self.in_features, dtype))
        return dense


def load_projection(source, where, dtype, *, scratch_device=None):
    data, block = pack(source, where, scratch_device=scratch_device)
    return NF4Projection(data, block, source.size(1), dtype)
