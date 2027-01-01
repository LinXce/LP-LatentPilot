"""Block-symmetric momentum storage. The current Muon direction never uses rounded new values."""

from contextlib import contextmanager

import torch
from torch.nn.functional import pad

from .optimizer_spec import MUON_BLOCK_SIZE


def _blocks(values):
    flat = values.flatten(1)
    tail = -flat.size(1) % MUON_BLOCK_SIZE
    if tail:
        flat = pad(flat, (0, tail))
    return flat.view(len(flat), -1, MUON_BLOCK_SIZE)


def quantize(values):
    """One FP32 scale per 32 elements, restarting at each matrix boundary."""
    blocks = _blocks(values)
    scales = blocks.abs().amax(-1).mul_(1. / 127)
    divisor = torch.where(scales == 0, 1., scales)
    codes = blocks.div(divisor.unsqueeze(-1)).round_().clamp_(-127, 127).to(torch.int8)
    return codes.flatten(1)[:, :values[0].numel()].view_as(values), scales


def dequantize(codes, scales):
    """Decode just the current batch. Never retain a full FP32 shadow."""
    values = _blocks(codes).float().mul_(scales.unsqueeze(-1))
    return values.flatten(1)[:, :codes[0].numel()].view_as(codes)


@contextmanager
def full_precision(device):
    """Do not let outer autocast or an accelerated matmul policy round FP32 NS to TF32."""
    previous = torch.get_float32_matmul_precision()
    try:
        if previous != "highest":
            torch.set_float32_matmul_precision("highest")
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        if previous != "highest":
            torch.set_float32_matmul_precision(previous)
