"""MOSS INT8 tile order. Only inspect static device properties, never live free memory."""
from functools import lru_cache
from typing import NamedTuple

import torch


class Hardware(NamedTuple):
    sm: int
    l2: int
    blocks: int


def hardware(device):
    try:
        props = torch.cuda.get_device_properties(device)
        sm = props.multi_processor_count
        l2 = props.L2_cache_size
        shared = props.shared_memory_per_multiprocessor
        if all(type(v) is int and v > 0 for v in (sm, l2, shared)) and shared >= 48 * 1024:
            # Three pipeline stages reserve 48 KiB per CTA. This is an upper
            # bound for the working-set estimate, not an occupancy guarantee.
            return Hardware(sm, l2, sm * min(2, shared // (48 * 1024)))
    except torch.cuda.OutOfMemoryError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return None


def gradient_rows(hw):
    """dY for MOSS up/gate. Align a chunk to complete waves of the 128² tile."""
    if not hw:
        return 0
    # The calibrated SM120 has 84 SMs, 2 resident CTAs per SM and 24
    # columns. Two waves use 14 token tiles and 28 MiB of gradient codes.
    # Other layouts keep the existing single product until measured.
    if hw.sm != 84 or hw.blocks != 168:
        return 0
    return 2 * hw.blocks // (3072 // 128) * 128


@lru_cache(maxsize=128)
def group_size(hw, tiles, inner, cols):
    # The 8192/16384-output projections reuse too many distinct weight tiles
    # across slabs. Keep the original order for these and for untested shapes.
    if cols != 3072 or inner not in (3072, 8192, 16384):
        return 0
    columns = cols // 128
    # Fill a wave across the columns and round up to a power of two.
    group = 1 << ((hw.blocks - 1) // columns).bit_length()
    if group > 16 or tiles < 4 * group:
        return 0
    # Wide reductions benefit once the activation no longer fits. Q/K/V/O
    # also benefit when a long sequence and BF16 output displace each other.
    if tiles * 128 * inner <= hw.l2 and not (
            inner == 3072 and tiles >= 8 * group and tiles * 128 * (inner + 2 * cols) > hw.l2):
        return 0
    # Require space for both INT8 operands and the active BF16 output tiles.
    live_cols = min(columns, (hw.blocks + group - 1) // group)
    slab = (group + live_cols) * 128 * inner + hw.blocks * 128 * 128 * 2
    return group if slab <= hw.l2 else 0


@lru_cache(maxsize=256)
def token_group(hw, tiles, inner, cols):
    """Minimize per-wave operand traffic for the *current* joint sequence.

    The tensor-core reduction and epilogue stay the same. A partial last slab
    wastes scheduling slots, so count its empty tiles too. Leave headroom for
    streamed weights and adapter reads in the shared L2.
    """
    if (not hw or not hw.blocks or tiles < 8 or cols not in (3072, 8192, 16384)
            or inner not in (3072, 8192, 16384)):
        return 0
    columns = cols // 128
    if tiles * 128 * (inner + 2 * cols) + cols * inner <= hw.l2:
        return 0
    choice = None
    for group in (2, 4, 6, 8, 10, 12, 14, 16):
        if group * 2 > tiles or group * columns < hw.blocks:
            continue
        live = group + (hw.blocks + group - 1) // group
        slab = live * 128 * inner + hw.blocks * 128 * 128 * 2
        if slab * 8 > hw.l2 * 7:
            continue
        score = (live * (tiles + (-tiles % group)), slab, group)
        if choice is None or score < choice:
            choice = score
    return choice[-1] if choice else 0


class TokenOrder:
    def __init__(self, hw):
        self.hardware = hw
        self.selected = {}
        self.calls = self.used = 0

    def record(self, rows, inner, cols, group):
        self.calls += 1
        if group:
            self.used += 1
            bucket = 1 << (rows - 1).bit_length()
            key = f"m<={bucket}:k{inner}:n{cols}:g{group}"
            self.selected[key] = self.selected.get(key, 0) + 1

    def summary(self):
        return dict(calls=self.calls, used=self.used, groups=dict(self.selected),
                    sm=self.hardware.sm, l2_bytes=self.hardware.l2)
