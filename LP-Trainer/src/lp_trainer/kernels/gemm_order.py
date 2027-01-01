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
