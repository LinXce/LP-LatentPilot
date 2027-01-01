"""Two optional host slots shared by one compact text encoder, never by unrelated models."""

import torch

from ..host_memory import available_host_bytes
from .paging import _TransferBuffers

_MIB = 2**20
_SLOTS = 2


def capacity(free, host, source_bytes, largest):
    # Keep the compact mode's original path when either measurement is
    # missing. Reserve space for the expanded projection and model activations.
    spare = host - source_bytes - 2 * 2**30
    for size, margin in ((4 * _MIB, 512 * _MIB), (2 * _MIB, 256 * _MIB)):
        if spare >= size * _SLOTS and free >= margin + largest + size:
            return size
    return 0


class Staging:
    def __init__(self, size):
        self.size = size
        self.buffers = _TransferBuffers(size, _SLOTS)
        self.disabled = False

    def upload(self, w, r, device):
        # One copy and one event for the packed weights and their E4M3 scales.
        a, b = w.nbytes, r.nbytes
        buf, ready = self.buffers.next_slot()
        buf[:a].copy_(w.view(torch.uint8).view(-1))
        buf[a:a+b].copy_(r.view(torch.uint8).view(-1))
        try:
            tmp = buf[:a+b].to(device, non_blocking=True)
        except torch.cuda.OutOfMemoryError:
            # No kernel was launched. Retry just the unprocessed rows in the
            # smaller ordinary slices instead of submitting a second decode.
            self.disabled = True
            return None
        ready.record(torch.cuda.current_stream(device))
        return tmp[:a].view(w.dtype).view_as(w), tmp[a:].view(r.dtype).view_as(r)


def prepare(layers, device, runtime):
    if not runtime.get("low_vram") or runtime.get("weight_prefetch") == "off":
        return None
    active = [m for m in layers if m.low_vram and m.page is None and m.weight.device.type == "cpu"]
    if not active:
        return None
    source = sum(m.weight.nbytes + m.relative.nbytes for m in active)
    largest = max(2 * m.in_features * m.out_features for m in active)
    if largest <= 4 * _MIB:
        return None
    try:
        size = capacity(torch.cuda.mem_get_info(device)[0], available_host_bytes(), source, largest)
        if size:
            return Staging(size)
    except (MemoryError, RuntimeError, OSError):
        # Pinned storage is an optimization. Paged transfers remain valid.
        pass
    return None
