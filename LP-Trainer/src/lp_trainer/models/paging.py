"""Two-slot lookahead for frozen floating-point and quantized transformer blocks during single-GPU training."""

import os
import sys

import torch

from .quant import FrozenProjection


def available_host_bytes():
    """Decline optional pinning if the host cannot report available memory."""
    try:
        if sys.platform == "win32":
            import ctypes as ct

            class Status(ct.Structure):
                _fields_ = [("size", ct.c_uint32), ("load", ct.c_uint32),
                            ("total", ct.c_uint64), ("available", ct.c_uint64),
                            ("other", ct.c_uint64 * 5)]

            status = Status()
            status.size = ct.sizeof(Status)
            if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
                return status.available
        elif sys.platform == "linux":
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        pass
    return 0


class _Slot:
    def __init__(self, size, device, stream, dtype, staging):
        self.host = torch.empty(size, dtype=dtype, pin_memory=True) if staging else None
        self.data = torch.empty(size, device=device, dtype=dtype)
        self.data.record_stream(stream)
        self.ready = torch.cuda.Event()
        self.layer = None


class _Window:
    """One producer and one compute stream. The latter owns every borrowed view.

    No tensor from this window is saved by autograd. Reentrant reads during
    recomputation and dX reuse the current layer. Lookahead uses the observed
    order only as a hint: skips and changes in direction always check the slot.
    """

    def __init__(self, sources, device, size, dtype, staging):
        self.sources = sources
        self.consumer = torch.cuda.current_stream(device)
        self.producer = torch.cuda.Stream(device=device)
        self.slots = [_Slot(size, device, self.producer, dtype, staging) for _ in range(2)]
        self.current = None

    def _enqueue(self, layer):
        slot = self.slots[layer % 2]
        if slot.layer != layer:
            source = self.sources[layer]
            if slot.host is not None:
                # CUDA must finish reading the previous staging batch before we
                # refill this slot. The other slot can still be used by compute.
                if slot.layer is not None:
                    slot.ready.synchronize()
                offset = 0
                for weight in source:
                    view = slot.host.narrow(0, offset, weight.numel()).view_as(weight)
                    view.copy_(weight)
                    offset += weight.numel()
                source = slot.host
            # Do not overwrite a view still being consumed by a previous matmul.
            self.producer.wait_stream(self.consumer)
            slot.data.copy_(source, non_blocking=True)
            slot.ready.record(self.producer)
            slot.layer = layer
        return slot

    def resolve(self, layer, offset, weight, device):
        if device.type != "cuda" or torch.cuda.current_stream(device) != self.consumer:
            return weight.to(device)
        if layer != self.current:
            direction = 1 if self.current is None or self.current < layer else -1
            with torch.cuda.stream(self.producer):
                slot = self._enqueue(layer)
                self.consumer.wait_event(slot.ready)
                future = layer + direction
                if 0 <= future < len(self.sources):
                    self._enqueue(future)
            self.current = layer
        buf = self.slots[layer % 2].data
        return buf.narrow(0, offset, weight.numel()).view_as(weight)


def enable_prefetch(model, count, device, emit, *, groups=None, staging=False):
    """Install only after all pinned allocations and device slots succeeded."""
    if not count:
        return False
    if groups is None:
        groups = [tuple(model.layers[i].proj.values()) for i in range(count)]
    else:
        groups = [tuple(group) for group in groups][:count]
        if len(groups) != count or not all(groups):
            return False
        if len({id(p) for g in groups for p in g}) != sum(map(len, groups)):
            return False
    if not groups or not all(groups) or not all(
        isinstance(p, FrozenProjection) and p.weight.device.type == "cpu"
        and p.relative is None and not p.embedding for group in groups for p in group
    ):
        return False
    dtype = groups[0][0].weight.dtype
    if dtype not in (torch.int8, torch.float8_e4m3fn, torch.bfloat16, torch.float16, torch.float32):
        return False
    scaled = dtype in (torch.int8, torch.float8_e4m3fn)
    if any(p.weight.dtype != dtype or (p.scale is not None) != scaled for group in groups for p in group):
        return False
    size = sum(p.weight.numel() for p in groups[0])
    if any(sum(p.weight.numel() for p in group) != size for group in groups):
        return False
    try:
        if staging:
            # Keep file-backed weights in place and cap locked RAM at two blocks.
            sources = [tuple(p.weight for p in group) for group in groups]
        else:
            sources = [torch.empty(size, dtype=dtype, pin_memory=True) for _ in groups]
        window = _Window(sources, device, size, dtype, staging)
        bindings = []
        for layer, (group, source) in enumerate(zip(groups, sources, strict=True)):
            offset = 0
            for p in group:
                view = p.weight
                if not staging:
                    view = source.narrow(0, offset, p.weight.numel()).view_as(p.weight)
                    view.copy_(p.weight)
                scale = p.scale.to(device) if p.scale is not None else None
                bindings.append((p, view, scale, (window, layer, offset)))
                offset += view.numel()
    except (MemoryError, RuntimeError) as exc:
        emit("warning", message=f"无法分配权重预取缓冲（{type(exc).__name__}），继续按需换入")
        return False
    for p, weight, scale, page in bindings:
        p.weight, p.scale, p.page = weight, scale, page
    return True
