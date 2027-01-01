"""Two-slot lookahead for frozen INT8 joint blocks during single-GPU training."""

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
    def __init__(self, size, device, stream):
        self.data = torch.empty(size, device=device, dtype=torch.int8)
        self.data.record_stream(stream)
        self.ready = torch.cuda.Event()
        self.layer = None


class _Window:
    """One producer and one compute stream. The latter owns every borrowed view.

    No tensor from this window is saved by autograd. Reentrant reads during
    recomputation and dX reuse the current layer. Lookahead uses the observed
    order only as a hint: skips and changes in direction always check the slot.
    """

    def __init__(self, sources, device):
        self.sources = sources
        self.consumer = torch.cuda.current_stream(device)
        self.producer = torch.cuda.Stream(device=device)
        self.slots = [_Slot(sources[0].numel(), device, self.producer) for _ in range(2)]
        self.current = None

    def _enqueue(self, layer):
        slot = self.slots[layer % 2]
        if slot.layer != layer:
            # Do not overwrite a view still being consumed by a previous matmul.
            self.producer.wait_stream(self.consumer)
            slot.data.copy_(self.sources[layer], non_blocking=True)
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


def enable_prefetch(model, count, device, emit):
    """Install only after all pinned allocations and device slots succeeded."""
    if not count:
        return False
    groups = [tuple(model.layers[i].proj.values()) for i in range(count)]
    if not all(isinstance(p, FrozenProjection) and p.weight.device.type == "cpu"
               and p.weight.dtype == torch.int8 and p.scale is not None
               for group in groups for p in group):
        return False
    size = sum(p.weight.numel() for p in groups[0])
    if any(sum(p.weight.numel() for p in group) != size for group in groups):
        return False
    try:
        sources = [torch.empty(size, dtype=torch.int8, pin_memory=True) for _ in groups]
        window = _Window(sources, device)
        bindings = []
        for layer, (group, source) in enumerate(zip(groups, sources, strict=True)):
            offset = 0
            for p in group:
                view = source.narrow(0, offset, p.weight.numel()).view_as(p.weight)
                view.copy_(p.weight)
                bindings.append((p, view, p.scale.to(device), (window, layer, offset)))
                offset += view.numel()
    except (MemoryError, RuntimeError) as exc:
        emit("warning", message=f"无法分配权重预取缓冲（{type(exc).__name__}），继续按需换入")
        return False
    for p, weight, scale, page in bindings:
        p.weight, p.scale, p.page = weight, scale, page
    return True
