"""Asynchronous MOSS checkpoint input storage. No autograd graph is held by the session."""
from dataclasses import dataclass
from weakref import ref

import torch

from .hardware import indexed_device


@dataclass
class _Saved:
    host: torch.Tensor
    ready: torch.cuda.Event | None
    previous: object
    staging: tuple | None = None


class ActivationTransfer:
    """Overlap D2H with forward and one reverse-order H2D with backward.

    Each tensor owns a pinned snapshot for its entire saved-tensor lifetime.
    Weak links are hints only. Any access order (including repeated unpack)
    remains correct and no completed graph can keep a staging buffer alive.
    """

    def __init__(self, device, *, min_bytes=1 << 20, emit=None):
        self.device = indexed_device(device)
        self.min_bytes = min_bytes
        self.emit = emit
        self.pageable = False
        self.write = torch.cuda.Stream(device=self.device)
        self.read = torch.cuda.Stream(device=self.device)
        self.calls = self.hits = self.bytes = self.reads = 0
        self.pending = self.last = None

    def begin(self):
        self.last = None

    def context(self):
        if self.pageable:
            return torch.autograd.graph.save_on_cpu(pin_memory=False)
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)

    def pack(self, tensor):
        if tensor.device != self.device or not tensor.numel() or tensor.layout != torch.strided:
            return tensor.detach()
        # FFN token slices have a gap between images. Even a tiny last slice
        # would otherwise keep the entire unsplit activation resident.
        sliced = tensor.ndim == 3 and tensor.stride(0) > tensor.size(1) * tensor.size(2)
        if not sliced and tensor.numel() * tensor.element_size() < self.min_bytes:
            return tensor.detach()
        if not self.pageable:
            try:
                host = torch.empty_like(tensor, device="cpu", pin_memory=True,
                                        memory_format=torch.contiguous_format)
            except (MemoryError, torch.cuda.OutOfMemoryError):
                self.pageable = True
                self.last = None
                if self.emit is not None:
                    self.emit("warning", message="锁页内存分配失败，后续激活改用普通内存同步卸载")
        if self.pageable:
            return _Saved(tensor.detach().cpu(), None, None)
        current = torch.cuda.current_stream(self.device)
        previous = self.last() if self.last else None
        self.write.wait_stream(current)
        with torch.cuda.stream(self.write):
            host.copy_(tensor.detach().contiguous(), non_blocking=True)
            tensor.record_stream(self.write)
            saved = _Saved(host, self.write.record_event(), self.last)
        if previous is not None:
            # Bound the number of unfinished writes without blocking the CPU.
            current.wait_event(previous.ready)
        self.last = ref(saved)
        self.calls += 1
        self.bytes += host.numel() * host.element_size()
        return saved

    def unpack(self, saved):
        if not isinstance(saved, _Saved):
            return saved
        self.reads += 1
        if saved.ready is None:
            return saved.host.to(self.device)
        current = torch.cuda.current_stream(self.device)
        if saved.staging is not None:
            result, event = saved.staging
            saved.staging = self.pending = None
            current.wait_event(event)
            result.record_stream(current)
            self.hits += 1
        else:
            current.wait_event(saved.ready)
            result = saved.host.to(self.device, non_blocking=True)
        previous = saved.previous() if saved.previous else None
        if previous is not None and not (self.pending and self.pending() is not None):
            self.read.wait_event(previous.ready)
            with torch.cuda.stream(self.read):
                next_input = previous.host.to(self.device, non_blocking=True)
                previous.staging = next_input, self.read.record_event()
            self.pending = ref(previous)
        return result

    def summary(self):
        return dict(used=self.hits, calls=self.reads, offloaded=self.calls, host_bytes=self.bytes,
                    fallbacks={"on_demand": self.reads - self.hits} if self.reads > self.hits else {})
