"""Bounded overlap of CPU EMA updates and downloads. No persistent device mirror."""
from collections import deque

import torch


class HostAverage:
    def __init__(self, groups, device, workspace):
        self.groups, self.device = groups, device
        self.stream = None
        self.pending = None
        self.overlaps = 0
        self.slots = [(slot, torch.cuda.Event()) for slot in workspace.unbind()]

    def defer(self, params, shadow, rate):
        """Fence this update before the next forward is submitted.

        The forward only reads parameters. The trainer drains the download
        before backward, any weight swap, or checkpoint access. Reuse the
        original two bounded host buffers, with no background Python thread.
        """
        if self.pending is not None:
            raise RuntimeError("previous EMA update has not been consumed")
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.pending = params, shadow, rate

    def finish(self, *, during_forward=False):
        if self.pending is None:
            return
        with torch.cuda.stream(self.stream):
            self.update(*self.pending)
        self.pending = None
        if during_forward:
            self.overlaps += 1

    @staticmethod
    def _apply(batch, shadow, rate):
        event, copies = batch
        event.synchronize()  # the one CPU read barrier for this entire group
        for key, buf in copies:
            shadow[key].lerp_(buf, rate)

    def update(self, params, shadow, rate):
        pending = deque()
        with torch.cuda.device(self.device):
            for index, group in enumerate(self.groups):
                if len(pending) == len(self.slots):
                    self._apply(pending.popleft(), shadow, rate)
                slot, ready = self.slots[index % len(self.slots)]
                copies = []
                for key, begin, end in group:
                    p = params[key]
                    cpu = slot[begin:end].view(p.shape)
                    cpu.copy_(p, non_blocking=True)
                    copies.append((key, cpu))
                ready.record()
                pending.append((ready, copies))
            while pending:
                self._apply(pending.popleft(), shadow, rate)


def build(params, device):
    from ..models.paging import available_host_bytes

    # At most two 8 MiB host allocations. Never split a tensor or use a
    # second GPU copy for EMA, even for a very large rank or a LoKr weight.
    capacity = 2**21
    if not params or available_host_bytes() < 2**31:
        return None
    groups, group, used = [], [], 0
    for key, p in params.items():
        if (not p.is_cuda or p.dtype != torch.float32 or not p.is_contiguous()
                or p.numel() > capacity or not p.numel()):
            return None
        if used + p.numel() > capacity:
            groups.append(group)
            group, used = [], 0
        group.append((key, used, used + p.numel()))
        used += p.numel()
    groups.append(group)
    try:
        workspace = torch.empty(min(2, len(groups)), capacity if len(groups) > 1 else used,
                                device="cpu", dtype=torch.float32, pin_memory=True)
    except (MemoryError, RuntimeError):
        return None
    return HostAverage(groups, device, workspace)
