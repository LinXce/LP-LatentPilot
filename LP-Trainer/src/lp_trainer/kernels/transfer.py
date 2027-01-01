"""Overlap one frozen INT8 projection with computation in compact mode.

Never save a borrowed weight in an autograd context. Use an observed order only
as a prediction, never as authorization to return a different projection.
"""
from contextlib import contextmanager

import torch


class ProjectionStream:
    def __init__(self, weights, pool, device):
        self.weights, self.pool = weights, pool
        self.consumer = torch.cuda.current_stream(device)
        self.producer = torch.cuda.Stream(device=device)
        self.history = ()
        self.trace = self.pending = None
        self.requests = self.hits = self.copies = self.reused = self.misses = 0

    def _consume(self, index):
        if self.pending is None:
            return None
        candidate, value, ready = self.pending
        self.pending = None
        # All allocations belong to the compute stream. Even a miss must
        # wait before the allocator can reuse a producer's destination.
        if ready is not None:
            self.consumer.wait_event(ready)
        if candidate != index:
            self.misses += 1
            return None
        if ready is None:
            self.reused += 1
        else:
            self.hits += 1
        return value

    @contextmanager
    def batch(self):
        self.trace = []
        try:
            yield
            self.history = tuple(self.trace)
        finally:
            self.trace = None
            self._consume(None)

    def _predict(self, index, current, device):
        position = len(self.trace)
        if position >= 4096:
            return
        self.trace.append(index)
        if position + 1 >= len(self.history) or self.history[position] != index:
            return
        future = self.history[position + 1]
        if future == index:
            self.pending = index, current, None
            return
        source = self.weights[future]
        value = torch.empty_like(source, device=device)
        # Ensure no prior operation on the allocation stream still owns the
        # new destination. Only look one projection ahead, never a whole block.
        self.producer.wait_stream(self.consumer)
        with torch.cuda.stream(self.producer):
            ready = self.pool.upload(source, value)
        self.copies += 1
        self.pending = future, value, ready

    def resolve(self, index, offset, weight, device):
        if (self.trace is None or device.type != "cuda" or weight is not self.weights[index]
                or torch.cuda.current_stream(device) != self.consumer):
            return self.pool.resolve(index, offset, weight, device)
        self.requests += 1
        value = self._consume(index)
        if value is None:
            value = self.pool.resolve(index, offset, weight, device)
        self._predict(index, value, device)
        return value

    def summary(self):
        return dict(calls=self.requests, used=self.reused + self.hits, prefetched=self.copies,
                    hits=self.hits, reused=self.reused, discarded=self.misses,
                    max_bytes=max(w.nbytes for w in self.weights))


def install(model, device, plan, emit):
    from ..models.paging import _TransferBuffers
    from ..models.quant import FrozenProjection

    layers = [m for m in model.modules() if type(m) is FrozenProjection and m.page and m.kernels
              and m.weight.dtype == torch.int8 and m.weight.device.type == "cpu" and m.relative is None]
    if not layers:
        return None
    pool = layers[0].page[0]
    if (not isinstance(pool, _TransferBuffers) or len(pool.slots) < 2
            or any(m.page[0] is not pool for m in layers)):
        return None
    weights = [m.weight for m in layers]
    extra = max(w.nbytes for w in weights)
    free = torch.cuda.mem_get_info(device)[0]
    if free < plan["reserve_bytes"] + extra + 256 * 2**20:
        emit("kernel_fallback", operator="weight_prefetch", reason="budget")
        return None
    stream = ProjectionStream(weights, pool, device)
    for index, m in enumerate(layers):
        m.page = stream, index, 0
    emit("projection_prefetch", projections=len(layers), max_bytes=extra)
    return stream
