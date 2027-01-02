"""Bounded CPU staging and optional GPU lookahead for frozen projections."""

import torch

from ..host_memory import available_host_bytes as available_host_bytes
from .quant import FrozenProjection


class _TransferBuffers:
    """Reuse a small host-only ring. A slot is writable after its H2D copy,
    independently of the lifetime of the returned CUDA tensor.
    """

    def __init__(self, capacity, count):
        self.slots = [(torch.empty(capacity, dtype=torch.uint8, pin_memory=True), torch.cuda.Event())
                      for _ in range(count)]
        self.cursor = 0

    def resolve(self, layer, offset, weight, device):
        if device.type != "cuda":
            return weight.to(device)
        if weight.nbytes > self.slots[0][0].numel():
            # A caller outside the compact decoder can request a whole
            # matrix. Never reinterpret a partial slot as the full weight.
            return weight.to(device, non_blocking=True)
        result = torch.empty_like(weight, device=device)
        self.upload(weight, result)
        return result

    def next_slot(self):
        """Acquire one completed host slot. The caller records its event after upload."""
        buf, ready = self.slots[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.slots)
        if not ready.query():
            ready.synchronize()
        return buf, ready

    def upload(self, weight, result):
        buf, ready = self.next_slot()
        source = buf[:weight.nbytes].view(weight.dtype).view_as(weight)
        source.copy_(weight)
        result.copy_(source, non_blocking=True)
        ready.record(torch.cuda.current_stream(result.device))
        return ready


def _direct_buffers(projections, spare, emit):
    largest = max((p.direct_transfer_size() for p in projections), default=0)
    if not largest:
        return None, 0
    # The pinned allocator rounds up to a power of two. Use that actual
    # cost, leaving room for activations, the optimizer, and the OS. Never
    # duplicate the full base model in pinned RAM, even on a large host.
    capacity = 1 << (largest - 1).bit_length()
    count = min(3, min(256 * 2**20, spare) // capacity)
    if count < 2:
        return None, 0
    try:
        return _TransferBuffers(capacity, count), count * capacity
    except (MemoryError, RuntimeError):
        emit("warning", message="可用锁页内存不足，使用普通内存按需换入")
        return None, 0


def enable_direct(model, device, plan, emit):
    """One projection at a time. No resident device window or speculative copy."""
    projections = [m for m in model.modules() if isinstance(m, FrozenProjection)
                   and m.weight.device.type == "cpu" and not m.embedding]
    # Leave room for allocations needed later. Prefer pageable activations
    # when the working set, including the mapped weights, may pressure RAM.
    spare = (available_host_bytes() - 2 * plan.get("checkpoint_host_bytes", 0)
             - plan.get("optimizer_bytes", 0) - plan.get("ema_bytes", 0)
             - 2 * plan.get("trainable_bytes", 0) - 2 * 2**30)
    window, pinned = _direct_buffers(projections, spare, emit)
    checkpoint_budget = pinned + plan.get("projection_host_bytes", 0) + plan.get("conditioning_host_bytes", 0)
    pin_checkpoints = window is not None and spare >= checkpoint_budget
    scale_bytes = 0
    for p in projections:
        p.low_vram = True
        if p.scale is not None and p.relative is None:
            p.scale = p.scale.to(device)
            scale_bytes += p.scale.nbytes
        if window is not None:
            p.page = (window, 0, 0)
    emit("low_vram", projections=len(projections), pinned_bytes=pinned, scale_bytes=scale_bytes,
         pin_checkpoints=pin_checkpoints,
         conditioning_host_bytes=plan.get("conditioning_host_bytes", 0),
         checkpoint_host_bytes=plan.get("checkpoint_host_bytes", 0),
         gradient_host_bytes=plan.get("gradient_host_bytes", 0),
         optimizer_host_bytes=plan.get("optimizer_host_bytes", 0))
    return pin_checkpoints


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
        self.resident = {}
        self.streamed = len(sources)
        self.promotions = 0
        self.staging = staging
        self.current = None
        self.prefix = 0
        self.batch_active = False
        self.profile = None
        self.copies = self.requests = self.hits = self.primed = self.batches = 0

    @property
    def block_bytes(self):
        return self.slots[0].data.nbytes

    def resize(self, depth, resident):
        """Change the lookahead or retain a hot suffix only between updates.

        Keep host bindings immutable. A failed allocation cannot leave a
        half-moved block or orphan its scales. The copies and every borrowed
        view of the suffix live on the same compute stream.
        """
        device = self.consumer.device
        if (self.staging or self.batch_active or torch.cuda.current_stream(device) != self.consumer
                or depth not in (2, 3) or not 0 <= resident <= len(self.sources) - depth):
            return False
        first = len(self.sources) - resident
        data = self.slots[0].data
        slots = self.slots[:depth]
        kept = {}
        with torch.no_grad():
            try:
                if len(slots) < depth:
                    slots.append(_Slot(data.numel(), device, self.producer, data.dtype, False))
                for i in range(first, len(self.sources)):
                    kept[i] = (self.resident[i] if i in self.resident
                               else self.sources[i].to(device, non_blocking=True, copy=True))
            except (MemoryError, torch.cuda.OutOfMemoryError):
                return False
        self.promotions += sum(i not in self.resident for i in kept)
        self.slots, self.resident, self.streamed = slots, kept, first
        # Recheck layer IDs after the modulo changed. Slots record their
        # producer stream so a removed buffer can finish its outstanding DMA.
        self.current = None
        return True

    def configure(self, first, *, profile=False):
        # Only an immutable, fully pinned host copy may outlive a microbatch.
        # Staging slots need CPU refilling, which would stall the optimizer.
        if self.slots[0].host is None and 0 < first < len(self.sources):
            self.prefix = first
        if profile:
            from ..kernels.profile import TransferProfile

            self.profile = TransferProfile()

    def begin_batch(self):
        self.batch_active = True
        if self.profile:
            self.profile.begin(self.batches)

    def end_batch(self, more):
        """All backward uses have been submitted. Never overwrite a live borrowed view."""
        self.batch_active = False
        self.batches += 1
        if self.prefix and more and torch.cuda.current_stream(self.consumer.device) == self.consumer:
            # The producer waits for the final dX before reusing a slot.
            self.current = None
            before = self.copies
            with torch.cuda.stream(self.producer):
                for layer in range(len(self.slots)):
                    self._enqueue(layer)
            self.primed += self.copies - before
        if self.profile:
            self.profile.end()

    def summary(self):
        transfers = self.copies + self.promotions
        out = dict(copies=transfers, copy_bytes=transfers * self.block_bytes,
                   layer_requests=self.requests, slot_hits=self.hits, primed=self.primed,
                   microbatches=self.batches, window_slots=len(self.slots), streaming_blocks=self.streamed,
                   retained_blocks=len(self.resident), retained_copy_bytes=self.promotions * self.block_bytes)
        if self.profile:
            out.update(self.profile.summary())
        return out

    def _enqueue(self, layer):
        slot = self.slots[layer % len(self.slots)]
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
            timing = self.profile and self.profile.start("copy", self.producer)
            slot.data.copy_(source, non_blocking=True)
            if timing:
                timing.record(self.producer)
            slot.ready.record(self.producer)
            self.copies += 1
            slot.layer = layer
        return slot

    def resolve(self, layer, offset, weight, device):
        if device.type != "cuda" or torch.cuda.current_stream(device) != self.consumer:
            return weight.to(device)
        if layer >= self.streamed:
            return self.resident[layer].narrow(0, offset, weight.numel()).view_as(weight)
        depth = len(self.slots)
        if layer != self.current:
            direction = 1 if self.current is None or self.current < layer or layer == 0 else -1
            self.requests += 1
            self.hits += self.slots[layer % depth].layer == layer
            with torch.cuda.stream(self.producer):
                slot = self._enqueue(layer)
                timing = self.profile and self.profile.start("wait", self.consumer)
                self.consumer.wait_event(slot.ready)
                if timing:
                    timing.record(self.consumer)
                lower = self.prefix if self.batch_active and direction < 0 else 0
                for ahead in range(1, depth):
                    future = layer + direction * ahead
                    if not lower <= future < self.streamed:
                        break
                    self._enqueue(future)
            self.current = layer
        buf = self.slots[layer % depth].data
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
    packed = dtype == torch.uint8
    if packed:
        from .nf4 import NF4Projection
        from .nvfp4_storage import PackedProjection

        if not all(isinstance(p, (PackedProjection, NF4Projection)) and p.block.device.type == "cpu"
                   and p.block.dtype == torch.uint8 and p.block.numel() * 8 == p.weight.numel()
                   for group in groups for p in group):
            return False
    elif dtype not in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16, torch.float16, torch.float32):
        return False
    scaled = dtype in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2)
    if any(p.weight.dtype != dtype or (p.scale is not None) != scaled for group in groups for p in group):
        return False
    # Store each group scale array immediately after its packed weight.
    # The same layer slot and CUDA event protect both for the entire GEMM.
    if packed:
        pieces = [tuple(t for p in group for t in (p.weight, p.block)) for group in groups]
    else:
        pieces = [tuple(p.weight for p in group) for group in groups]
    size = sum(t.numel() for t in pieces[0])
    if any(sum(t.numel() for t in group) != size for group in pieces):
        return False
    # A queued task may just have retained its frozen weights for the next run.
    # Recheck the actual room before locking an entire second copy into RAM.
    from ..components.memory import locked_capacity
    from .frozen_reuse import staging_preferred

    slot = locked_capacity(size * dtype.itemsize)
    spare = available_host_bytes() - 2 * 2**30
    if spare < 2 * slot:
        emit("warning", message="系统内存不足以预取两个块，继续按需换入")
        return False
    if not staging and (staging_preferred() or count * slot > spare):
        staging = True
        emit("memory_staging", message="为系统内存保留空间，权重预取改用两个暂存块")
    try:
        if staging:
            # Keep file-backed weights in place and cap locked RAM at two blocks.
            sources = pieces
        else:
            sources = [torch.empty(size, dtype=dtype, pin_memory=True) for _ in groups]
        window = _Window(sources, device, size, dtype, staging)
        bindings = []
        for layer, (group, source) in enumerate(zip(groups, sources, strict=True)):
            offset = 0
            for p in group:
                view = p.weight
                block = p.block if packed else None
                if not staging:
                    view = source.narrow(0, offset, p.weight.numel()).view_as(p.weight)
                    view.copy_(p.weight)
                    if packed:
                        block = source.narrow(0, offset + view.numel(), p.block.numel()).view_as(p.block)
                        block.copy_(p.block)
                scale = p.scale.to(device) if p.scale is not None else None
                bindings.append((p, view, scale, block, (window, layer, offset)))
                offset += view.numel() + (block.numel() if packed else 0)
    except (MemoryError, RuntimeError) as exc:
        emit("warning", message=f"无法分配权重预取缓冲（{type(exc).__name__}），继续按需换入")
        return False
    for p, weight, scale, block, page in bindings:
        p.weight, p.scale, p.page = weight, scale, page
        if packed:
            p.block = block
    return window
