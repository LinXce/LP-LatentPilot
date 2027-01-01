"""Move only independent frozen buffers between updates. The original placement is the ceiling."""

_MIB = 2**20


def _fields(module):
    """Keep tiny per-tensor/row scales, codebooks and decode tables local."""
    if getattr(module, "block", None) is not None:
        return "weight", "block"
    if getattr(module, "relative", None) is not None:
        return "weight", "relative"
    return ("weight",)


def _payload(buffers):
    for module in buffers:
        for name in _fields(module):
            yield module, name, getattr(module, name)


def groups(model):
    from ..models.nvfp4_storage import PackedProjection
    from ..models.quant import FrozenProjection

    def movable(m):
        if (type(m) not in (FrozenProjection, PackedProjection) or m.embedding or m.page is not None
                or not m.weight.is_cuda or m.weight.element_size() != 1):
            return False
        return all(v.device == m.weight.device and not v.requires_grad for _, _, v in _payload((m,)))

    seen = set()
    for name in ("layers", "blocks", "transformer_blocks"):
        blocks = getattr(model, name, ())
        if not len(blocks):
            continue
        for i, block in enumerate(blocks):
            buffers = tuple(m for m in block.modules() if id(m) not in seen and movable(m))
            if buffers:
                seen.update(map(id, buffers))
                yield i, buffers, sum(v.nbytes for _, _, v in _payload(buffers))
        break


class Residency:
    def __init__(self, candidates):
        self.candidates = candidates
        self.count = self.stable = self.peak = self.moves = 0

    def rebalance(self, reading, budget, device, *, forecast):
        """Cover a predicted deficit in a single update boundary, restore one at a time."""
        changes = []
        remaining = reading.shortfall(budget)
        while True:
            change = self.adjust(reading, budget, device)
            if not change:
                break
            changes.append(change)
            _, size, released = change
            remaining -= size
            # Live pressure may come from inactive allocator blocks. Re-read
            # the driver after one release instead of moving the entire model.
            if not forecast or not released or remaining <= 0 or size <= 0:
                break
        return changes

    def adjust(self, reading, budget, device):
        """Commit one independent block. Restore only after three generous readings."""
        from ..models.paging import available_host_bytes

        pressure = reading.pressured(budget)
        if pressure:
            self.stable = 0
            if self.count >= len(self.candidates):
                return
            index, buffers, size = self.candidates[self.count]
            if available_host_bytes() < size + 2 * 2**30:
                return
        elif self.count:
            index, buffers, size = self.candidates[self.count - 1]
            room = reading.free > size + 1024 * _MIB and (not budget or budget - reading.reserved > size + 512 * _MIB)
            self.stable = self.stable + 1 if room else 0
            if self.stable < 3:
                return
            self.stable = 0
        else:
            return
        try:
            # Commit the new locations only when the entire block fits.
            target = "cpu" if pressure else device
            moved = [(m, name, v.to(target)) for m, name, v in _payload(buffers)]
        except (MemoryError, RuntimeError):
            return
        for module, name, value in moved:
            setattr(module, name, value)
        self.count += 1 if pressure else -1
        self.peak = max(self.count, self.peak)
        self.moves += 1
        return index, size, pressure


def create(runtime, session):
    if not runtime.get("auto_offload") or not hasattr(session, "model"):
        return None
    candidates = list(groups(session.model))
    return Residency(candidates) if candidates else None
