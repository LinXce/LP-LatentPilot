"""One private, host-only copy of verified frozen tensors for consecutive queued runs."""

from contextlib import contextmanager
from contextvars import ContextVar

from ..files import fingerprint

_slot = ContextVar("lp_frozen_slot", default=None)
_build = ContextVar("lp_frozen_build", default=None)
_RESERVE = 4 * 2**30


@contextmanager
def queued(slot, keep):
    token = _slot.set((slot, keep))
    try:
        yield
    finally:
        _slot.reset(token)


@contextmanager
def building(run):
    token = _build.set(run)
    try:
        yield
    finally:
        _build.reset(token)


def _enough(size):
    from .paging import available_host_bytes

    return available_host_bytes() >= size + _RESERVE


def staging_preferred():
    slot = _slot.get()
    return bool(slot and slot[1] and slot[0].size)


class Slot:
    """Never retain a module, adapter, optimizer, CUDA context reference or autograd graph."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.key = None
        self.state = self.projections = None
        self.size = 0

    def capture(self, key, state, projections):
        from .quant import FrozenProjection

        self.clear()
        # Packed NVFP4 and future custom formats own additional decoding state.
        if any(type(layer) is not FrozenProjection for layer in projections.values()):
            return
        raw = {k: (dict(v.named_buffers()), v.rotation, v.embedding, v.compute_dtype)
               for k, v in projections.items()}
        tensors = [*state.values(), *(t for row in raw.values() for t in row[0].values())]
        size = sum(t.nbytes for t in tensors)
        # Quantized offloaded projections already live in RAM. Retain their detached
        # storage in place and verify version counters before exposing it again.
        shared = any(t.is_cuda for t in tensors)
        need = sum(t.nbytes for t in tensors if not shared or t.is_cuda)
        if not size or not _enough(need):
            return

        def snapshot(items):
            result = {}
            for name, value in items.items():
                host = value.detach().to("cpu", copy=not shared)
                result[name] = host, value.device, host._version
            return result

        try:
            self.state = snapshot(state)
            self.projections = {k: (snapshot(buffers), *attrs) for k, (buffers, *attrs) in raw.items()}
            self.size, self.key = size, key
        except (MemoryError, RuntimeError):
            self.clear()

    def take(self, key, keep, placement=None):
        from .quant import FrozenProjection

        self.reason = ""
        if self.key != key:
            self.reason = "底模或放置方案变化" if self.size else ""
            self.clear()
            return None
        if not _enough(0):
            self.reason = "系统可用内存少于 4 GiB"
            self.clear()
            return None

        def restore(items, target=None):
            return {k: v.to(target or device, copy=keep and (target or device).type == "cpu")
                    for k, (v, device, _) in items.items()}

        def where(name, buffers):
            if placement is not None and "scale" in buffers:
                return placement[0] if name.startswith(placement[1]) else placement[2]
            return None

        try:
            records = [self.state, *(row[0] for row in self.projections.values())]
            if any(v._version != version for items in records for v, _, version in items.values()):
                self.reason = "冻结张量已变化"
                self.clear()
                return None
            host = sum(v.nbytes for v, d, _ in self.state.values() if d.type == "cpu")
            host += sum(v.nbytes for k, (buffers, *_) in self.projections.items() for v, d, _ in buffers.values()
                        if (where(k, buffers) or d).type == "cpu")
            if keep and not _enough(host):
                self.reason = "内存不足以继续保留冻结副本"
                self.clear()
                return None
            return restore(self.state), {
                k: FrozenProjection(**restore(buffers, where(k, buffers)), rotation=r, embedding=e, dtype=dtype)
                for k, (buffers, r, e, dtype) in self.projections.items()
            }
        except (MemoryError, RuntimeError):
            self.reason = "无法还原冻结权重"
            self.clear()
            return None
        finally:
            if not keep:
                self.clear()


@contextmanager
def reuse(model, part, kind, device, dtype, on_cpu, storage, streamed, accelerated):
    run, context = _build.get(), _slot.get()
    if kind != "transformer" or run is None or context is None or part is not run.parts["transformer"]:
        yield None
        return
    slot, keep = context
    placement = None
    if accelerated and storage in ("int8", "fp8"):
        import torch

        if torch.device(device).type == "cuda":
            placement = torch.device("cpu"), on_cpu, torch.device(device)
    key = fingerprint([run.cfg["components"]["base_model"], type(model).__module__, type(model).__qualname__,
                       part, str(device), str(dtype), None if placement else on_cpu, storage, sorted(streamed), accelerated,
                       run.cfg["runtime"]["compute_mode"]])
    size = slot.size
    cached = slot.take(key, keep, placement)
    if cached is not None:
        run.emit("model_reuse", hit=True, size_bytes=size, message=f"已复用相邻任务冻结底模 {size / 2**20:.1f} MiB")
        yield cached
        return
    state, projections = {}, {}
    yield state, projections
    if keep:
        slot.capture(key, state, projections)
    message = "已为下一任务暂存冻结底模" if slot.size else "按原流程加载底模"
    reason = slot.reason or ("当前格式或内存余量不适合复用" if not slot.size else "")
    run.emit("model_reuse", hit=False, size_bytes=slot.size, message=(reason + "，" if reason else "") + message)
