"""One private, host-only copy of verified frozen tensors for consecutive queued runs."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

from ..files import fingerprint
from .load_progress import CopyGuard, LoadStopped, building as building, current

_slot = ContextVar("lp_frozen_slot", default=None)
_RESERVE = 4 * 2**30


@contextmanager
def queued(slot, keep):
    token = _slot.set((slot, keep))
    try:
        yield
    finally:
        _slot.reset(token)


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
        from .nf4 import NF4Projection
        from .nvfp4_storage import PackedProjection
        from .quant import FrozenProjection

        self.clear()
        # Save format data only. A live module may have tables, a prefetch
        # window or native dispatch objects that belong to this run alone.
        if any(type(layer) not in (FrozenProjection, PackedProjection, NF4Projection) for layer in projections.values()):
            return
        raw = {}
        for k, layer in projections.items():
            buffers = layer.state_dict()
            if type(layer) is NF4Projection:
                if set(buffers) != {"weight", "block"}:
                    return
            elif type(layer) is PackedProjection:
                if set(buffers) != {"weight", "block", "factor"}:
                    return
            elif not buffers.keys() <= {"weight", "scale", "relative", "levels"}:
                return
            raw[k] = buffers, layer.rotation, layer.embedding, layer.compute_dtype, layer.in_features
        tensors = [*state.values(), *(t for row in raw.values() for t in row[0].values())]
        size = sum(t.nbytes for t in tensors)
        # Quantized offloaded projections already live in RAM. Retain their detached
        # storage in place and verify version counters before exposing it again.
        shared = any(t.is_cuda for t in tensors)
        need = sum(t.nbytes for t in tensors if not shared or t.is_cuda)
        if not size or not _enough(need):
            return

        guard = CopyGuard()

        def snapshot(items):
            result = {}
            for name, value in items.items():
                guard()
                host = value.detach().to("cpu", copy=not shared)
                result[name] = host, value.device, host._version
            return result

        try:
            saved = snapshot(state)
            layers = {k: (snapshot(buffers), *attrs) for k, (buffers, *attrs) in raw.items()}
            guard(finish=True)
            self.state, self.projections = saved, layers
            self.size, self.key = size, key
        except (MemoryError, RuntimeError):
            self.clear()

    def take(self, key, keep, placement=None):
        import torch

        from .nf4 import NF4Projection
        from .nvfp4_storage import PackedProjection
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

        guard = CopyGuard()

        def restore(items, target=None):
            tensors = {}
            for k, (v, device, _) in items.items():
                guard()
                dst = target or device
                tensors[k] = v.to(dst, copy=keep and dst.type == "cpu", non_blocking=dst.type == "cuda")
            return tensors

        def where(name, buffers):
            if placement is not None and ("scale" in buffers or "block" in buffers):
                return placement[0] if name.startswith(placement[1]) else placement[2]
            return None

        def layer(name, buffers, rotation, embedding, dtype, width):
            target = where(name, buffers)
            if "block" not in buffers:
                return FrozenProjection(**restore(buffers, target), rotation=rotation, embedding=embedding,
                                        dtype=dtype)
            if "factor" not in buffers:
                return NF4Projection(**restore(buffers, target), width=width, dtype=dtype)
            # Stored block scales are in logical row order. Validate them on
            # host before copying, avoiding per-layer GPU reductions and syncs.
            guard()
            dst = target or buffers["weight"][1]
            data = (restore(buffers, dst) if keep and dst.type == "cpu"
                    else {k: v for k, (v, _, _) in buffers.items()})
            projection = PackedProjection(data["weight"], block_scale=data["block"].view(torch.float8_e4m3fn),
                                          tensor_scale=data["factor"], dtype=dtype, logical=True)
            return projection.to(dst, non_blocking=dst.type == "cuda")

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
            state = restore(self.state)
            projections = {k: layer(k, *record) for k, record in self.projections.items()}
            guard(finish=True)
            return state, projections
        except LoadStopped:
            self.clear()
            raise
        except (MemoryError, RuntimeError, ValueError):
            self.reason = "无法还原冻结权重"
            self.clear()
            return None
        finally:
            if not keep:
                self.clear()


@contextmanager
def reuse(model, part, kind, device, dtype, on_cpu, storage, streamed, accelerated):
    run, context = current(), _slot.get()
    if kind != "transformer" or run is None or context is None or part is not run.parts["transformer"]:
        yield None
        return
    slot, keep = context
    placement = None
    counts = part.get("projection_formats") or {}
    if accelerated and (storage in ("int8", "fp8", "nvfp4", "nf4") or set(counts) == {"NVFP4"}):
        import torch

        if torch.device(device).type == "cuda":
            placement = torch.device("cpu"), on_cpu, torch.device(device)
    key = fingerprint([run.cfg["components"]["base_model"], type(model).__module__, type(model).__qualname__,
                       part, str(device), str(dtype), None if placement else on_cpu, storage, sorted(streamed), accelerated,
                       run.cfg["runtime"]["compute_mode"]])
    size = slot.size
    cached = slot.take(key, keep, placement)
    if cached is not None:
        run.emit("model_reuse", hit=True, size_bytes=size, retained_bytes=slot.size,
                 message=f"已复用相邻任务冻结底模 {size / 2**20:.1f} MiB"
                         + ("，不再保留副本" if not slot.size else ""))
        yield cached
        return
    state, projections = {}, {}
    yield state, projections
    started = perf_counter()
    if keep:
        slot.capture(key, state, projections)
    message = (f"已为下一任务暂存冻结底模 {slot.size / 2**20:.1f} MiB，复制用时 {perf_counter() - started:.2f} 秒"
               if slot.size else "按原流程加载底模")
    reason = slot.reason or ("当前格式或内存余量不适合复用" if not slot.size else "")
    run.emit("model_reuse", hit=False, size_bytes=slot.size, retained_bytes=slot.size,
             message=(reason + "，" if reason else "") + message)
