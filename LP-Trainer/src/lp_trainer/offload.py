"""Host-backed training state for memory-first CUDA runs."""

from contextlib import closing, contextmanager
from dataclasses import dataclass, field

import torch

from .components.memory import UPDATE_BATCH_BYTES


@dataclass
class _Gradients:
    """Only one scalar per gradient remains on the training device."""

    tensors: dict = field(default_factory=dict)
    norms: dict = field(default_factory=dict)

    def total_norm(self, params):
        # Same dense L2 reductions as clip_grad_norm_, in parameter order,
        # independent of the (usually reversed) order of backward hooks.
        parts = [self.norms[p] for p in params if p in self.norms]
        if not parts:
            return torch.tensor(0.)
        norm = torch.linalg.vector_norm(torch.stack(parts), 2.)
        if not torch.isfinite(norm):
            raise RuntimeError("梯度总范数出现非有限值，已停止更新")
        return norm


class PagedUpdates:
    """Offload completed leaf gradients until their own optimizer batch.

    Copies and additions use the current training stream. A later microbatch
    restores its previous sum before adding the new contribution on the GPU,
    preserving CUDA accumulation order, dtype and short-batch weighting.
    """

    def __init__(self, emit, *, pin=True):
        self.emit = emit
        self.pin = pin

    @contextmanager
    def capture(self, params):
        saved = _Gradients()
        handles = []

        @torch.no_grad()
        def pack(p):
            grad = p.grad
            if grad is None:
                return
            host = saved.tensors.get(p)
            if host is None:
                try:
                    host = torch.empty_like(grad, device="cpu", pin_memory=self.pin and grad.is_cuda)
                except (MemoryError, RuntimeError):
                    if not self.pin or not grad.is_cuda:
                        raise
                    self.pin = False
                    self.emit("warning", message="梯度锁页内存不足，改用普通内存暂存梯度")
                    host = torch.empty_like(grad, device="cpu")
                saved.tensors[p] = host
            else:
                grad = host.to(p.device, non_blocking=self.pin).add_(grad)
            # A parameter may be absent from the last microbatch. Remember
            # the norm of its latest accumulated value, before clipping.
            saved.norms[p] = torch._foreach_norm([grad], 2.)[0]
            host.copy_(grad, non_blocking=self.pin)
            p.grad = None

        try:
            for param in dict.fromkeys(params):
                if param.requires_grad:
                    handles.append(param.register_post_accumulate_grad_hook(pack))
            yield saved
        finally:
            for handle in handles:
                handle.remove()

    @staticmethod
    def _batches(optimizer, params):
        # Preserve MatrixMuon's native shape grouping and batch boundaries.
        # Prodigy reduces statistics across these batches before updating weights.
        from .muon import MatrixMuon

        if isinstance(optimizer, MatrixMuon):
            yield from optimizer.batches(params)
            return
        batch, size = [], 0
        for param in params:
            if batch and size + param.nbytes > UPDATE_BATCH_BYTES:
                yield batch
                batch, size = [], 0
            batch.append(param)
            size += param.nbytes
        if batch:
            yield batch

    @staticmethod
    def _move(optimizer, batch, *, to_device):
        for param in batch:
            for key, value in optimizer.state.get(param, {}).items():
                # Keep scalar counters where the optimizer expects them. In
                # particular, fused AdamW uses CUDA counters and Lion uses CPU.
                # The tiny 8-bit codebooks are immutable and shared by all parameters.
                if isinstance(value, torch.Tensor) and value.ndim and key not in ("qmap1", "qmap2"):
                    optimizer.state[param][key] = (value.to(param.device, non_blocking=True)
                                                   if to_device else value.cpu())

    def _pages(self, optimizer, groups, saved, max_norm, norm):
        for group in groups:
            active = (p for p in group["params"] if p in saved.tensors)
            for batch in self._batches(optimizer, active):
                try:
                    for p in batch:
                        p.grad = saved.tensors.pop(p).to(p.device, non_blocking=self.pin)
                    torch.nn.utils.clip_grads_with_norm_(batch, max_norm, norm)
                    self._move(optimizer, batch, to_device=True)
                    yield group, batch
                    self._move(optimizer, batch, to_device=False)
                finally:
                    for p in batch:
                        p.grad = None

    @torch.no_grad()
    def step(self, optimizer, params, saved, max_norm, monitor=None):
        """Use a single validated global norm before modifying any parameter.

        Stage gradients and optimizer slots in the same small groups. Only
        LP's dense optimizers are supported. LR, EMA and monitoring are still
        computed once per update, outside the batch loop.
        """
        if monitor is not None:
            monitor.before(parked=saved.tensors, norms=saved.norms)
        norm = saved.total_norm(params)
        groups = optimizer.param_groups
        try:
            with closing(self._pages(optimizer, groups, saved, max_norm, norm)) as pages:
                if hasattr(optimizer, "step_pages"):
                    optimizer.step_pages(pages)
                else:
                    for group, batch in pages:
                        optimizer.param_groups = [{**group, "params": batch}]
                        optimizer.step()
        finally:
            optimizer.param_groups = groups
        return norm
