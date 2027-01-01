"""MOSS-only torch operations. Imported by the train worker, never by schema or plan."""

import torch

from ... import sampling
from ...models import norm_rope
from ...models.cuda_ops import build_kernels
from ...models.moss import Norm, load_dit
from ...models.paging import available_host_bytes, enable_prefetch
from ...models.quant import FrozenProjection
from ..flow import FlowSession
from .memory import place, prefetch_budget, retention


class MossSession(FlowSession):
    def __init__(self, run, device):
        self.run, self.device = run, device
        cfg = run.cfg
        args, runtime = cfg["training"], cfg["runtime"]
        dtype = torch.bfloat16 if args["precision"] == "bf16" else torch.float32
        part = run.parts["transformer"]
        mode = runtime.get("compute_mode", "deterministic")
        int8 = mode == "fast_int8"
        kernels = build_kernels(device, int8, run.emit) if mode != "deterministic" else None
        if kernels and runtime.get("kernel_mode", "auto") != "legacy":
            kernels = norm_rope.extend(kernels, device, run.emit)
        free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else None
        self.offloaded, need = place(run.resources, runtime, free)
        prefetch, pinned, staging = 0, 0, False
        if mode != "deterministic" and self.offloaded >= 2:
            prefetch, pinned, staging = prefetch_budget(run.resources, part["config"], free, need,
                                                       self.offloaded, available_host_bytes())
        retain, keep, extra = retention(run.resources, cfg, part["config"], free,
                                        need + prefetch, fused=bool(kernels))
        run.emit("memory_plan", **run.selection.ids, **run.resources, free_device_bytes=free,
                 selected_offload_blocks=self.offloaded, estimated_after_offload_bytes=need + extra + prefetch,
                 prefetch_device_bytes=prefetch, prefetch_host_bytes=pinned, staging=staging,
                 compute_mode=mode, retained_attention=retain, retained_blocks=keep,
                 retention_bytes=extra)
        if free is not None and need > free:
            run.emit("warning", message="预计设备内存需求超过当前可用量。可减小批量或启用卸载，仍按配置继续")
        model = load_dit(part, device, dtype, self.offloaded, runtime["base_storage"],
                         accelerate_compression=mode != "deterministic")
        model.gradient_checkpointing = args["gradient_checkpointing"]
        model.activation_offload = runtime["activation_offload"]
        self.model = model
        self.fused = kernels is not None
        if kernels is not None:
            from .policy import first_adapted
            first = first_adapted(cfg[run.adapter.id])
            model.uncheckpointed_prefix = first + keep
            model.retain_attention = retain
            for layer in model.layers:
                layer.kernels = kernels
                for child in layer.modules():
                    if isinstance(child, Norm):
                        child.fused = True
                    if int8 and isinstance(child, FrozenProjection):
                        child.kernels = kernels
        if mode != "deterministic":
            staged = prefetch and enable_prefetch(model, self.offloaded, device, run.emit, staging=staging)
            run.emit("acceleration", compute_mode=mode, fused_kernels=bool(kernels),
                     prefetched_blocks=self.offloaded if staged else 0, staging=staging and bool(staged),
                     retained_attention=retain, retained_blocks=keep)

    def preview(self, reader, step, epoch):
        return sampling.preview(self.run, self.model, reader, self.device, step, epoch)
