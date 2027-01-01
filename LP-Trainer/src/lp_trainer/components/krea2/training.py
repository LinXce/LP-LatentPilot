"""Krea 2 worker integration with LP flow training, paging and independent Euler previews."""

import math
import os

import torch

from ... import sampling
from ...models.cuda_ops import build_kernels
from ...models.paging import available_host_bytes, enable_prefetch
from ...models.quant import FrozenProjection
from ...models.qwen_vae import Images
from .. import checkpointing
from ..flow import FlowSession
from ..memory import device_space
from ..projection_policy import first_adapted
from .backbone import load_dit
from .memory import placement, retention
from .spec import PATHS, projection


def sigmas(steps, shift, image_tokens):
    """Krea RAW's resolution-aware flow schedule, with a positive manual multiplier."""
    factor = shift or math.exp(0.5 + (image_tokens - 256) * (1.15 - 0.5) / (6400 - 256))
    t = torch.linspace(1., 0., steps + 1, dtype=torch.float64)
    # Keep the endpoints exact even for a tiny positive manual shift.
    return ((factor * t) / ((1. - t) + factor * t)).float()


def _use_fused_blocks(mode, dtype, device):
    return (mode in ("fast_bf16", "fast_int8") and dtype == torch.bfloat16 and device.type == "cuda"
            and os.getenv("LP_KREA2_FUSED", "1") == "1")


class KreaSession(FlowSession):
    def __init__(self, run, device):
        self.run, self.device = run, device
        cfg = run.cfg
        runtime, train = cfg["runtime"], cfg["training"]
        dtype = torch.bfloat16 if train["precision"] == "bf16" else torch.float32
        mode = runtime["compute_mode"]
        kernels = build_kernels(device, True, run.emit) if mode == "fast_int8" else None
        self.fused = bool(kernels)
        physical, free = device_space(device, runtime)
        count, need, prefetch, pinned, staging = placement(run.resources, runtime, free, available_host_bytes())
        self.offloaded = count
        first = first_adapted(cfg[run.adapter.id])
        eager = checkpointing.resolve(run.resources, runtime, free, need, prefetch)
        retained, extra = (0, eager) if eager else retention(run.resources, cfg, first, (free or 0) - need - prefetch)
        run.emit("memory_plan", **run.selection.ids, **run.resources, free_device_bytes=physical,
                 planning_device_bytes=free, selected_offload_blocks=count, estimated_after_offload_bytes=need + prefetch + extra,
                 retained_attention_blocks=retained, retention_bytes=extra,
                 prefetch_device_bytes=prefetch, prefetch_host_bytes=pinned,
                 compute_mode=mode, staging=staging)
        self.warn_memory(free, need)
        model = load_dit(run.parts["transformer"], device, dtype, count, runtime["base_storage"],
                         accelerate_compression=mode != "deterministic", low_vram=runtime.get("low_vram", False))
        model.gradient_checkpointing = train["gradient_checkpointing"] and not eager
        model.activation_offload = runtime["activation_offload"]
        model.split_checkpoint = runtime.get("low_vram", False)
        model.first_adapted = first
        model.retained_attention_blocks = retained
        self.activation_bytes = extra
        if mode == "fast_bf16" and run.resources.get("nvfp4_projections"):
            from .nvfp4 import enable_fast_decode

            self.fused = enable_fast_decode(model, device, run.emit)
        if kernels is not None:
            for module in model.transformer_blocks.modules():
                if isinstance(module, FrozenProjection):
                    module.kernels = kernels
        blocks = False
        if _use_fused_blocks(mode, dtype, device):
            from . import fused

            blocks = fused.enable(model, device, run.emit)
            self.fused |= blocks
        staged = False
        if prefetch:
            groups = [tuple(model.get_submodule(projection(i, p)) for p in PATHS) for i in range(count)]
            staged = enable_prefetch(model, count, device, run.emit, groups=groups, staging=staging)
            staging = bool(staged and getattr(staged, "staging", staging))
        run.emit("acceleration", compute_mode=mode, fused_kernels=self.fused, krea2_fused_blocks=blocks,
                 prefetched_blocks=count if staged else 0, staging=staged and staging,
                 retained_attention_blocks=retained)
        self.model = model

    def activation_controls(self):
        from ..adaptive import Retention

        blocks = self.model.retained_attention_blocks
        reduced = blocks // 2
        plan = Retention(self.activation_bytes, reduced_bytes=self.activation_bytes // blocks * reduced if blocks else 0)
        plan.track(self.model, "retained_attention_blocks", 0, reduced)
        return plan

    def preview(self, reader, step, epoch):
        stride = self.run.component.stride

        def schedule_for(sample):
            tokens = (sample["width"] // stride) * (sample["height"] // stride)
            return lambda n, shift: sigmas(n, shift, tokens)

        return sampling.preview(self.run, self.model, reader, self.device, step, epoch,
                                image_factory=Images, schedule_for=schedule_for)
