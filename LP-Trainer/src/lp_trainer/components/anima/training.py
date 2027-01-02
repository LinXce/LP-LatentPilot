"""Worker-only Anima memory placement and Euler flow previews."""

import torch

from ... import sampling
from ...kernels.registry import allows
from ...models import norm_rope
from ...models.cuda_ops import build_kernels
from ...models.paging import available_host_bytes, enable_prefetch
from ...models.quant import FrozenProjection
from ...models.qwen_vae import Images
from .. import checkpointing
from ..flow import FlowSession
from ..memory import device_space, place, prefetch_enabled, prefetch_window
from ..projection_policy import first_adapted
from .backbone import load_dit
from .memory import _attention_bytes, _block_bytes, _cache_plan
from .memory import _modulation_bytes as _modulation_bytes
from .memory import _retain as _retain
from .spec import BASE, TARGETS, path
from .tokens import CONTEXT_FLOOR

_MIB = 2**20


def sigmas(steps, shift):
    times = torch.linspace(1., 0., steps + 1)
    return shift * times / (1 + (shift - 1) * times)


def _preview_budget(sample, conditions, free, trainable):
    """A per-condition ceiling for one Euler trajectory, before VAE decoding."""
    if sample["steps"] < 2:
        return 0
    branches = 2 if sample["guidance"] > 1 else 1
    tokens = max((row.get("text_tokens", 0) for row in conditions.values()), default=0)
    rows = sample["height"] // 16 * (sample["width"] // 16) + max(CONTEXT_FLOOR, tokens)
    # Leave workspace for the largest prompt, projection scratch and possible
    # BF16 adapter copies. Never consume more than half the remaining slack.
    workspace = max(2048 * _MIB, 32 * rows * BASE.width * 2 + 512 * _MIB) + 2 * trainable
    return min(1024 * _MIB, max(0, free - workspace) // 2) // branches


class AnimaSession(FlowSession):
    def __init__(self, run, device):
        self.run, self.device = run, device
        cfg, plan = run.cfg, run.resources
        runtime = cfg["runtime"]
        dtype = torch.bfloat16 if cfg["training"]["precision"] == "bf16" else torch.float32
        mode = runtime["compute_mode"]
        fast = mode != "deterministic"
        int8 = mode == "fast_int8"
        kernels = build_kernels(device, int8, run.emit) if fast else None
        if kernels and allows(cfg, "norm_rope"):
            kernels = norm_rope.extend(kernels, device, run.emit)
            self.norm_usage = kernels.get("norm_usage")
        self.fused = bool(kernels)
        physical, free = device_space(device, runtime)
        self.offloaded, need = place(plan, runtime, free)
        self.initial_offload = self.offloaded
        first = first_adapted(cfg[run.adapter.id])
        retain = staging = False
        prefetch = pinned = keep = extra = modulation = partial = 0
        caching = fast and free is not None and not runtime.get("low_vram")
        if caching and prefetch_enabled(runtime):
            host, scales = available_host_bytes(), 13 * BASE.width * 4
            choice = self.pipeline_placement(plan, free, host, (self.offloaded, need))
            if choice:
                self.offloaded, need, prefetch, pinned, staging = choice
            else:
                prefetch, pinned, staging = prefetch_window(plan, self.offloaded, free, need, host, scales)
        eager = checkpointing.resolve(plan, runtime, free, need, prefetch)
        if eager:
            extra = eager
        elif caching:
            retain, keep, partial, modulation, extra = _cache_plan(
                plan, cfg, BASE.depth - first, free - need - prefetch)
        run.emit("memory_plan", **run.selection.ids, **plan, free_device_bytes=physical,
                 planning_device_bytes=free, selected_offload_blocks=self.offloaded, estimated_after_offload_bytes=need + extra + prefetch,
                 prefetch_device_bytes=prefetch, prefetch_host_bytes=pinned, staging=staging,
                 compute_mode=mode, retained_attention=retain, retained_blocks=keep, retention_bytes=extra,
                 modulation_bytes=modulation, retained_attention_blocks=partial)
        self.warn_memory(free, need)
        model = self.load_transformer(load_dit, dtype, self.offloaded)
        self.fused |= hasattr(self, "nvfp4_usage") or hasattr(self, "nf4_usage")
        self.model = model
        model.gradient_checkpointing = cfg["training"]["gradient_checkpointing"] and not eager
        model.activation_offload = runtime["activation_offload"]
        model.uncheckpointed_prefix = first + keep
        model.retain_attention = retain
        model.retained_attention_blocks = partial
        model.precompute_modulation = bool(modulation)
        self.activation_bytes = extra
        # Reduced keeps attention, halves the prefix and drops precomputed modulation.
        self.reduced_bytes = extra - modulation
        if partial:
            self.reduced_bytes = _attention_bytes(plan) * (partial // 2)
        if keep:
            self.reduced_bytes -= (keep - keep // 2) * _block_bytes(plan)
        self.first_adapted = first
        if fast:
            for block in model.blocks:
                block.fast = True
                block.self_attn.kernels = kernels
                if int8:
                    for proj in block.modules():
                        if isinstance(proj, FrozenProjection):
                            # Short prompts can have one row. Keep cross-attention
                            # K/V in BF16 compute even when stored in INT8.
                            if proj is not block.cross_attn.k_proj and proj is not block.cross_attn.v_proj:
                                proj.kernels = kernels
            active = False
            if prefetch:
                groups = [tuple(model.get_submodule(path(i, name)) for name in TARGETS["all"])
                          for i in range(self.offloaded)]
                active = enable_prefetch(model, self.offloaded, device, run.emit, groups=groups, staging=staging)
            staging = self.track_prefetch(active, first=first)
            run.emit("acceleration", compute_mode=mode, fused_kernels=self.fused,
                     prefetched_blocks=self.offloaded if active else 0, staging=staging and bool(active),
                     retained_attention=retain, retained_blocks=keep, retained_attention_blocks=partial)

    def activation_controls(self):
        from ..adaptive import Retention

        plan = Retention(self.activation_bytes, reduced_bytes=self.reduced_bytes)
        first = self.first_adapted
        model = self.model
        plan.track(model, "uncheckpointed_prefix", first, (first + model.uncheckpointed_prefix) // 2)
        plan.track_attention(model, full_blocks=BASE.depth - first if model.uncheckpointed_prefix == first else 0)
        # Precomputed modulation is only budgeted for the original checkpoint span.
        plan.track(model, "precompute_modulation", False, False)
        return plan

    def preview(self, reader, step, epoch):
        run, model = self.run, self.model
        try:
            if run.cfg["runtime"].get("low_vram"):
                model.preview_kv_budget = 0
            elif self.device.type == "cuda" and run.cfg["runtime"]["compute_mode"] != "deterministic":
                physical, free = device_space(self.device, run.cfg["runtime"])
                model.preview_kv_budget = _preview_budget(sampling.largest_sample(run.cfg["sample"]),
                                                          run.inputs["conditions"],
                                                          free, run.resources.get("trainable") or 0)
                run.emit("sample_memory", step=step, free_device_bytes=physical, planning_device_bytes=free,
                         kv_bytes_per_condition=model.preview_kv_budget)
            return sampling.preview(run, model, reader, self.device, step, epoch,
                                    image_factory=Images, schedule=sigmas)
        finally:
            model.preview_kv_budget = None
