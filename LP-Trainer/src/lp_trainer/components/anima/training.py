"""Worker-only Anima memory placement and Euler flow previews."""

import torch

from ... import sampling
from ...kernels.registry import allows
from ...models import norm_rope
from ...models.cuda_ops import build_kernels
from ...models.paging import available_host_bytes, enable_prefetch
from ...models.quant import FrozenProjection
from ...models.qwen_vae import Images
from ..adapters.base import uses_dropout
from ..flow import FlowSession
from ..memory import activation_budget, device_space, place, prefetch_window
from .backbone import load_dit
from .spec import BASE, TARGETS, path
from .tokens import CONTEXT_FLOOR

_MIB = 2**20


def sigmas(steps, shift):
    times = torch.linspace(1., 0., steps + 1)
    return shift * times / (1 + (shift - 1) * times)


def _retain(plan, cfg, depth, spare):
    """Keep SDPA outputs first, followed by as many whole blocks as affordable."""
    if not cfg["training"]["gradient_checkpointing"] or cfg["runtime"]["activation_offload"]:
        return False, 0, 0
    rows = plan["microbatch_token_rows"]
    # Each block has two attention operations plus their FP32 log normalizers.
    attention = 2 * rows * (2 * BASE.width + 4 * BASE.heads)
    budget = activation_budget(cfg["runtime"], spare)
    if budget < attention * depth:
        return False, 0, 0
    reserve = attention * depth
    keep = 0
    if (cfg["components"]["adapter"] == "lora" and not uses_dropout(cfg["lora"])
            and cfg["training"].get("adapter_precision") != "fp32"):
        # Conservative BF16 workspace for the three sublayers, MLP, norm,
        # attention, trainable projections, and materialized rotated heads.
        additional = 32 * rows * 2 * BASE.width
        keep = min(depth, (budget - reserve) // additional)
        reserve += additional * keep
    return True, keep, reserve


def _modulation_bytes(cfg, depth, spare):
    if (depth < 1 or not cfg["training"]["gradient_checkpointing"]
            or cfg["runtime"]["activation_offload"]):
        return 0
    # Three branches, each with shift, scale and residual gate, all BF16.
    cost = depth * cfg["training"]["batch_size"] * 3 * 3 * BASE.width * 2
    return cost if cost <= activation_budget(cfg["runtime"], spare) else 0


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
        opts = cfg[run.adapter.id]
        first = min(min(g.get("blocks", []), default=0) for g in opts.get("groups") or [opts])
        retain = staging = False
        prefetch = pinned = keep = extra = modulation = 0
        if fast and free is not None and not runtime.get("low_vram"):
            if runtime.get("weight_prefetch") != "off":
                prefetch, pinned, staging = prefetch_window(plan, self.offloaded, free, need,
                                                            available_host_bytes(), 13 * BASE.width * 4)
            retain, keep, extra = _retain(plan, cfg, BASE.depth - first, free - need - prefetch)
            remaining = activation_budget(runtime, free - need - prefetch) - extra
            modulation = _modulation_bytes(cfg, BASE.depth - first - keep, remaining + 256 * _MIB)
            extra += modulation
        run.emit("memory_plan", **run.selection.ids, **plan, free_device_bytes=physical,
                 planning_device_bytes=free, selected_offload_blocks=self.offloaded, estimated_after_offload_bytes=need + extra + prefetch,
                 prefetch_device_bytes=prefetch, prefetch_host_bytes=pinned, staging=staging,
                 compute_mode=mode, retained_attention=retain, retained_blocks=keep, retention_bytes=extra,
                 modulation_bytes=modulation)
        self.warn_memory(free, need)
        model = load_dit(run.parts["transformer"], device, dtype, self.offloaded, runtime["base_storage"],
                         accelerate_compression=fast, low_vram=runtime.get("low_vram", False))
        self.model = model
        model.gradient_checkpointing = cfg["training"]["gradient_checkpointing"]
        model.activation_offload = runtime["activation_offload"]
        model.uncheckpointed_prefix = first + keep
        model.retain_attention = retain
        model.precompute_modulation = bool(modulation)
        self.activation_bytes = extra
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
                staging = bool(active and getattr(active, "staging", staging))
            run.emit("acceleration", compute_mode=mode, fused_kernels=self.fused,
                     prefetched_blocks=self.offloaded if active else 0, staging=staging and bool(active),
                     retained_attention=retain, retained_blocks=keep)

    def activation_controls(self):
        from ..adaptive import Retention

        plan = Retention(self.activation_bytes)
        first = self.first_adapted
        model = self.model
        plan.track(model, "uncheckpointed_prefix", first, (first + model.uncheckpointed_prefix) // 2)
        plan.track(model, "retain_attention", False, model.retain_attention)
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
