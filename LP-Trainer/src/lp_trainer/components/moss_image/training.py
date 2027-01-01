"""MOSS-only torch operations. Imported by the train worker, never by schema or plan."""

import torch

from ... import sampling
from ...kernels.ffn import chunk_limit, partition
from ...kernels.registry import allows
from ...models import norm_rope
from ...models.cuda_ops import build_kernels
from ...models.moss import Norm, load_dit
from ...models.paging import available_host_bytes, enable_prefetch
from ...models.quant import FrozenProjection
from ..flow import FlowSession
from ..memory import device_space
from .memory import (
    attention_bytes,
    balance,
    batch_headroom,
    gate_retention,
    place,
    prefetch_budget,
    projection_retention,
    retention,
)


class MossSession(FlowSession):
    def __init__(self, run, device):
        self.run, self.device = run, device
        cfg = run.cfg
        args, runtime = cfg["training"], cfg["runtime"]
        dtype = torch.bfloat16 if args["precision"] == "bf16" else torch.float32
        part = run.parts["transformer"]
        mode = runtime.get("compute_mode", "deterministic")
        int8 = mode == "fast_int8"
        self.retention_plan = run.resources
        if allows(cfg, "attention"):
            from ...kernels.attention import Attention

            self.attention_plan = Attention.for_run(cfg, device)
            rows = run.resources["microbatch_token_rows"]
            if (padded := self.attention_plan.query_rows(rows, run.resources.get("microbatch_items", 1))) > rows:
                self.retention_plan = dict(run.resources, attention_rows=padded)
        if allows(cfg, "nvfp4_backward"):
            from ...kernels import nvfp4

            self.nvfp4_plan = nvfp4.build(device)
        kernels = build_kernels(device, int8, run.emit) if mode != "deterministic" else None
        if kernels and allows(cfg, "norm_rope"):
            kernels = norm_rope.extend(kernels, device, run.emit)
        physical, free = device_space(device, runtime)
        self.offloaded, need = place(run.resources, runtime, free)
        prefetch, pinned, staging = 0, 0, False
        transfer = runtime.get("weight_prefetch", "auto")
        self.initial_offload = self.offloaded
        host = available_host_bytes() if free is not None and transfer != "off" else 0
        if (kernels and int8 and transfer != "off" and device.type == "cuda"
                and (transfer == "overlap" or torch.cuda.get_device_capability(device) == (12, 0))):
            self.offloaded, need = balance(self.retention_plan, cfg, part["config"], free, host, self.offloaded, need)
        if mode != "deterministic" and self.offloaded >= 2 and transfer != "off":
            prefetch, pinned, staging = prefetch_budget(run.resources, part["config"], free, need,
                                                       self.offloaded, host)
        retain, keep, extra = retention(self.retention_plan, cfg, part["config"], free,
                                        need + prefetch, fused=bool(kernels))
        # Splitting the FFN precludes retaining whole blocks. The attention
        # result is still useful and has its own independent, smaller budget.
        limit = chunk_limit(cfg)
        if keep and limit and run.resources["microbatch_token_rows"] > limit:
            retain, keep, extra = retention(self.retention_plan, cfg, part["config"], free,
                                            need + prefetch, fused=False)
        run.emit("memory_plan", **run.selection.ids, **run.resources, free_device_bytes=physical,
                 planning_device_bytes=free, selected_offload_blocks=self.offloaded, estimated_after_offload_bytes=need + extra + prefetch,
                 prefetch_device_bytes=prefetch, prefetch_host_bytes=pinned, staging=staging,
                 activation_headroom_bytes=batch_headroom(self.retention_plan, cfg, part["config"]),
                 compute_mode=mode, retained_attention=retain, retained_blocks=keep,
                 retention_bytes=extra)
        self.warn_memory(free, need)
        model = load_dit(part, device, dtype, self.offloaded, runtime["base_storage"],
                         accelerate_compression=mode != "deterministic", low_vram=runtime.get("low_vram", False))
        model.gradient_checkpointing = args["gradient_checkpointing"]
        model.activation_offload = runtime["activation_offload"]
        model.split_checkpoint = runtime.get("low_vram", False)
        self.model = model
        self.fused = kernels is not None
        if kernels is not None:
            from .policy import first_adapted
            first = first_adapted(cfg[run.adapter.id])
            model.uncheckpointed_prefix = first + keep
            model.retain_attention = retain
            for layer in model.layers:
                layer.kernels = kernels
                layer.attention_plan = getattr(self, "attention_plan", None)
                for child in layer.modules():
                    if isinstance(child, Norm):
                        child.fused = True
                    if int8 and isinstance(child, FrozenProjection):
                        child.kernels = kernels
        self._acceleration = None
        if mode != "deterministic":
            staged = prefetch and enable_prefetch(model, self.offloaded, device, run.emit, staging=staging)
            self.transfer_report = dict(initial_blocks=self.initial_offload, selected_blocks=self.offloaded,
                                        prefetched_blocks=self.offloaded if staged else 0,
                                        staging=bool(staged and staging))
            self._acceleration = dict(
                compute_mode=mode, fused_kernels=bool(kernels), initial_offload=self.initial_offload,
                prefetched_blocks=self.offloaded if staged else 0, staging=staging and bool(staged),
                retained_attention=retain, retained_blocks=keep, retention_bytes=extra,
            )

    def enable_training(self, *, preserve_rng):
        super().enable_training(preserve_rng=preserve_rng)
        info = self._acceleration
        if info is None:
            return
        # The placement estimate is an upper bound. Choose execution only after
        # the adapter and optional kernels are attached. Partial, sparse and
        # unsupported layouts keep the original whole-block checkpoints.
        run, model = self.run, self.model
        if plan := getattr(self, "nvfp4_plan", None):
            run.emit("nvfp4_backward", projections=plan.bind(model))
        keep = info["retained_blocks"]
        limit = chunk_limit(run.cfg) if not preserve_rng else 0
        if limit and partition(1, run.resources["microbatch_token_rows"], limit):
            from .policy import first_adapted

            model.ffn_chunk_rows = limit
            model.uncheckpointed_prefix = first_adapted(run.cfg["lora"])
            run.emit("ffn_chunks", rows=limit)
            keep = 0
            info["retained_blocks"] = 0
        dit = run.parts["transformer"]["config"]
        count, size = gate_retention(self.retention_plan, run.cfg, dit,
                                     keep, info["retention_bytes"])
        if count and not preserve_rng and model.retain_attention:
            from ...models.moss_ffn import can_retain_projections, eligible

            first = model.uncheckpointed_prefix - keep
            if all(eligible(model.layers[i]) for i in range(first, len(model.layers))):
                model.uncheckpointed_prefix = first
                model.cached_gates = count
                # The reduced plan keeps attention and the first half of the
                # gates, but no projections. Derive it before adding Q/K/V/O.
                gate_bytes = 4 * self.retention_plan["microbatch_token_rows"] * dit["ffn_dim"]
                self.reduced_bytes = size - (count - count // 2) * gate_bytes
                for i in range(first, first + count):
                    model.layers[i].proj["ffn_up_gate"].cache_rows = run.resources["microbatch_token_rows"]
                projections, total = projection_retention(
                    self.retention_plan, run.cfg, run.parts["transformer"]["config"],
                    count, size, info["retention_bytes"],
                )
                if projections and all(can_retain_projections(model.layers[i])
                                       for i in range(first, first + projections)):
                    for i in range(first, first + projections):
                        model.layers[i].retain_projections = True
                    size = total
                    info["retained_projections"] = projections
                info.update(retained_blocks=0, retention_bytes=size)
                run.emit("moss_ffn", cached_gates=count, split_down=len(model.layers) - first,
                         retention_bytes=size)
        run.emit("acceleration", **info, cached_gates=model.cached_gates)

    def activation_controls(self):
        from ..adaptive import Retention

        info = self._acceleration or {}
        model = self.model
        keep = info.get("retained_blocks", 0)
        first = model.uncheckpointed_prefix - keep
        total = info.get("retention_bytes", 0)
        reduced = getattr(self, "reduced_bytes", None)
        if keep and hasattr(self, "retention_plan"):
            dit = self.run.parts["transformer"]["config"]
            attention = attention_bytes(self.retention_plan, dit) * (dit["num_layers"] - first)
            reduced = attention + max(0, total - attention) * (keep // 2) // keep
        plan = Retention(total, reduced_bytes=reduced)
        plan.track(model, "uncheckpointed_prefix", first, first + keep // 2)
        plan.track(model, "retain_attention", False, model.retain_attention)
        gates = model.cached_gates
        plan.track(model, "cached_gates", 0, gates // 2)
        for i in range(gates):
            layer = model.layers[first + i]
            up = layer.proj["ffn_up_gate"]
            plan.track(up, "cache_rows", 0, up.cache_rows if i < gates // 2 else 0)
            plan.track(layer, "retain_projections", False, False)
        return plan

    def preview(self, reader, step, epoch):
        return sampling.preview(self.run, self.model, reader, self.device, step, epoch)
