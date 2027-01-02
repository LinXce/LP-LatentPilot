"""MOSS-only torch operations. Imported by the train worker, never by schema or plan."""

import torch

from ... import sampling
from ...kernels.ffn import chunk_limit, partition
from ...kernels.hardware import tuned_moss
from ...kernels.registry import allows
from ...models import norm_rope
from ...models.cuda_ops import build_kernels
from ...models.moss import Norm, load_dit
from ...models.paging import available_host_bytes, enable_prefetch
from ...models.quant import FrozenProjection
from .. import checkpointing, pipeline_plan
from ..flow import FlowSession
from ..memory import device_space, prefetch_enabled
from .memory import (
    attention_bytes,
    balance,
    batch_headroom,
    cache_plan,
    eager_prefix_bytes,
    gate_retention,
    place,
    prefetch_budget,
    projection_factor,
    projection_retention,
)
from .policy import first_adapted, max_rank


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
            count = run.resources.get("microbatch_items", 1)
            padded = self.attention_plan.query_rows(rows, count)
            if allows(cfg, "moss_single_attention"):
                from ...kernels.moss_attention import SingleAttention

                self.single_plan = self.attention_plan.single_plan = SingleAttention(device)
                if self.single_plan.kernels is None:
                    run.emit("kernel_fallback", operator="moss_single_attention", reason=self.single_plan.reason)
            if allows(cfg, "moss_flash_varlen") and count > 1:
                from ...kernels.flash_varlen import FlashVarlen

                self.flash_plan = self.attention_plan.flash_plan = FlashVarlen(device)
                self.flash_plan.reuse = allows(cfg, "moss_cache_policy")
            segmented = count > 1 and (self.attention_plan.variable_moss or
                                       bool(self.attention_plan.flash_plan and self.flash_plan.op))
            self.keep_caption_lengths = segmented
            if padded > rows or segmented:
                self.retention_plan = dict(run.resources, attention_rows=padded, segmented_attention=segmented)
        if allows(cfg, "nvfp4_backward"):
            from ...kernels import nvfp4

            self.nvfp4_plan = nvfp4.build(device)
        kernels = build_kernels(device, int8, run.emit) if mode != "deterministic" else None
        if kernels and allows(cfg, "norm_rope"):
            kernels = norm_rope.extend(kernels, device, run.emit)
            self.norm_usage = kernels.get("norm_usage")
        physical, free = device_space(device, runtime)
        self.offloaded, need = place(run.resources, runtime, free)
        prefetch, pinned, staging = 0, 0, False
        transfer = runtime.get("weight_prefetch", "auto") if prefetch_enabled(runtime) else "off"
        self.initial_offload = self.offloaded
        host = available_host_bytes() if free is not None and transfer != "off" else 0
        first = first_adapted(cfg[run.adapter.id])
        dit = part["config"]

        choice = kernels and self.pipeline_placement(self.retention_plan, free, host, (self.offloaded, need))
        if choice:
            self.offloaded, need, prefetch, pinned, staging = choice
        elif (kernels and int8 and transfer != "off" and device.type == "cuda"
                and not pipeline_plan.eligible(cfg, self.retention_plan)
                and (transfer == "overlap" or tuned_moss(torch.cuda.get_device_capability(device)))):
            self.offloaded, need = balance(self.retention_plan, cfg, part["config"], free, host, self.offloaded, need)
        if not choice and mode != "deterministic" and self.offloaded >= 2 and transfer != "off":
            prefetch, pinned, staging = prefetch_budget(run.resources, part["config"], free, need,
                                                       self.offloaded, host)
        eager = checkpointing.resolve(run.resources, runtime, free, need, prefetch, fused=bool(kernels))
        if eager or not kernels:
            retain, keep, partial, extra = False, 0, 0, eager
        else:
            retain, keep, partial, extra = cache_plan(self.retention_plan, cfg, dit, free, need + prefetch, first)
        headroom = batch_headroom(self.retention_plan, cfg, part["config"])
        run.emit("memory_plan", **run.selection.ids, **run.resources, free_device_bytes=physical,
                 planning_device_bytes=free, selected_offload_blocks=self.offloaded, estimated_after_offload_bytes=need + extra + prefetch,
                 prefetch_device_bytes=prefetch, prefetch_host_bytes=pinned, staging=staging,
                 activation_headroom_bytes=headroom, retained_attention_blocks=partial,
                 compute_mode=mode, retained_attention=retain, retained_blocks=keep,
                 retention_bytes=extra)
        self.warn_memory(free, need)
        model = self.load_transformer(load_dit, dtype, self.offloaded)
        model.gradient_checkpointing = args["gradient_checkpointing"] and not eager
        model.activation_offload = runtime["activation_offload"]
        model.split_checkpoint = runtime.get("low_vram", False)
        from ...models.moss_residual import configure
        from .observation import build

        configure(model, runtime)
        self.observation = model.observation = build(args)
        self.model = model
        self.fused = kernels is not None or hasattr(self, "nvfp4_usage") or hasattr(self, "nf4_usage")
        if getattr(self, "attention_plan", None):
            for layer in model.layers:
                layer.attention_plan = self.attention_plan
        if kernels is not None:
            model.uncheckpointed_prefix = first + keep
            model.retain_attention = retain
            model.retained_attention_blocks = partial
            for layer in model.layers:
                layer.kernels = kernels
                for child in layer.modules():
                    if isinstance(child, Norm):
                        child.fused = True
                    if int8 and isinstance(child, FrozenProjection):
                        child.kernels = kernels
        self._acceleration = None
        if mode != "deterministic":
            staged = prefetch and enable_prefetch(model, self.offloaded, device, run.emit, staging=staging)
            staging = self.track_prefetch(staged, first=first)
            self._acceleration = dict(
                compute_mode=mode, fused_kernels=self.fused, initial_offload=self.initial_offload,
                prefetched_blocks=self.offloaded if staged else 0, staging=staging and bool(staged),
                retained_attention=retain, retained_blocks=keep, retention_bytes=extra,
                retained_attention_blocks=partial,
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
        if allows(run.cfg, "async_activation_offload") and model.pin_checkpoints and model.gradient_checkpointing:
            from ...kernels.activation_transfer import ActivationTransfer

            # A pinned allocation may round up to twice the tensor size.
            if available_host_bytes() >= 2 * run.resources.get("checkpoint_host_bytes", 0) + 2 * 2**30:
                self.activation_plan = model.activation_transfer = ActivationTransfer(self.device, emit=run.emit)
            else:
                model.pin_checkpoints = False
                run.emit("warning", message="可用系统内存不足，激活改用普通内存同步卸载")
        boundary = ("moss_gate_gradient", "moss_frozen_ffn", "moss_residual_fusion")
        if selected := [key for key in boundary if allows(run.cfg, key)]:
            from ...kernels.moss_boundary import attach
            self.boundary_plans = attach(model, self.device, run.emit, selected)
        if allows(run.cfg, "moss_int8_split"):
            from ...kernels import moss_split

            self.split_plan = moss_split.enable(model, self.device, run.emit)
        if allows(run.cfg, "moss_input"):
            from ...kernels import moss_gate, moss_input

            self.input_plan = moss_input.enable(model, self.device, run.emit)
            self.gate_plan = moss_gate.enable(model, self.device, run.emit)
        if allows(run.cfg, "lora_down"):
            from ...kernels import lora_down

            self.down_plan = lora_down.enable(model, self.device, run.cfg["runtime"], run.emit)
        if plan := getattr(self, "nvfp4_plan", None):
            run.emit("nvfp4_backward", projections=plan.bind(model))
        keep = info["retained_blocks"]
        limit = chunk_limit(run.cfg) if not preserve_rng else 0
        if limit and partition(1, run.resources["microbatch_token_rows"], limit):
            model.ffn_chunk_rows = limit
            model.uncheckpointed_prefix = first_adapted(run.cfg["lora"])
            run.emit("ffn_chunks", rows=limit)
            keep = 0
            info["retained_blocks"] = 0
        dit = run.parts["transformer"]["config"]
        count, size = gate_retention(self.retention_plan, run.cfg, dit,
                                     keep, info["retention_bytes"])
        if (count or allows(run.cfg, "moss_cache_policy")) and not preserve_rng and model.retain_attention:
            from ...models.moss_ffn import can_retain_projections, eligible

            first = model.uncheckpointed_prefix - keep
            if all(eligible(model.layers[i]) for i in range(first, len(model.layers))):
                projections, total = projection_retention(
                    self.retention_plan, run.cfg, dit, count, size, info["retention_bytes"],
                )
                budget = self._replay_budget(first, dit, info["retention_bytes"])
                if not count and budget is None:
                    run.emit("acceleration", **info, cached_gates=0)
                    return
                model.uncheckpointed_prefix = first
                if budget is not None:
                    count, projections, total = budget.full.gates, budget.full.projections, budget.full.size
                    if hasattr(budget, "policy"):
                        self.projection_budget = budget
                        info.update(cache_policy=budget.policy, retained_qkv=budget.full.qkv,
                                    retained_output=budget.full.output)
                    self.reduced_bytes = budget.reduced.size
                    self.replay_budget = model.replay_budget = budget
                    info.update(compact_qkv=budget.compact, reduced_gates=budget.reduced.gates,
                                reduced_projections=budget.reduced.projections)
                else:
                    gate_bytes = 4 * self.retention_plan["microbatch_token_rows"] * dit["ffn_dim"]
                    self.reduced_bytes = size - (count - count // 2) * gate_bytes
                    if not all(can_retain_projections(model.layers[i]) for i in range(first, first + projections)):
                        projections, total = 0, size
                model.cached_gates = count
                for i in range(first, first + count):
                    model.layers[i].proj["ffn_up_gate"].cache_rows = run.resources["microbatch_token_rows"]
                if projections:
                    for i in range(first, first + projections):
                        model.layers[i].retain_projections = True
                    info["retained_projections"] = projections
                info.update(retained_blocks=0, retention_bytes=total)
                run.emit("moss_ffn", cached_gates=count, split_down=len(model.layers) - first,
                         retention_bytes=total)
        run.emit("acceleration", **info, cached_gates=model.cached_gates)

    def _replay_budget(self, first, dit, limit):
        """Use an actual-length plan only on the opted-in dense training path."""
        cfg = self.run.cfg
        runtime = cfg["runtime"]
        split = allows(cfg, "moss_cache_policy")
        if ((not split and (not runtime.get("adaptive_cache") or runtime.get("kernel_mode") != "experimental"))
                or runtime.get("low_vram") or not (factor := projection_factor(cfg, dit))):
            return None
        from ...models.moss_ffn import can_retain_projections, compact_qkv
        from .replay import ReplayBudget

        layers = tuple(self.model.layers)[first:]
        if not all(map(can_retain_projections, layers)):
            return None
        compact = (factor == 1 and self.retention_plan["microbatch_token_rows"] <= 65535
                   and all(map(compact_qkv, layers)))
        if split:
            from .memory import split_plan
            plan = split_plan(self.retention_plan, cfg, dit, limit, compact=compact)
            return plan if plan and plan.full.size else None
        rank = max_rank(cfg[self.run.adapter.id], dit["num_layers"])
        return ReplayBudget(self.retention_plan, dit, len(layers), rank, factor, limit, compact=compact)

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
            opts = self.run.cfg["lora"]
            if opts.get("dora"):
                # A grouped DoRA prefix can be more expensive than its suffix.
                reduced = attention + eager_prefix_bytes(self.retention_plan, opts, dit)[keep // 2]
            else:
                reduced = attention + max(0, total - attention) * (keep // 2) // keep
        partial = info.get("retained_attention_blocks", 0)
        if partial:
            reduced = total // partial * (partial // 2)
        plan = Retention(total, reduced_bytes=reduced)
        plan.track(model, "uncheckpointed_prefix", first, first + keep // 2)
        gates = model.cached_gates
        budget = getattr(self, "replay_budget", None)
        plan.track_attention(model, full_blocks=0 if gates or keep or budget else len(model.layers) - first)
        if budget:
            plan.track(budget, "level", 0, 1)
        reduced_gates = budget.reduced.gates if budget else gates // 2
        reduced_groups = budget.reduced.projections if budget else 0
        plan.track(model, "cached_gates", 0, reduced_gates)
        for i in range(max(gates, info.get("retained_projections", 0))):
            layer = model.layers[first + i]
            up = layer.proj["ffn_up_gate"]
            plan.track(up, "cache_rows", 0, up.cache_rows if i < reduced_gates else 0)
            plan.track(layer, "retain_projections", False, i < reduced_groups)
        return plan

    def preview(self, reader, step, epoch):
        return sampling.preview(self.run, self.model, reader, self.device, step, epoch)
