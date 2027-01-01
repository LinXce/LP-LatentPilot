"""MOSS-only torch operations. Imported by the train worker, never by schema or plan."""

import torch

from ... import objectives, sampling
from ...data.batches import batch
from ...models.cuda_ops import build_kernels
from ...models.moss import Norm, load_dit
from ...models.paging import available_host_bytes, enable_prefetch
from ...models.quant import FrozenProjection
from .memory import place, prefetch_budget, retention


class MossSession:
    def __init__(self, run, device):
        self.run, self.device = run, device
        cfg = run.cfg
        args, runtime = cfg["training"], cfg["runtime"]
        dtype = torch.bfloat16 if args["precision"] == "bf16" else torch.float32
        part = run.parts["transformer"]
        mode = runtime.get("compute_mode", "deterministic")
        int8 = mode == "fast_int8"
        kernels = build_kernels(device, int8, run.emit) if mode != "deterministic" else None
        free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else None
        self.offloaded, need = place(run.resources, runtime, free)
        prefetch, pinned = 0, 0
        if mode == "fast_int8" and self.offloaded >= 2:
            prefetch, pinned = prefetch_budget(run.resources, part["config"], free, need,
                                                self.offloaded, available_host_bytes())
        retain, keep, extra = retention(run.resources, cfg, part["config"], free,
                                        need + prefetch, fused=bool(kernels))
        run.emit("memory_plan", **run.selection.ids, **run.resources, free_device_bytes=free,
                 selected_offload_blocks=self.offloaded, estimated_after_offload_bytes=need + extra + prefetch,
                 prefetch_device_bytes=prefetch, prefetch_host_bytes=pinned,
                 compute_mode=mode, retained_attention=retain, retained_blocks=keep,
                 retention_bytes=extra)
        if free is not None and need > free:
            run.emit("warning", message="预计设备内存需求超过当前可用量。可减小批量或启用卸载，仍按配置继续")
        model = load_dit(part, device, dtype, self.offloaded, runtime["base_storage"])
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
            staged = prefetch and enable_prefetch(model, self.offloaded, device, run.emit)
            run.emit("acceleration", compute_mode=mode, fused_kernels=bool(kernels),
                     prefetched_blocks=self.offloaded if staged else 0,
                     retained_attention=retain, retained_blocks=keep)

    def enable_training(self, *, preserve_rng):
        self.model.preserve_rng = preserve_rng
        self.model.train()

    def loss(self, reader, indices, generator):
        values = batch(reader, self.run.inputs, indices, self.device, generator,
                       self.run.cfg["data"]["caption_dropout"])
        return objectives.flow_loss(self.model, **values, generator=generator,
                                    settings=self.run.cfg["training"])

    def validation_settings(self):
        cfg = self.run.cfg
        fields = ("timestep", "sigma_mu", "sigma_std", "sigma_cutoff", "uniform_mix", "full_noise_prob",
                  "time_shift", "loss", "huber_delta", "weighting", "precision")
        return {**{k: cfg["training"][k] for k in fields}, "base_storage": cfg["runtime"]["base_storage"],
                "compute_mode": cfg["runtime"].get("compute_mode", "deterministic"),
                "device": self.device.type, "fused": self.fused}

    def validation_loss(self, reader, index, generator):
        values = batch(reader, self.run.inputs, [index], self.device, generator, 0.)
        # Equal weight per unique image, preserving spatial masks and the configured objective.
        values["weights"] = None
        return objectives.flow_loss(self.model, **values, generator=generator,
                                    settings=self.run.cfg["training"])

    def preview(self, reader, step, epoch):
        return sampling.preview(self.run, self.model, reader, self.device, step, epoch)
