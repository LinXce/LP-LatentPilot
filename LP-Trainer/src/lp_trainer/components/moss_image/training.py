"""MOSS-only torch operations. Imported by the train worker, never by schema or plan."""

import torch

from ... import objectives, sampling
from ...data.batches import batch
from ...models.moss import load_dit
from .memory import place


class MossSession:
    def __init__(self, run, device):
        self.run, self.device = run, device
        cfg = run.cfg
        args, runtime = cfg["training"], cfg["runtime"]
        dtype = torch.bfloat16 if args["precision"] == "bf16" else torch.float32
        part = run.parts["transformer"]
        free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else None
        self.offloaded, need = place(run.resources, runtime, free)
        run.emit("memory_plan", **run.selection.ids, **run.resources, free_device_bytes=free,
                 selected_offload_blocks=self.offloaded, estimated_after_offload_bytes=need)
        if free is not None and need > free:
            run.emit("warning", message="预计设备内存需求超过当前可用量。可减小批量或启用卸载，仍按配置继续")
        model = load_dit(part, device, dtype, self.offloaded, runtime["base_storage"])
        model.gradient_checkpointing = args["gradient_checkpointing"]
        model.activation_offload = runtime["activation_offload"]
        self.model = model

    def enable_training(self, *, preserve_rng):
        self.model.preserve_rng = preserve_rng
        self.model.train()

    def loss(self, reader, indices, generator):
        values = batch(reader, self.run.inputs, indices, self.device, generator,
                       self.run.cfg["data"]["caption_dropout"])
        return objectives.flow_loss(self.model, **values, generator=generator,
                                    settings=self.run.cfg["training"])

    def preview(self, reader, step, epoch):
        return sampling.preview(self.run, self.model, reader, self.device, step, epoch)
