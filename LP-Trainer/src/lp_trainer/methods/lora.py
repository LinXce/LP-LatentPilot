"""FP32 trainable adapters with optional streaming of frozen projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..files import UserError
from .projections import attach_projections, parameters


class LoRALinear(nn.Module):
    export_names = {"down": "lora_down.weight", "up": "lora_up.weight"}

    def __init__(self, base, rank, alpha, device, dropout):
        super().__init__()
        if base.bias is not None or rank > min(base.in_features, base.out_features):
            raise UserError("LoRA 秩超过目标投影维度或目标含偏置")
        self.base = base.requires_grad_(False)
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.alpha = float(alpha)
        self.scale = self.alpha / rank
        self.dropout = dropout
        self.fused_add = False

    def forward(self, x):
        frozen = self.base(x)
        low = F.linear(F.dropout(x, self.dropout, self.training), self.down.to(x.dtype))
        up = self.up.to(x.dtype)
        if self.fused_add and self.training and torch.is_grad_enabled():
            result = torch.addmm(frozen.flatten(0, -2), low.flatten(0, -2), up.T, alpha=self.scale)
            return result.view_as(frozen)
        return frozen + F.linear(low, up) * self.scale


def inject(model, rank, alpha, targets="all", blocks=(), dropout=0.0):
    """Compatibility entry point for models that provide their own adapter layout."""
    layout, device = model.adapter_layout(targets, blocks, dropout)
    return attach(model, layout, rank, alpha, device, dropout)


def attach(model, layout, rank, alpha, device, dropout=0.0):
    return attach_projections(model, layout, lambda base: LoRALinear(base, rank, alpha, device, dropout))


class LoRABinding:
    """Per-run adapter state, including native and EMA weight export."""

    def __init__(self, run, backbone, layout, device):
        self.run = run
        args = run.cfg[run.adapter.id]
        self.targets = attach(backbone, layout, args["rank"], args["alpha"], device, args["dropout"])
        if run.cfg["runtime"].get("compute_mode", "deterministic") != "deterministic":
            for projection in self.targets.values():
                projection.fused_add = True
        self.params = parameters(self.targets)
        self.layer_count = len(self.targets)
        self.preserve_rng = bool(args["dropout"])

    def initialize(self, path):
        from .lora_weights import initialize_weights

        self.run.adapter.check_source(path, self.run.component)
        initialize_weights(path, self.targets)

    def export(self, step, final, ema):
        from .lora_weights import export_lora

        return export_lora(self.run.directory, self.run.cfg["output"]["name"], self.targets,
                           step, self.run.run_id, component=self.run.component, final=final,
                           ema=ema, adapter_revision=self.run.adapter.revision)
