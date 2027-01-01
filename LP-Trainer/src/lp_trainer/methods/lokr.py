"""LoKr on linear projections without materializing the full Kronecker product."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..components.adapters.lokr import effective_alpha, factor_shapes
from ..kernels import lokr
from ..kernels.registry import allows
from .projections import attach_projections, parameters
from .weights import export_weights, initialize_weights


class LoKrLinear(nn.Module):
    def __init__(self, base, options, device):
        super().__init__()
        self.base = base.requires_grad_(False)
        shapes = factor_shapes(base.in_features, base.out_features, options)
        self.export_names = {name: name for name in shapes}
        self.factor = shapes["lokr_w1"][0]
        self.rank = options["rank"]
        self.alpha = effective_alpha(options)
        self.scale = self.alpha / self.rank if self.rank else 1.0
        self.dropout = options["dropout"]
        self.mix_plan = None
        self.cache_rows = 0
        for name, shape in shapes.items():
            matrix = nn.Parameter(torch.zeros(shape, dtype=torch.float32, device=device))
            if name in ("lokr_w1", "lokr_w2_b"):
                nn.init.kaiming_uniform_(matrix, a=math.sqrt(5))
            self.register_parameter(name, matrix)

    def prepare_input(self, x):
        # For each flattened row X compute W1 @ X @ W2.T. Apply W1 while the
        # final dimension is small so the transposed intermediate stays compact.
        h = F.dropout(x, self.dropout, self.training).unflatten(-1, (self.factor, -1))
        if self.rank:
            h = F.linear(h, self.lokr_w2_b.to(x.dtype))
        weight = self.lokr_w1.to(x.dtype)
        if self.mix_plan is not None and self.training and torch.is_grad_enabled():
            mixed = self.mix_plan.mix(h, weight)
            if mixed is not None:
                return mixed
        return F.linear(h.transpose(-1, -2), weight).transpose(-1, -2)

    def forward(self, x, *, reduced=None):
        fuse = (self.mix_plan is not None and self.training and torch.is_grad_enabled()
                and lokr.can_project(self, x))
        if fuse:
            frozen_input = x.view_as(x) if x.requires_grad else x
        else:
            frozen = self.base(x)
        h = self.prepare_input(x) if reduced is None else reduced
        last = (self.lokr_w2_a if self.rank else self.lokr_w2).to(x.dtype)
        if fuse:
            return lokr.project(self, x, frozen_input, h, last)
        delta = F.linear(h, last).flatten(-2)
        return frozen + delta * self.scale


class LoKrBinding:
    def __init__(self, run, backbone, layout, device):
        self.run = run
        options = run.cfg[run.adapter.id]
        self.targets = attach_projections(backbone, layout, lambda base: LoKrLinear(base, options, device))
        if allows(run.cfg, "lokr_mix"):
            self.mix_plan = lokr.enable(self.targets.values(), device, run.emit)
        self.params = parameters(self.targets)
        self.layer_count = len(self.targets)
        self.preserve_rng = bool(options["dropout"])

    def initialize(self, path):
        self.run.adapter.check_source(path, self.run.component)
        initialize_weights(path, self.targets, component=self.run.component)

    def export(self, step, final, ema):
        return export_weights(self.run.directory, self.run.cfg["output"]["name"], self.targets,
                              step, self.run.run_id, component=self.run.component, method=self.run.adapter.id,
                              final=final, ema=ema, adapter_revision=self.run.adapter.revision)
