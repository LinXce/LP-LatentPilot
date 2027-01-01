"""LoKr on linear projections without materializing the full Kronecker product."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..components.adapters.base import uses_dropout
from ..components.adapters.lokr_layout import effective_alpha, factor_shapes
from ..components.rates import scaled_groups
from ..kernels import lokr
from ..kernels.registry import allows
from .branch import compute_dtype, mask_residual
from .projections import attach_projections, parameters
from .weights import export_weights, initialize_weights


class LoKrLinear(nn.Module):
    def __init__(self, base, options, device, *, precision="auto"):
        super().__init__()
        self.base = base.requires_grad_(False)
        shapes = factor_shapes(base.in_features, base.out_features, options)
        self.export_names = {name: name for name in shapes}
        self.factor = shapes["lokr_w1"][0]
        self.rank = options["rank"]
        self.alpha = effective_alpha(options)
        self.scale = self.alpha / self.rank if self.rank else 1.0
        self.dropout = options["dropout"]
        self.rank_dropout = options.get("rank_dropout", 0.)
        self.module_dropout = options.get("module_dropout", 0.)
        self.compute_dtype = compute_dtype(precision)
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
        if self.compute_dtype is not None:
            x = x.to(self.compute_dtype)
        h = F.dropout(x, self.dropout, self.training).unflatten(-1, (self.factor, -1))
        if self.rank:
            h = F.linear(h, self.lokr_w2_b.to(x.dtype))
        if self.training and (self.rank_dropout or self.module_dropout):
            h = mask_residual(h, self.rank_dropout, self.module_dropout)
        weight = self.lokr_w1.to(x.dtype)
        if self.mix_plan is not None and self.mix_plan.kernels and self.training and torch.is_grad_enabled():
            mixed = self.mix_plan.mix(h, weight)
            if mixed is not None:
                return mixed
        return F.linear(h.transpose(-1, -2), weight).transpose(-1, -2)

    def forward(self, x, *, reduced=None):
        if self.scale == 0.:
            return self.base(x)
        fuse = (self.mix_plan is not None and self.training and torch.is_grad_enabled()
                and self.mix_plan.record_projection(self, x))
        if fuse:
            frozen_input = x.view_as(x) if x.requires_grad else x
        else:
            frozen = self.base(x)
        h = self.prepare_input(x) if reduced is None else reduced
        last = (self.lokr_w2_a if self.rank else self.lokr_w2).to(h.dtype)
        if fuse:
            return lokr.project(self, x, frozen_input, h, last)
        delta = F.linear(h, last).flatten(-2)
        return frozen + (delta * self.scale).to(frozen.dtype)


class LoKrBinding:
    def __init__(self, run, backbone, layout, device):
        self.run = run
        options = run.cfg[run.adapter.id]
        precision = run.cfg.get("training", {}).get("adapter_precision", "auto")
        self.targets = attach_projections(backbone, layout, lambda base: LoKrLinear(base, options, device, precision=precision))
        mix, projection = allows(run.cfg, "lokr_mix"), allows(run.cfg, "lokr_projection")
        if mix or projection:
            self.mix_plan = lokr.enable(self.targets.values(), device, run.emit, mix=mix, projection=projection)
        self.params = parameters(self.targets)
        self.optimizer_groups = scaled_groups(self.params, layout, options,
                                              run.cfg.get("training", {}).get("learning_rate", 1.))
        self.layer_count = len(self.targets)
        self.preserve_rng = uses_dropout(options)

    def initialize(self, path):
        self.run.adapter.check_source(path, self.run.component)
        initialize_weights(path, self.targets, component=self.run.component)

    def export(self, step, final, ema):
        return export_weights(self.run.directory, self.run.cfg["output"]["name"], self.targets,
                              step, self.run.run_id, component=self.run.component, method=self.run.adapter.id,
                              final=final, ema=ema, adapter_revision=self.run.adapter.revision,
                              precision=self.run.cfg["output"].get("precision", "bf16"))
