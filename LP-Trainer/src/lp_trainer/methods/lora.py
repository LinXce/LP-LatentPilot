"""FP32 trainable adapters with optional streaming of frozen projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..components.adapters.base import uses_dropout
from ..components.rates import scaled_groups
from ..files import UserError
from ..kernels.registry import allows
from ..plan import exports_comfy
from .branch import compute_dtype, mask_residual
from .projections import attach_projections, parameters


class LoRALinear(nn.Module):
    export_names = {"down": "lora_down.weight", "up": "lora_up.weight"}

    def __init__(self, base, rank, alpha, device, dropout, *, allow_bias=False,
                 precision="auto", rank_dropout=0., module_dropout=0.):
        super().__init__()
        if (base.bias is not None and not allow_bias) or rank > min(base.in_features, base.out_features):
            raise UserError("LoRA 秩超过目标投影维度或目标含偏置")
        self.base = base.requires_grad_(False)
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.alpha = float(alpha)
        self.scale = self.alpha / rank
        self.dropout = dropout
        self.rank_dropout = rank_dropout
        self.module_dropout = module_dropout
        self.compute_dtype = compute_dtype(precision)
        self.fused_add = False
        self.int8_up = None
        self.down_plan = None
        self.cache_rows = 0

    def reduce_input(self, x):
        """The small LoRA projection can be checkpointed separately from the frozen GEMM."""
        if self.compute_dtype is not None:
            x = x.to(self.compute_dtype)
        low = F.linear(F.dropout(x, self.dropout, self.training), self.down.to(x.dtype))
        if self.training and (self.rank_dropout or self.module_dropout):
            low = mask_residual(low, self.rank_dropout, self.module_dropout)
        return low

    def prepare_input(self, x):
        """Keep dW on the checkpointed linear edge. Only move the dX contribution."""
        down = None
        if (self.int8_up and getattr(self.base, "lora_grad", None) is not None
                and not (self.dropout or self.rank_dropout or self.module_dropout)
                and self.compute_dtype in (None, x.dtype) and x.requires_grad and self.down.requires_grad
                and self.training and self.fused_add and torch.is_grad_enabled()
                and x.is_cuda and x.dtype == torch.bfloat16):
            from ..models.cuda_ops import shared

            # Autograd adds the two V gradients, then K, then Q. Regrouping
            # these sums would change rounding. Keep all three on that path.
            if not shared(x) and self.base.lora_grad.accepts(x, self.down):
                down = self.down.detach()
        if self.down_plan and self.training:
            prepared = self.down_plan.single(self, x, down)
            if prepared is not None:
                return prepared
        if down is not None:
            return self.reduce_input(x.detach()), down
        return self.reduce_input(x)

    def forward(self, x, *, reduced=None):
        if self.scale == 0.:
            return self.base(x)
        fast = (self.fused_add and self.training and torch.is_grad_enabled()
                and self.compute_dtype in (None, x.dtype))
        fused_up = self.int8_up if fast else None
        if fused_up is None:
            frozen = self.base(x)
        else:
            # Schedule the frozen dX edge before building the adapter branch, as in
            # base(x) + addmm. This preserves BF16 accumulation order across Q/K/V.
            frozen_input = x.view_as(x) if x.requires_grad else x
        prepared = self.prepare_input(x) if reduced is None else reduced
        activation = None
        if isinstance(prepared, tuple) and len(prepared) == 3:
            low, down, activation = prepared
        else:
            low, down = prepared if isinstance(prepared, tuple) else (prepared, None)
        up = self.up.to(low.dtype)
        if fused_up is not None:
            from .lora_int8 import fused, supported

            rank, plan = fused_up
            if supported(x, low, up, self.base, rank):
                return fused(x, frozen_input, low, up, self.base, self.scale, plan, self.cache_rows, down, activation)
            frozen = self.base(x)
        if down is not None:
            # A hook or unsupported layout declined the fused upper projection.
            low = self.reduce_input(x)
        if fast:
            result = torch.addmm(frozen.flatten(0, -2), low.flatten(0, -2), up.T, alpha=self.scale)
            return result.view_as(frozen)
        return frozen + (F.linear(low, up) * self.scale).to(frozen.dtype)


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
        self.overrides = getattr(layout, "overrides", {})
        if args.get("dora"):
            from .dora import DoRALinear as projection_type
        else:
            projection_type = LoRALinear

        def build(name, base):
            policy = self.overrides.get(name, args)
            return projection_type(base, policy["rank"], policy["alpha"], device, args["dropout"],
                              allow_bias=getattr(layout, "include_bias", False) or policy.get("modulation", False),
                              precision=run.cfg.get("training", {}).get("adapter_precision", "auto"),
                              rank_dropout=args.get("rank_dropout", 0.), module_dropout=args.get("module_dropout", 0.))

        self.targets = attach_projections(backbone, layout, build, named=True)
        if not args.get("dora") and run.cfg["runtime"].get("compute_mode", "deterministic") != "deterministic":
            for projection in self.targets.values():
                projection.fused_add = True
        if allows(run.cfg, "lora_forward"):
            from .lora_int8 import enable

            enable(self.targets.values(), device, run.emit)
            if allows(run.cfg, "lora_backward"):
                from ..kernels import lora_grad

                self.grad_plan = lora_grad.enable(self.targets.values(), device, run.cfg["runtime"], run.emit)
        self.params = parameters(self.targets)
        self.optimizer_groups = scaled_groups(self.params, layout, args,
                                              run.cfg.get("training", {}).get("learning_rate", 1.))
        self.layer_count = len(self.targets)
        self.preserve_rng = uses_dropout(args)
        if args.get("dora"):
            self.after_update = self.clear_norms
            self.exported = {}
            if exports_comfy(run.cfg):
                self.checkpoint_aux = self.checkpoint_magnitudes

    def clear_norms(self):
        # Custom fused optimizers may not increment Tensor._version.
        self.exported.clear()
        for target in self.targets.values():
            target.norm_key = None

    def magnitudes(self, ema):
        from .dora import export_magnitudes

        kind = "ema" if ema is not None else "raw"
        if kind not in self.exported:
            self.exported[kind] = export_magnitudes(self.targets, ema)
        return self.exported[kind]

    def checkpoint_magnitudes(self, average):
        # A CPU-only recovery must reproduce the saved format without the base.
        values = {"raw." + k: v for k, v in self.magnitudes(None).items()}
        if average.enabled:
            values.update({"ema." + k: v for k, v in self.magnitudes(average.shadow).items()})
        return values

    def forward_summary(self):
        plans = {layer.int8_up[1] for layer in self.targets.values() if layer.int8_up}
        if plans:
            return dict(decisions=sum(len(p.decisions) for p in plans),
                        fused_calls=sum(p.fused_calls for p in plans),
                        fallback_calls=sum(p.fallback_calls for p in plans))

    def report_execution(self):
        if report := LoRABinding.forward_summary(self):
            self.run.emit("lora_up_summary", **report)

    def prepare(self, reader, session, device):
        if self.run.cfg["lora"].get("down_init", "kaiming") != "kaiming":
            from .svd import initialize_svd

            targets = {name: layer for name, layer in self.targets.items()
                       if not self.overrides.get(name, {}).get("modulation")}
            initialize_svd(self.run, reader, session, targets, device)

    def initialize(self, path):
        from .lora_weights import initialize_weights

        self.run.adapter.check_source(path, self.run.component)
        initialize_weights(path, self.targets, component=self.run.component)
        if self.run.cfg["lora"].get("dora"):
            self.clear_norms()

    def export(self, step, final, ema):
        from .lora_weights import export_lora

        self.export_audit = {}
        return export_lora(self.run.directory, self.run.cfg["output"]["name"], self.targets,
                           step, self.run.run_id, component=self.run.component, final=final,
                           ema=ema, adapter_revision=self.run.adapter.revision,
                            comfy=self.magnitudes(ema) if exports_comfy(self.run.cfg) else None,
                           slider=self.run.cfg.get("data"),
                           precision=self.run.cfg["output"].get("precision", "bf16"), audit=self.export_audit)
