"""Validate model projections before replacing any module."""

from torch import nn

from ..files import UserError
from ..models.quant import FrozenProjection


def attach_projections(model, layout, build, *, named=False):
    if not layout:
        raise UserError("未找到训练层")
    projections = {}
    for path, dimensions in layout.items():
        try:
            base = model.get_submodule(path)
        except AttributeError as exc:
            raise UserError(f"目标投影不存在 {path}") from exc
        allow_bias = (getattr(layout, "include_bias", False) or
                      getattr(layout, "overrides", {}).get(path, {}).get("modulation", False))
        if (not isinstance(base, (nn.Linear, FrozenProjection))
                or (base.bias is not None and not allow_bias) or (base.in_features, base.out_features) != dimensions):
            raise UserError(f"重复注入或投影类型与维度不匹配 {path}")
        projections[path] = base
    targets = {path: build(path, base) if named else build(base)
               for path, base in projections.items()}
    model.requires_grad_(False)
    for path, layer in targets.items():
        model.set_submodule(path, layer, strict=True)
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if trainable != {id(p) for p in parameters(targets).values()}:
        raise UserError("可训练参数清单与微调目标不一致")
    return targets


def parameters(targets):
    return {f"{key}.{side}": getattr(adapter, side)
            for key, adapter in targets.items() for side in adapter.export_names}


class ProjectionBinding:
    """Standard training lifecycle for adapters that need only the selected projections."""

    def __init__(self, run, backbone, layout, device, linear):
        from ..components.adapters.base import uses_dropout
        from ..components.rates import scaled_groups

        self.run = run
        options = run.cfg[run.adapter.id]
        training = run.cfg.get("training", {})
        precision = training.get("adapter_precision", "auto")
        self.targets = attach_projections(
            backbone, layout, lambda base: linear(base, options, device, precision=precision),
        )
        self.params = parameters(self.targets)
        self.optimizer_groups = scaled_groups(self.params, layout, options, training.get("learning_rate", 1.))
        self.layer_count = len(self.targets)
        self.preserve_rng = uses_dropout(options)

    def initialize(self, path):
        from .weights import initialize_weights

        self.run.adapter.check_source(path, self.run.component)
        initialize_weights(path, self.targets, component=self.run.component)

    def export(self, step, final, ema):
        from .weights import export_weights

        self.export_audit = {}
        return export_weights(self.run.directory, self.run.cfg["output"]["name"], self.targets,
                              step, self.run.run_id, component=self.run.component, method=self.run.adapter.id,
                              final=final, ema=ema, adapter_revision=self.run.adapter.revision,
                              precision=self.run.cfg["output"].get("precision", "bf16"), audit=self.export_audit)
