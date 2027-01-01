"""A resolved base model and adapter share one preflight and one runtime contract."""

from dataclasses import dataclass, replace

from ..files import UserError
from ..optimizer_spec import EIGHT_BIT, buffer_bytes
from .adapters.base import Adapter, Layout
from .base import BaseModel, Field, Support


@dataclass(frozen=True)
class Selection:
    model: BaseModel
    adapter: Adapter
    support: Support

    @property
    def ids(self):
        return {"base_model": self.model.id, "adapter": self.adapter.id}

    def fields(self, common: dict[str, Field]) -> dict[str, Field]:
        options = self.adapter.fields().copy()
        if self.adapter.id == "lora" and not self.model.shared_modulation:
            options.pop("mod_rank", None)
            options.pop("mod_alpha", None)
        for key, field in self.support.option_overrides:
            if key not in options or type(options[key].default) is not type(field.default):
                raise ValueError(f"无效的微调参数覆盖 {self.ids} {key}")
            options[key] = field
        selectors = self.model.projection_fields()
        if options.keys() & selectors.keys():
            raise ValueError(f"投影选项与算法字段重复 {self.ids}")
        scoped = {f"{self.adapter.id}.{k}": v for k, v in (options | selectors).items()}
        model_fields = self.model.fields() | self.model.adapter_runtime_fields(self.adapter.id)
        if scoped.keys() & model_fields.keys():
            raise ValueError(f"底模不得直接覆盖算法参数，请使用 option_overrides {self.ids}")
        fields = common | scoped | model_fields
        for key, choices in self.support.choices().items():
            field = fields[key]
            if not choices or not set(choices).issubset(field.choices):
                raise ValueError(f"无效的组件兼容声明 {self.ids} {key}")
            default = field.default if field.default in choices else choices[0]
            fields[key] = replace(field, default=default, choices=choices)
        related = [name for r in self.support.requirements for name in (r.when, r.requires)]
        for name in (*self.support.memory_fields, *related):
            if name not in fields:
                raise ValueError(f"组件声明引用了未知参数 {self.ids} {name}")
        return fields

    def validate_choices(self, cfg):
        """Also covers programmatic configs that bypass the TOML reader."""
        for key, values in self.support.choices().items():
            group, name = key.split(".")
            if cfg[group][name] not in values:
                raise UserError(f"{self.model.id} + {self.adapter.id} 的 {key} 仅支持 {values}")
        for rule in self.support.requirements:
            if not rule.satisfied(cfg):
                raise UserError(rule.detail)

    def layout(self, cfg, parts, *, weights=None) -> Layout:
        if cfg.get("runtime", {}).get("grouped_gemm", "off") != "off":
            from ..kernels.registry import has_grouped

            if not has_grouped(parts.get("transformer", {})):
                raise UserError("runtime.grouped_gemm 需要 W4A8 或 W6A8 主干，或关闭「分组 INT8 矩阵乘法」")
        if cfg.get("runtime", {}).get("nvfp4_forward"):
            from ..kernels.registry import has_nvfp4

            if not has_nvfp4(parts.get("transformer", {}), cfg["runtime"]):
                raise UserError("runtime.nvfp4_forward 没有可用的四位投影。请使用 NVFP4 底模、将浮点底模的"
                                " runtime.base_storage 设为 nvfp4，或关闭「NVFP4 补偿前向」")
        if cfg.get("runtime", {}).get("fp8_gemm", "off") != "off":
            from ..kernels.registry import has_fp8

            if not has_fp8(cfg["runtime"], parts.get("transformer", {})):
                raise UserError("runtime.fp8_gemm 没有可用的 FP8 投影。请使用 FP8 底模、将浮点底模的"
                                " runtime.base_storage 设为 fp8，或关闭「FP8 矩阵乘法」")
        options = cfg[self.adapter.id]
        layout = self.model.targets(cfg, parts, options)
        if cfg.get("runtime", {}).get("base_storage") == "nvfp4":
            from ..models.nvfp4_headers import aligned

            # Frozen projections are packed even when they are outside the
            # adapter target set. Validate all projection shapes in that block.
            if policy := getattr(layout, "policy", None):
                for name, (cols, rows) in policy.sizes.items():
                    aligned(name, rows, cols)
        if not layout:
            raise UserError("未找到可训练的目标投影")
        aliases = {name: self.model.export_prefix(name) for name in layout}
        if any(name != alias for name, alias in aliases.items()):
            if len(set(aliases.values())) != len(layout) or not hasattr(layout, "export_names"):
                raise UserError("底模导出名称冲突或缺少映射清单")
            layout.export_names = aliases
        self.adapter.check_layout(options, layout, weights)
        if cfg["training"].get("stages"):
            from ..phases import scopes

            layout.stage_masks = scopes(cfg["training"], layout)
        return layout

    def estimate(self, cfg, parts, samples, layout, *, tokens=None):
        options = cfg[self.adapter.id]
        count = self.adapter.parameter_count(options, layout)
        kind = cfg["training"]["optimizer"]
        # Keep the original component call signature for count-only estimates.
        costs = {}
        shapes = ()
        if count and (kind in EIGHT_BIT or kind == "adafactor"
                      or (kind == "muon" and cfg["training"].get("muon_momentum_precision") == "int8")):
            shapes = tuple(self.adapter.parameter_shapes(options, layout))
            costs["optimizer_bytes"] = buffer_bytes(kind, count, shapes, cfg["training"])
        result = self.model.estimate(cfg, parts, samples, count, tokens, **costs)
        if options.get("dora"):
            result["dora_channels"] = sum(rows for _, rows in layout.values())
        if result.get("low_vram") and count:
            from .memory import budget_updates

            sizes = self.adapter.parameter_sizes(options, layout)
            budget_updates(result, 4 * max(sizes, default=count), kind, shapes=shapes, options=cfg["training"])
        if groups := getattr(layout, "groups", None):
            result["groups"] = groups
        return result

    def build(self, run, device, *, tokens=None):
        """The model owns computation, the adapter owns the ordered trainable state."""
        self.validate_choices(run.cfg)
        layout = self.layout(run.cfg, run.parts)
        run.resources = self.estimate(run.cfg, run.parts, run.inputs["samples"], layout, tokens=tokens)
        session = self.model.build(run, device)
        bound = self.adapter.bind(run, session.model, layout, device)
        if masks := getattr(layout, "stage_masks", None):
            bound.stage_masks = masks
        session.enable_training(preserve_rng=bound.preserve_rng)
        params = bound.params
        trainable = {id(p) for p in session.model.parameters() if p.requires_grad}
        if (not params or len(params) != len(trainable)
                or {id(p) for p in params.values()} != trainable
                or not all(isinstance(name, str) and name for name in params)):
            raise UserError("可训练参数清单与微调算法绑定不一致")
        count = run.resources.get("trainable")
        if count is not None and count != sum(p.numel() for p in params.values()):
            raise UserError("微调算法预估的参数数量与实际绑定不一致")
        return session, bound
