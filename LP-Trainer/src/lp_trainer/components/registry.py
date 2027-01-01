"""Registry of explicitly imported, trusted model and adapter implementations."""

import re
from types import MappingProxyType

from ..files import UserError
from .adapters.base import Adapter
from .adapters.lokr import LOKR
from .adapters.lora import LORA
from .adapters.structured import BUTTERFLY, LOHA
from .anima import MODELS as ANIMA
from .base import BaseModel, Support
from .krea2 import MODELS as KREA2
from .moss_image import MODELS as MOSS_IMAGE
from .selection import Selection


def _identifier(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value))


def _positive_int(value):
    return type(value) is int and value >= 1


class Registry:
    def __init__(self, models, *, default: str, adapters=(LORA, LOKR, LOHA, BUTTERFLY)):
        methods = {}
        for adapter in adapters:
            if (not isinstance(adapter, Adapter) or not _identifier(adapter.id)
                    or not _positive_int(adapter.revision) or adapter.id in methods):
                raise ValueError(f"重复或无效的微调算法 {adapter}")
            if adapter.id in {"model", "components", "data", "runtime", "training", "resume",
                              "sample", "output", "schema_version", "architecture", "variant"}:
                raise ValueError(f"微调算法 ID 与配置表重名 {adapter.id}")
            methods[adapter.id] = adapter
        by_id, by_pair, matrix = {}, {}, {}
        for model in models:
            if not isinstance(model, BaseModel) or not all(
                _identifier(s) for s in (model.id, model.architecture, model.variant)
            ) or not _positive_int(model.stride) or not _positive_int(model.revision):
                raise ValueError(f"无效的底模组件 {model}")
            pair = (model.architecture, model.variant)
            if model.id in by_id or pair in by_pair:
                raise ValueError(f"重复的底模组件 {model.id} 或架构与变体 {pair}")
            if not model.support:
                raise ValueError(f"底模未声明可用微调算法 {model.id}")
            for spec in model.support:
                if (not isinstance(spec, Support) or not _identifier(spec.adapter)
                        or spec.adapter not in methods):
                    raise ValueError(f"底模 {model.id} 引用了未注册的微调算法")
                for choice, values in spec.choices().items():
                    if not values or len(set(values)) != len(values):
                        raise ValueError(f"无效的兼容选项 {model.id} {choice}")
                key = model.id, spec.adapter
                if key in matrix:
                    raise ValueError(f"重复的组件组合 {key}")
                matrix[key] = Selection(model, methods[spec.adapter], spec)
            by_id[model.id] = by_pair[pair] = model
        if default not in by_id:
            raise ValueError(f"默认底模组件未注册 {default}")
        self.adapters = MappingProxyType(methods)
        self.matrix = MappingProxyType(matrix)
        self.models = MappingProxyType(by_id)
        self.pairs = MappingProxyType(by_pair)
        self.default = by_id[default]

    def catalog(self) -> dict:
        return {"default": self.default.id,
                "base_models": [model.describe() for model in self.models.values()],
                "adapters": [adapter.describe() for adapter in self.adapters.values()],
                "compatibility": [item.support.describe(item.model.id) for item in self.matrix.values()]}

    def get(self, key: str) -> BaseModel:
        if not isinstance(key, str) or key not in self.models:
            raise UserError(f"不支持的 components.base_model {key!r}，可选 {', '.join(self.models)}")
        return self.models[key]

    def select(self, raw: dict, *, requested=None, base=None) -> BaseModel:
        """Resolve explicit selections first. Only old configs may infer a variant."""
        choices = raw.get("components", {})
        if not isinstance(choices, dict):
            raise UserError("components 需要使用 TOML 配置表")
        key = choices.get("base_model", requested)
        if requested is not None and key != requested:
            raise UserError("--base-model 与 components.base_model 不一致")
        if key is not None:
            model = self.get(key)
            for name in ("architecture", "variant"):
                if name in raw and raw[name] != getattr(model, name):
                    raise UserError(f"components.base_model={key} 与 {name} 不一致")
            return model

        arch = raw.get("architecture", self.default.architecture)
        family = [m for m in self.models.values() if m.architecture == arch]
        if not family:
            raise UserError(f"不支持的 architecture {arch!r}")
        fallback = self.default if self.default in family else family[0]
        variant = raw.get("variant")
        if variant is None and base is not None:
            model = raw.get("model", {})
            if not isinstance(model, dict):
                raise UserError("model 需要使用 TOML 配置表")
            variant = fallback.infer_variant(model, base)
        if variant is None:
            return fallback
        if not isinstance(variant, str) or (arch, variant) not in self.pairs:
            raise UserError(f"不支持的 architecture={arch} 与 variant={variant!r} 组合")
        return self.pairs[arch, variant]

    def resolve(self, raw: dict, *, base_model=None, adapter=None, base=None) -> Selection:
        model = self.select(raw, requested=base_model, base=base)
        choices = raw.get("components", {})
        key = choices.get("adapter", adapter if adapter is not None else model.support[0].adapter)
        if adapter is not None and key != adapter:
            raise UserError("--adapter 与 components.adapter 不一致")
        if not isinstance(key, str) or key not in self.adapters:
            raise UserError(f"不支持的 components.adapter {key!r}，可选 {', '.join(self.adapters)}")
        if (model.id, key) not in self.matrix:
            allowed = ", ".join(s.adapter for s in model.support)
            raise UserError(f"{model.id} 不支持 components.adapter={key}，可选 {allowed}")
        return self.matrix[model.id, key]


REGISTRY = Registry((*MOSS_IMAGE, *ANIMA, *KREA2), default="moss_image_base")


def for_config(cfg: dict) -> BaseModel:
    """Also accept pre-component snapshots with an architecture and variant."""
    return REGISTRY.resolve(cfg).model
