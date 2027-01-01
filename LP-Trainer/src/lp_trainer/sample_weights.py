"""Safe inference layouts for local adapters, independent of training rank and target defaults."""

import math

from .components.adapters import PROJECTION_METHODS
from .files import UserError
from .weight_tools import inspect_adapter


def scale(layer, metadata):
    if not layer.rank:
        # Neither butterfly blocks nor a dense second LoKr factor use rank scaling.
        return 1.
    alpha = layer.alpha
    if layer.adapter == "loha" and alpha is None:
        return 1.
    if alpha is None:
        try:
            alpha = float(metadata.get("ss_network_alpha", layer.rank))
        except (TypeError, ValueError, OverflowError) as exc:
            raise UserError("无法识别权重的 Alpha，请检查文件元数据") from exc
    if not math.isfinite(alpha) or alpha < 0:
        raise UserError("权重的 Alpha 无效")
    return (alpha if layer.adapter == "loha" else (alpha or layer.rank)) / layer.rank


def inspect_local(path, model, config, *, digest=False):
    """Inspect all keys. Never silently discard a layer or load an executable weight format."""
    checked = inspect_adapter(path, model.id,
                              transformer=config if model.architecture == "moss_image" else None,
                              hash_values=digest)
    report = checked.report
    if not checked.projections or report["adapter"] not in PROJECTION_METHODS:
        detail = (report["errors"] or ["没有可用的微调权重投影"])[0]
        raise UserError(f"{path.name} 与 {model.label} 不兼容。{detail}")
    for layer in checked.projections.values():
        scale(layer, checked.info.metadata)
    return checked


def count_elements(checked):
    return sum(math.prod(value["shape"]) for value in checked.info.tensors.values())
