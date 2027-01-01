"""Contracts shared by low-rank and future projection-based fine-tuning methods."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol

from ..base import BaseModel, Field

type Layout = dict[str, tuple[int, int]]

DROPOUT_FIELDS = {
    "dropout": Field(0.0, "仅在训练时随机丢弃微调分支的输入元素", (), 0, 0.95),
    "rank_dropout": Field(0.0, "训练时按样本随机屏蔽秩通道，保留的通道按概率补偿。LoKr 需要分解秩大于 0", (), 0, 0.95),
    "module_dropout": Field(0.0, "训练时以此概率跳过整层微调残差，保留底模输出。每次前向独立抽取", (), 0, 0.95),
}


def uses_dropout(options):
    return any(options.get(k) for k in DROPOUT_FIELDS)


class BoundAdapter(Protocol):
    """A single run's named parameters and weight format, including EMA exports."""

    params: dict
    layer_count: int
    preserve_rng: bool

    def initialize(self, path: Path) -> None: ...
    def export(self, step: int, final: bool, ema: dict | None) -> Path: ...


@dataclass(frozen=True)
class Adapter(ABC):
    id: str
    label: str
    revision: int = 1

    def describe(self) -> dict:
        return {"id": self.id, "label": self.label, "revision": self.revision}

    @abstractmethod
    def fields(self) -> dict[str, Field]:
        """Fields relative to the adapter's own configuration table."""

    initialization_paths: ClassVar[tuple[str, ...]] = ()

    def initialization_files(self, options: dict) -> dict[str, str]:
        """Files consumed only when starting fresh, never for restore or export."""
        return {key: options[key] for key in self.initialization_paths if options.get(key)}

    def check_initialization(self, options: dict, layout: Layout) -> None:
        """Check optional input files against the selected projections during preflight."""
        return None

    def validate_options(self, options: dict, explicit: set[str]) -> None:
        """Validate interactions among method-specific options before resolving models."""
        return None

    @abstractmethod
    def check_source(self, path: Path, model: BaseModel) -> None:
        """Reject incompatible initialization weights before any asset acquisition."""

    @abstractmethod
    def check_layout(self, options: dict, layout: Layout, weights: Path | None) -> None:
        """Check target sizes and optional initialization weights without importing torch."""

    def parameter_shapes(self, options: dict, layout: Layout) -> Iterable[tuple[int, int]]:
        """Individual update matrices for quantized and factored optimizer estimates."""
        return ()

    def parameter_sizes(self, options: dict, layout: Layout) -> Iterable[int]:
        """Scalar counts of individually updated tensors, if statically known."""
        return (rows * cols for rows, cols in self.parameter_shapes(options, layout))

    def parameter_count(self, options: dict, layout: Layout) -> int | None:
        """Exact scalar count when the adapter can derive it without loading torch."""
        return sum(self.parameter_sizes(options, layout)) or None

    def projection_export(self, options: dict, layout: Layout):
        """Optional native name and shape mapping for offline recovery."""
        from ...files import UserError

        raise UserError(f"{self.label} 不支持脱离底模重新导出")

    @abstractmethod
    def bind(self, run, backbone, layout: Layout, device) -> BoundAdapter:
        """Inject into a fresh backbone and expose only this method's trainable parameters."""
