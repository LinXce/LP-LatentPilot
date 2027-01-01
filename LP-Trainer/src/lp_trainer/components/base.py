"""Static component contract and the runtime boundary for image fine-tuning."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol

from ..optimizer_spec import OPTIMIZERS

LR_SCHEDULES = ("constant", "linear", "cosine", "cosine_restarts", "polynomial")


@dataclass(frozen=True)
class Field:
    default: object
    detail: str
    choices: tuple = ()
    minimum: float | None = None
    maximum: float | None = None
    path: bool = False
    required: bool = False
    multiple_of: int | None = None


def optimizer_field(default: str) -> Field:
    return Field(default, "AdamW 使用两组矩估计，Lion 仅保留一组动量。两者的 8bit 版从每个张量 4096 个元素起压缩。"
                 "Muon 可独立选择动量存储精度与正交化计算精度。Adafactor 按行列分解二阶矩。Prodigy 自适应估计步长，"
                 "学习率为倍率，建议从 1 开始。", OPTIMIZERS)


@dataclass(frozen=True)
class CacheKeys:
    """Prefixes identify the encoder, preprocessing revision and compatible inputs."""

    latents: tuple
    text: tuple
    mask: tuple


class AssetPlan(Protocol):
    def summary(self) -> dict: ...


class TrainingSession(Protocol):
    """Model-specific computation. An independent adapter binds the trainable parameters."""

    model: object
    offloaded: int

    def enable_training(self, *, preserve_rng: bool) -> None: ...
    def loss(self, reader, indices, generator): ...
    def validation_settings(self) -> dict: ...
    def validation_loss(self, reader, index: int, generator): ...
    def preview(self, reader, step: int, epoch: int) -> int: ...


@dataclass(frozen=True)
class Requirement:
    """The same conditional constraint drives the static catalog and preflight."""

    when: str
    value: object
    requires: str
    expected: object
    detail: str

    def describe(self):
        return {"when": {self.when: self.value}, "requires": {self.requires: self.expected},
                "detail": self.detail}

    def satisfied(self, cfg):
        group, key = self.when.split(".")
        required_group, required_key = self.requires.split(".")
        return cfg[group][key] != self.value or cfg[required_group][required_key] == self.expected


@dataclass(frozen=True)
class Support:
    """One supported model/adapter pair and the actual choices available to that pair."""

    adapter: str
    precisions: tuple[str, ...] = ("bf16", "fp32")
    devices: tuple[str, ...] = ("cuda", "cpu")
    optimizers: tuple[str, ...] = ("adamw", "lion")
    schedules: tuple[str, ...] = LR_SCHEDULES
    storage: tuple[str, ...] = ()
    objective: str | None = None
    sampler: str | None = None
    memory_fields: tuple[str, ...] = ()
    requirements: tuple[Requirement, ...] = ()
    option_overrides: tuple[tuple[str, Field], ...] = ()

    def choices(self):
        result = {"training.precision": self.precisions, "runtime.device": self.devices,
                  "training.optimizer": self.optimizers, "training.schedule": self.schedules}
        if self.storage:
            result["runtime.base_storage"] = self.storage
        return result

    def describe(self, model_id):
        return {"base_model": model_id, "adapter": self.adapter,
                "choices": {k: list(v) for k, v in self.choices().items()},
                "objective": self.objective, "sampler": self.sampler,
                "memory_fields": list(self.memory_fields),
                "requirements": [rule.describe() for rule in self.requirements]}


@dataclass(frozen=True)
class BaseModel(ABC):
    """An immutable, trusted model choice. Keep heavy imports inside worker hooks."""

    id: str
    label: str
    architecture: str
    variant: str
    stride: int
    revision: ClassVar[int] = 1
    support: ClassVar[tuple[Support, ...]] = ()
    shared_modulation: ClassVar[bool] = False
    # Canonical text matrices whose original precision matters to the conditioner.
    preserve_text_weights: ClassVar[frozenset[str]] = frozenset()
    # Opt into exact cache shapes even for a batch of one. Implementations
    # receive extra prompt rows via measure_tokens(..., conditions=...).
    requires_token_lengths: ClassVar[bool] = False

    def projection_schema(self) -> dict | None:
        """Optional static layout used by the canvas to preview this model."""
        return None

    def export_prefix(self, path: str) -> str:
        """Map an internal projection to its external adapter key."""
        return path

    def reference_shapes(self, transformer=None):
        """Supported matrix names and (in, out) sizes, without loading a pipeline."""
        return {}

    def inspect_transformer(self, paths):
        from ..files import UserError

        raise UserError("当前底模不支持独立的 DiT 核对")

    def inspect_text_encoder(self, paths):
        from ..files import UserError

        raise UserError("当前底模不支持独立的文本编码器核对")

    def storage_projection(self, raw: str) -> bool:
        """True only for source weights that can be stored as compressed frozen matrices."""
        return False

    def storage_targets(self, raw: str) -> tuple[str, ...]:
        """Map a stored projection to adapter target paths without opening its tensors."""
        return (raw.removesuffix(".weight"),)

    def comfy_projection(self, path):
        """Name on the ComfyUI side before flattening into a lora_unet_ key."""
        return path

    def describe(self) -> dict:
        return {"id": self.id, "label": self.label, "architecture": self.architecture,
                "variant": self.variant, "stride": self.stride, "revision": self.revision,
                "adapters": [item.adapter for item in self.support],
                "default_adapter": self.support[0].adapter,
                **({"projections": layout} if (layout := self.projection_schema()) else {})}

    def infer_variant(self, model: dict, base: Path) -> str | None:
        """Optional legacy inference from explicit local paths, without opening files."""
        return None

    def fields(self) -> dict[str, Field]:
        """Family-specific fields and overrides of training defaults."""
        return {}

    def adapter_runtime_fields(self, adapter: str) -> dict[str, Field]:
        """Execution options supported only by this model and adapter together."""
        return {}

    def validate_config(self, cfg: dict, explicit: set[str]) -> None:
        """Validate family-specific options before resolving or downloading assets."""
        return None

    def projection_fields(self) -> dict[str, Field]:
        """Target selectors scoped to the active adapter's TOML table."""
        return {}

    @abstractmethod
    def plan(self, model: dict, *, transformer_only=False) -> AssetPlan:
        """Compute a read-only plan including local sources and missing files."""

    @abstractmethod
    def resolve(self, model: dict, *, full: bool, acquire=False, emit=None, plan=None) -> dict:
        """Resolve and verify assets. Only acquire=True may install missing files."""

    @abstractmethod
    def targets(self, cfg: dict, parts: dict, options: dict) -> dict[str, tuple[int, int]]:
        """Return ordered adapter paths and their (input, output) sizes without torch."""

    def estimate(self, cfg, parts, samples, trainable, tokens, *, optimizer_bytes=None):
        """Optional torch-free resource estimates, refined after text encoding."""
        return {"trainable": trainable}

    def pipeline_placement(self, cfg, part, plan, free, host, initial, *, card=None):
        """Optional torch-free cost model. Only mutate the supplied run-local schedule."""
        return None

    def measure_tokens(self, cfg, parts, samples, *, bind=False, check=None, conditions=None):
        """Optional torch-free counts. Never include previews in training statistics."""
        if bind:
            from ..files import UserError
            raise UserError("当前底模不支持基于 Token 的训练批次")
        return None

    def validate_prompts(self, sample: dict, parts: dict) -> None:
        """Check model-dependent prompt restrictions without encoding or executing templates."""
        return None

    def preview_prompts(self, sample: dict) -> dict[str, str]:
        """Extra text conditions to cache for previews, independent of training."""
        return {str(i): row["prompt"] if isinstance(row, dict) else row
                for i, row in enumerate(sample["prompts"])}

    @abstractmethod
    def cache_keys(self, cfg: dict, parts: dict) -> CacheKeys:
        """Include all inputs that change the encoded tensors."""

    def cache_dtype(self, kind: str) -> str:
        """Safetensors dtype for a single cached tensor."""
        return "F32"

    @abstractmethod
    def valid_shape(self, cfg: dict, parts: dict, sample: dict, kind: str, shape) -> bool:
        """Check cached dimensions against this model's actual input contract."""

    @abstractmethod
    def encoder(self, kind: str, run, device, pending: list[dict]):
        """Prepare a callable encoder on the first cache miss for this worker."""

    @abstractmethod
    def build(self, run, device) -> TrainingSession:
        """Load the backbone inside the training worker, before adapter injection."""
