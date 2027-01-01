"""Torch-free, strict safetensors preflight shared by the projection adapters."""

import math
from dataclasses import dataclass

from ...files import UserError


@dataclass(frozen=True)
class ProjectionExport:
    """Internal parameter suffixes, exported suffixes and dimensions per projection."""

    names: dict[str, str]
    shapes: dict[str, dict[str, tuple[int, int]]]
    alpha: float | dict[str, float]
    prefixes: dict[str, str] | None = None

    def external(self, prefix):
        return self.prefixes[prefix] if self.prefixes else prefix

    def alpha_for(self, prefix):
        return self.alpha[prefix] if isinstance(self.alpha, dict) else self.alpha

    def check(self, path):
        if not self.prefixes:
            check_tensors(path, self.shapes, self.alpha)
            return
        shapes = {self.external(k): v for k, v in self.shapes.items()}
        alphas = {self.external(k): self.alpha_for(k) for k in self.shapes}
        check_tensors(path, shapes, alphas)


def check_source(path, model, adapter):
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise UserError(f"resume.weights 必须指向标准 {adapter.label} safetensors 文件")
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as file:
        metadata = file.metadata() or {}
        if metadata.get("lp_dora", "direction") not in ("comfy_base", "direction"):
            raise UserError("resume.weights 未知的 DoRA 幅度约定")
        if metadata.get("architecture", model.architecture) != model.architecture:
            raise UserError("resume.weights 底模架构不匹配")
        for key in ("adapter", "network_type"):
            if key in metadata and metadata[key] != adapter.id:
                raise UserError(f"resume.weights 微调算法不匹配 {key}={metadata[key]}")
        if metadata.get("adapter_revision", str(adapter.revision)) != str(adapter.revision):
            raise UserError("resume.weights 微调算法版本不匹配")


def check_tensors(path, shapes, alpha):
    """Read headers and scalars only. Every projection must match exactly."""
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as file:
        available = set(file.keys())
        for prefix, tensors in shapes.items():
            for suffix, shape in tensors.items():
                key = f"{prefix}.{suffix}"
                if (key not in available or file.get_slice(key).get_shape() != list(shape)
                        or file.get_slice(key).get_dtype() not in ("F16", "BF16", "F32", "F64")):
                    raise UserError(f"resume.weights 缺键、精度、维度或秩不匹配 {key}")
                available.remove(key)
            value = alpha[prefix] if isinstance(alpha, dict) else alpha
            scalar = prefix + ".alpha"
            if (scalar not in available or file.get_slice(scalar).get_shape() not in ([], [1])
                    or file.get_slice(scalar).get_dtype() not in ("F32", "F64")
                    or not math.isclose(file.get_tensor(scalar).item(), value, rel_tol=1e-7)):
                raise UserError(f"resume.weights 缺少兼容的 {scalar}")
            available.remove(scalar)
        if available:
            raise UserError(f"resume.weights 含有未映射的键 {min(available)}")
