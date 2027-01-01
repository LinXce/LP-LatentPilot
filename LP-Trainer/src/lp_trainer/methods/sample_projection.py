"""Frozen inference-only projections. Keep the base tensors intact between matrix rows."""

from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from ..files import UserError, file_stamp, plain_path
from ..sample_weights import scale
from ..weight_tools.layers import DOWN, UP, W1, W2, W2A, W2B


class SampleProjection(nn.Module):
    def __init__(self, base, layer, metadata, reader, device, dtype):
        super().__init__()
        if (getattr(base, "in_features", None), getattr(base, "out_features", None)) != layer.shape:
            raise UserError(f"本地权重投影与实际模型不匹配 {layer.prefix}")
        self.base = base
        self.multiplier = scale(layer, metadata)
        self.strength = 1.
        self.matrices = {}
        for role, name in layer.keys.items():
            if role == "alpha":
                continue
            value = reader.get_tensor(name).to(dtype=dtype)
            if not torch.isfinite(value).all():
                raise UserError(f"权重包含非法数值或精度溢出 {name}")
            self.matrices[role] = value.to(device=device, copy=True)

    def forward(self, x):
        frozen = self.base(x)
        w = self.matrices
        if DOWN in w:
            delta = F.linear(F.linear(x, w[DOWN].to(x.dtype)), w[UP].to(x.dtype))
        else:
            # W1 @ X @ W2.T also covers rectangular first factors and a decomposed W2.
            left = w[W1].to(x.dtype)
            h = x.unflatten(-1, (left.shape[1], -1))
            if W2B in w:
                h = F.linear(h, w[W2B].to(x.dtype))
            h = F.linear(h.transpose(-1, -2), left).transpose(-1, -2)
            delta = F.linear(h, w[W2A if W2B in w else W2].to(x.dtype)).flatten(-2)
        return frozen + (delta * (self.multiplier * self.strength)).to(frozen.dtype)


class LocalWeights:
    """At most one adapter is resident, even when comparing different algorithms and layer sets."""

    def __init__(self, model, device, precision):
        self.model = model.requires_grad_(False).eval()
        self.device = device
        self.dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        self.active = ""
        self.targets = {}

    def reset(self):
        for name, layer in self.targets.items():
            self.model.set_submodule(name, layer.base, strict=True)
        self.targets.clear()
        self.active = ""

    def select(self, key, weight, strength):
        if key != self.active:
            self.reset()
            if key:
                self._install(weight)
                self.active = key
        for layer in self.targets.values():
            layer.strength = strength

    def _install(self, weight):
        checked = weight["checked"]
        layers = {}
        file = plain_path(Path(weight["path"]))
        if file_stamp(file.stat()) != weight["stamp"]:
            raise UserError("加载前本地权重已变化，请重新核对")
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            for name, layer in checked.projections.items():
                try:
                    base = self.model.get_submodule(name)
                except AttributeError as exc:
                    raise UserError(f"模型没有此投影 {name}") from exc
                layers[name] = SampleProjection(base, layer, checked.info.metadata, reader,
                                                self.device, self.dtype).eval()
        if file_stamp(file.stat()) != weight["stamp"]:
            raise UserError("加载期间本地权重已变化，请重新核对")
        for name, layer in layers.items():
            self.model.set_submodule(name, layer, strict=True)
        self.targets = layers
