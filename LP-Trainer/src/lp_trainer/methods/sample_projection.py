"""Frozen inference-only projections. Keep the base tensors intact between matrix rows."""

from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from ..components.adapters.structured import HADA, OFT
from ..files import UserError, file_stamp, plain_path
from ..sample_weights import scale
from ..weight_tools.layers import DOWN, MAGNITUDE, UP, W1, W2, W2A, W2B
from .boft import rotate_output, rotation_delta
from .loha import hadamard


class SampleProjection(nn.Module):
    def __init__(self, base, layer, metadata, reader, device, dtype):
        super().__init__()
        if (getattr(base, "in_features", None), getattr(base, "out_features", None)) != layer.shape:
            raise UserError(f"本地权重投影与实际模型不匹配 {layer.prefix}")
        self.base = base
        self.multiplier = scale(layer, metadata)
        self.strength = 1.
        self.matrices = {}
        self.rotations = None
        self.gain = None
        self.comfy = metadata.get("lp_dora") == "comfy_base"
        for role, name in layer.keys.items():
            if role == "alpha":
                continue
            value = reader.get_tensor(name).to(dtype=torch.float32 if role in (MAGNITUDE, OFT) else dtype)
            if not torch.isfinite(value).all():
                raise UserError(f"权重包含非法数值或精度溢出 {name}")
            if role == OFT:
                self.rotations = rotation_delta(value.to(device), layer.alpha or 0.).to(dtype)
            else:
                self.matrices[role] = value.to(device=device, copy=True)

    def forward(self, x):
        frozen = self.base(x)
        if not self.strength:
            return frozen
        w = self.matrices
        if self.rotations is not None:
            return rotate_output(self.base, frozen, self.rotations, self.strength, x.dtype)
        if HADA[0] in w:
            delta = hadamard(x, *(w[key].to(x.dtype) for key in HADA))
        elif DOWN in w:
            delta = F.linear(F.linear(x, w[DOWN].to(x.dtype)), w[UP].to(x.dtype))
            if MAGNITUDE in w:
                from .dora import apply_direction, comfy_norm, direction_norm, squared_rows

                if self.gain is None:
                    squared = squared_rows(self.base, x.device)
                    norm = (comfy_norm(squared) if self.comfy else
                            direction_norm(self.base, squared, w[DOWN], w[UP], self.multiplier))
                    self.gain = w[MAGNITUDE] / norm
                return apply_direction(self.base, frozen, delta, self.gain, self.multiplier, self.strength)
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
