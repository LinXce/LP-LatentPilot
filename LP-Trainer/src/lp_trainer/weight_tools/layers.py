"""Projection adapters only. An unsupported tensor is reported, never silently dropped."""

from collections import defaultdict
from dataclasses import dataclass

from ..components.adapters.structured import HADA, OFT, butterfly_shape
from ..files import UserError
from .headers import scalar

DOWN = "lora_down.weight"
UP = "lora_up.weight"
MAGNITUDE = "dora_scale"
W1 = "lokr_w1"
W2 = "lokr_w2"
W2A = "lokr_w2_a"
W2B = "lokr_w2_b"
_FLOATS = {"F16", "BF16", "F32", "F64"}
_LORA = {
    "standard": ("." + DOWN, "." + UP),
    "ab": (".lora_A.weight", ".lora_B.weight"),
    "short": (".lora_A", ".lora_B"),
    "default": (".lora_A.default.weight", ".lora_B.default.weight"),
    "dotted": (".lora.down.weight", ".lora.up.weight"),
    "diffusers": ("_lora.down.weight", "_lora.up.weight"),
    "linear": (".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight"),
}
_SUFFIXES = {s: (role, style) for style, pair in _LORA.items() for role, s in zip((DOWN, UP), pair, strict=True)}
_SUFFIXES.update({"." + key: (key, "lokr") for key in (W1, W2, W2A, W2B)})
_SUFFIXES.update({"." + key: (key, "loha") for key in HADA})
_SUFFIXES["." + OFT] = (OFT, "boft")
_SUFFIXES[".alpha"] = ("alpha", "")
_SUFFIXES["." + MAGNITUDE] = (MAGNITUDE, "")


@dataclass
class Layer:
    prefix: str
    keys: dict
    style: str
    adapter: str
    shape: tuple[int, int] | None
    rank: int | None
    alpha: float | None
    dtypes: list[str]
    issues: list[str]
    alpha_dtype: str | None
    factor: int | None = None
    stages: int | None = None

    def matches(self, expected):
        # Butterfly blocks encode the output dimension only.
        return self.shape == expected or (self.adapter == "boft" and self.shape == (0, expected[1]))

    def describe(self):
        return dict(prefix=self.prefix, adapter=self.adapter, style=self.style, shape=self.shape,
                    **({"stages": self.stages} if self.stages else {}),
                    rank=self.rank, alpha=self.alpha, factor=self.factor, dtypes=self.dtypes,
                    alpha_dtype=self.alpha_dtype, issues=list(self.issues))


def _matrices(info, layer):
    shapes = {}
    for role, key in layer.keys.items():
        if role == "alpha":
            continue
        shape = info.tensors[key]["shape"]
        if role == OFT:
            if len(shape) != 4 or min(shape) < 1 or shape[2] != shape[3]:
                raise UserError("BOFT 需要四维正交块 [级数, 组数, 块宽, 块宽]")
        elif len(shape) != 2 or min(shape) < 1:
            raise UserError("仅支持非空二维投影矩阵")
        shapes[role] = shape
    if layer.adapter == "boft":
        if set(shapes) != {OFT} or (layer.alpha is not None and layer.alpha < 0):
            raise UserError("BOFT 仅支持正交块和非负约束")
        stages, groups, width, _ = shapes[OFT]
        cols, rows = 0, groups * width
        butterfly_shape(rows, width, stages)
        layer.factor, layer.stages = width, stages
    elif layer.adapter == "loha":
        if set(shapes) != set(HADA):
            raise UserError("LoHa 需要两对完整的低秩矩阵")
        a, b, c, d = (shapes[key] for key in HADA)
        rows, rank = a
        if a != c or b != d or b[0] != rank:
            raise UserError("LoHa 两对矩阵的投影维度或秩不一致")
        layer.rank, cols = rank, b[1]
    elif layer.adapter == "lora":
        magnitude = shapes.pop(MAGNITUDE, None)
        if set(shapes) != {DOWN, UP}:
            raise UserError("缺少成对的 LoRA 降维和升维矩阵")
        rank, cols = shapes[DOWN]
        rows, other = shapes[UP]
        if rank != other:
            raise UserError("LoRA 上下投影的 Rank 不一致")
        if magnitude is not None and tuple(magnitude) != (rows, 1):
            raise UserError("DoRA 幅度必须为每个输出通道一个值，形状为 [输出维数, 1]")
        layer.rank = rank
    else:
        if W1 not in shapes:
            raise UserError("缺少 LoKr 第一矩阵")
        a, b = shapes[W1]
        if set(shapes) == {W1, W2}:
            rows, cols = shapes[W2]
            layer.rank = 0
        elif set(shapes) == {W1, W2A, W2B}:
            rows, rank = shapes[W2A]
            other, cols = shapes[W2B]
            if rank != other:
                raise UserError("LoKr 第二矩阵分解秩不一致")
            layer.rank = rank
        else:
            raise UserError("LoKr 第二矩阵不完整或同时包含两种表示")
        if a == b:
            layer.factor = a
        rows, cols = rows * a, cols * b
    layer.shape = (cols, rows)


def layers(path, info):
    groups = defaultdict(list)
    unmatched = []
    for key in info.tensors:
        for suffix, (role, style) in _SUFFIXES.items():
            if key.endswith(suffix) and len(key) > len(suffix):
                groups[key[:-len(suffix)]].append((key, role, style))
                break
        else:
            unmatched.append(key)
    result = []
    with path.open("rb") as stream:
        for prefix, entries in groups.items():
            types = {style for _, _, style in entries if style}
            if not types:
                unmatched.extend(key for key, _, _ in entries)
                continue
            keys = {role: key for key, role, _ in entries}
            style = next(iter(types)) if len(types) == 1 else "mixed"
            adapter = "lora" if style in _LORA else style
            dtypes = sorted({info.tensors[key]["dtype"] for role, key in keys.items() if role != "alpha"})
            layer = Layer(prefix, keys, style, adapter, None, None, None, dtypes, [], None)
            result.append(layer)
            if len(keys) != len(entries) or len(types) != 1:
                layer.issues.append("存在重复投影或混合的矩阵命名")
                continue
            if not set(dtypes) <= _FLOATS:
                layer.issues.append("暂不支持此矩阵精度")
            if "alpha" in keys:
                layer.alpha_dtype = info.tensors[keys["alpha"]]["dtype"]
                try:
                    layer.alpha = scalar(stream, info, keys["alpha"])
                except UserError as exc:
                    layer.issues.append(str(exc))
            try:
                _matrices(info, layer)
            except UserError as exc:
                layer.issues.append(str(exc))
    return result, unmatched
