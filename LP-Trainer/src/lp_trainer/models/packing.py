"""Offline frozen-weight copy planning. Header inspection never imports torch."""

import json
import math
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..files import UserError, file_stamp, fingerprint, plain_path
from . import grouped, text_storage
from .nvfp4_headers import aligned
from .projection_storage import DENSE_LABELS

FORMATS = {"int8": "INT8", "int8_convrot": "INT8 ConvRot", "fp8": "FP8 E4M3",
           "w6a8": "W6A8 ConvRot", "nvfp4": "NVFP4"}
TEXT_FORMATS = ("int8", "int8_convrot", "fp8", "w6a8")
_WIDTH = {"F16": 2, "BF16": 2, "F32": 4, "I64": 8, "I8": 1, "U8": 1, "F8_E4M3": 1}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    pack: bool
    offset: int

    @property
    def size(self):
        return math.prod(self.shape) * _WIDTH[self.dtype]


@dataclass(frozen=True)
class Plan:
    base: str
    mode: str
    signature: str
    inputs: tuple[Path, ...]
    parts: tuple[tuple[Path, tuple[Tensor, ...]], ...]
    config: Path | None
    source: dict
    header: bytes
    marker: bytes
    file_size: int
    component: str = "transformer"
    protected: tuple[str, ...] = ()

    def check(self):
        if self.signature != _signature(self.base, self.mode, self.inputs, self.component, self.protected):
            raise UserError("量化期间源文件有变化，请重新预览")

    @property
    def filename(self):
        suffix = "-text" if self.component == "text_encoder" else ""
        return f"lp-{self.base.replace('_', '-')}{suffix}-{self.mode.replace('_', '-')}.safetensors"

    @property
    def preserved(self):
        if self.component != "text_encoder":
            return {}
        return dict(Counter(DENSE_LABELS[t.dtype] for _, rows in self.parts for t in rows
                            if not t.pack and text_storage.projection(t.name, t.shape) and t.dtype in DENSE_LABELS))

    @property
    def summary(self):
        matrices = [t for _, rows in self.parts for t in rows if t.pack]
        return {
            "base": self.base, "mode": self.mode, "precision": FORMATS[self.mode],
            "source": self.source, "count": sum(self.source.values()), "matrices": len(matrices),
            "values": sum(math.prod(t.shape) for t in matrices),
            "input_bytes": sum(p.stat().st_size for p, _ in self.parts),
            "output_bytes": self.file_size, "shards": len(self.parts),
            "component": self.component, "preserved": self.preserved,
            **({"protected": list(self.protected)} if self.protected else {}),
        }


def _signature(base, mode, inputs, component="transformer", protected=()):
    owner = base if component == "transformer" else [base, component]
    # Old all-layer copies must keep their original namespace. Bind any new
    # precision policy to both the preview proof and destination directory.
    if protected:
        owner = [owner, protected]
    return fingerprint([owner, mode, [(str(plain_path(path)), file_stamp(path.stat())) for path in inputs]])


def _marker(mode):
    if mode == "fp8":
        # LP per-row FP8 is different from ComfyUI's scalar FP8 format. Do
        # not attach a ComfyUI annotation for a different scaling contract.
        return b""
    spec = {"format": "nvfp4" if mode == "nvfp4" else "int8_tensorwise"}
    if mode == "int8_convrot":
        spec.update(convrot=True, convrot_groupsize=256)
    elif mode == "w6a8":
        spec.update(format=grouped.W6, group_size=grouped.COPY_GROUP, convrot_groupsize=grouped.COPY_ROTATION)
    encoded = json.dumps(spec, separators=(",", ":")).encode()
    return encoded.ljust((len(encoded) + 15) // 16 * 16, b" ")


def _output(base, mode, parts, component="transformer"):
    """Compute an exact, contiguous safetensors header before creating anything."""
    marker = _marker(mode)
    table = {"__metadata__": {"format": "pt", "lp_base": base, "lp_storage": mode, "lp_storage_version": "1"}}
    if component == "text_encoder":
        table["__metadata__"]["lp_component"] = component
    offset = 0

    def reserve(key, shape, dtype):
        nonlocal offset
        if key in table:
            raise UserError(f"量化副本中的张量名重复 {key}")
        end = offset + math.prod(shape) * _WIDTH[dtype]
        table[key] = dict(dtype=dtype, shape=shape, data_offsets=(offset, end))
        offset = end

    for _, tensors in parts:
        for t in tensors:
            if not t.pack:
                reserve(t.name, t.shape, t.dtype)
                continue
            prefix = t.name.removesuffix("weight")
            if mode == "w6a8":
                rows, cols = t.shape
                reserve(t.name, (rows, cols * 3 // 4), "I8")
                reserve(prefix + "weight_s_rel", (rows, cols // grouped.COPY_GROUP), "F8_E4M3")
                reserve(prefix + "weight_s_channel", (rows,), "F32")
            elif mode == "nvfp4":
                rows, cols = t.shape
                reserve(t.name, (rows, cols // 2), "U8")
                reserve(t.name + "_scale", (rows, cols // 16), "F8_E4M3")
                reserve(t.name + "_scale_2", (), "F32")
            else:
                reserve(t.name, t.shape, "F8_E4M3" if mode == "fp8" else "I8")
                reserve(prefix + ("scale_weight" if mode == "fp8" else "weight_scale"), (t.shape[0], 1), "F32")
            if marker:
                reserve(prefix + "comfy_quant", (len(marker),), "U8")
    raw = json.dumps(table, ensure_ascii=False, separators=(",", ":")).encode()
    size = ((len(raw) + 8 + 63) // 64 * 64) - 8
    if size > 99_000_000:
        raise UserError("合并后的 safetensors 文件头过大，请使用分片加载")
    header = struct.pack("<Q", size) + raw.ljust(size, b" ")
    return header, marker, len(header) + offset


def _inspect(model, paths, component):
    if component == "text_encoder":
        part = model.inspect_text_encoder(paths)
        return part, part.get("text_projection_formats", {})
    part = model.inspect_transformer(paths)
    return part, part.get("projection_formats", {})


def prepare(model, paths, mode, *, component="transformer"):
    """Validate model-specific shapes and choose only the same projections as the loader."""
    from ..weight_tools.headers import header

    if not isinstance(mode, str) or mode not in FORMATS:
        raise UserError("请选择支持的量化格式（" + "、".join(FORMATS.values()) + "）")
    if component not in ("transformer", "text_encoder"):
        raise UserError("请选择底模主干或文本编码器")
    text = component == "text_encoder"
    if text and mode not in TEXT_FORMATS:
        raise UserError("文本编码器仅支持 " + "、".join(FORMATS[key] for key in TEXT_FORMATS))
    inputs = tuple(plain_path(Path(p)) for p in paths)
    if not inputs:
        raise UserError("没有找到本地底模")
    protected = tuple(sorted(model.preserve_text_weights)) if text else ()
    signature = _signature(model.id, mode, inputs, component, protected)
    part, source = _inspect(model, inputs, component)
    if part.get("quantization") or source.keys() - DENSE_LABELS.values():
        label = "文本编码器" if text else "底模"
        raise UserError(f"{label}已含量化投影，无需二次量化。请直接使用，或改选 FP16、BF16、FP32 原始权重")
    if not source:
        raise UserError("当前组件没有可量化的线性投影")
    configs = [p for p in inputs if p.suffix.lower() == ".json" and not p.name.endswith(".index.json")]
    if len(configs) > 1:
        raise UserError("组件配置不唯一，请检查所选权重目录")
    parts = []
    encoded = Counter()
    biases = set()
    for name in part["shards"]:
        path = Path(name)
        tensors = []
        src = header(path)
        for raw, spec in sorted(src.tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
            if text and text_storage.canonical(raw) is None:
                # The text-only consumer never uses vision, MTP or logits.
                continue
            dtype, shape = spec["dtype"], tuple(spec["shape"])
            if dtype not in DENSE_LABELS and dtype != "I64":
                raise UserError(f"副本仅支持从浮点底模生成，发现 {dtype} {raw}")
            pack = (text_storage.packable(raw) and text_storage.canonical(raw) not in protected
                    if text else model.storage_projection(raw))
            if pack and (dtype not in DENSE_LABELS or len(shape) != 2 or min(shape) < 1):
                raise UserError(f"无法量化非浮点投影 {raw}")
            if pack and mode in ("int8_convrot", "w6a8") and shape[1] % grouped.COPY_ROTATION:
                raise UserError(f"{raw} 的输入宽度不支持 256 列 ConvRot 分组，请选择普通 INT8 或 FP8")
            if pack and mode == "nvfp4":
                aligned(raw, *shape)
            if text:
                if raw.endswith(".bias"):
                    biases.add(text_storage.canonical(raw).removesuffix(".bias"))
                if pack:
                    encoded[DENSE_LABELS[dtype]] += 1
            first, end = spec["data_offsets"]
            tensor = Tensor(raw, shape, dtype, pack, src.offset + first)
            if tensor.size != end - first:
                raise UserError(f"底模张量大小不匹配 {raw}")
            tensors.append(tensor)
        parts.append((path, tuple(tensors)))
    if not any(t.pack for _, ts in parts for t in ts):
        raise UserError("未匹配可量化投影")
    if text:
        kept = {text_storage.canonical(t.name) for _, rows in parts for t in rows if not t.pack}
        if protected and not set(protected).issubset(kept):
            raise UserError("缺少需要保留原精度的文本投影")
        if any(text_storage.canonical(t.name).removesuffix(".weight") in biases
               for _, rows in parts for t in rows if t.pack):
            raise UserError("当前文本编码器包含带偏置的投影，无法生成兼容副本")
        source = dict(sorted(encoded.items()))
    plan = Plan(model.id, mode, signature, inputs, tuple(parts), configs[0] if configs else None,
                source, *_output(model.id, mode, parts, component), component, protected)
    plan.check()
    return plan


def validate_component(model, plan, paths):
    part, actual = _inspect(model, paths, plan.component)
    if plan.protected and any(text_storage.canonical(key) in plan.protected for key in part["quantization"]):
        raise UserError("需要保留原精度的文本投影已被量化")
    expected = {FORMATS[plan.mode]: sum(plan.source.values()), **plan.preserved}
    if actual != expected or len(part["quantization"]) != plan.summary["matrices"]:
        raise UserError("副本回读的投影编码与预览不一致")


def validate(model, plan, directory):
    """Use the eventual consumer's reader. This also runs in the torch-free service."""
    path = plain_path(directory / plan.filename)
    if not path.is_file() or path.stat().st_size != plan.file_size:
        raise UserError("量化副本写入不完整")
    paths = [plain_path(directory / "config.json"), path] if plan.config else [path]
    validate_component(model, plan, paths)
    return path
