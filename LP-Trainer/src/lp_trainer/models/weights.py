"""Stream or map tensors into uninitialized modules without a second full copy."""

import sys
from contextlib import nullcontext

import torch
from safetensors import safe_open
from torch import nn

from ..files import UserError
from ..tensor_index import open_index, windowed
from . import grouped
from .frozen_reuse import reuse
from .inputs import canonical_key
from .load_progress import track
from .projection_storage import COMPRESSED_STORAGE, DENSE_STORAGE, STORAGE_MODES
from .quant import FrozenProjection, compress, grouped_width


class _HostLinear(nn.Linear):
    """Frozen, infrequent conditioning projections, including biased layers."""

    def forward(self, x):
        bias = self.bias.to(x.device, non_blocking=True) if self.bias is not None else None
        return torch.nn.functional.linear(x, self.weight.to(x.device, non_blocking=True), bias)


def _stream_linears(model, select):
    if select is None:
        return ()
    # Change only explicitly selected plain Linear leaves prior to loading.
    # Their names, state dicts and type checks stay compatible with adapters.
    names = set()
    for name, layer in list(model.named_modules()):
        if name and type(layer) is nn.Linear and select(name):
            parked = _HostLinear(layer.in_features, layer.out_features, layer.bias is not None, device="meta")
            # Decoder layers may already have file-backed weights. Preserve
            # the original tensor objects and training flag in both cases.
            parked.weight, parked.bias = layer.weight, layer.bias
            parked.train(layer.training)
            model.set_submodule(name, parked, strict=True)
            names.add(name)
    return names


def stream_text_projections(layer):
    """Leave Qwen projection parameters on the host between calls.

    Other layer tensors (norms, convolution, decay) still move together.
    File-backed projections are restored by functional_call without copying.
    """
    names = _stream_linears(layer, lambda _: True)
    for name, part in layer.named_modules():
        if type(part) is FrozenProjection and not part.embedding:
            part.low_vram = True
            names.add(name)
    return names


def _reader(filename, stream):
    # A torch whole-file mapping can briefly reserve twice the size of a
    # combined checkpoint. Window large Windows files, including native
    # weights retained on CPU. Leave small files and POSIX readers alone.
    if windowed(filename):
        from .tensor_views import TensorViews

        return open_index(filename, TensorViews)
    return _direct_reader(filename, stream)


def _direct_reader(filename, stream):
    if stream and sys.platform == "win32":
        try:
            return safe_open(filename, framework="pt", device="cpu", backend="pread")
        except TypeError as exc:
            if "backend" not in str(exc):
                raise
            # Older safetensors builds do not expose the backend parameter.
    return safe_open(filename, framework="pt", device="cpu")


def _valid_group_scales(values):
    pieces = values.reshape(-1).split(2**20)
    if values.dtype == torch.float8_e4m3fn:
        # 0x7f and 0xff are NaNs. Avoid allocating a full FP32 matrix here.
        return all(v.view(torch.uint8).bitwise_and(127).amax().item() < 127 for v in pieces)
    return all(torch.isfinite(v).all() for v in pieces)


def tensors(part, kind, *, select=None, stream=False, storage="native"):
    auxiliary = set(part.get("auxiliary", ()))
    for filename in part["shards"]:
        with _reader(filename, stream) as f:
            for key in f.keys():
                name = canonical_key(kind, key)
                if name is None or key in auxiliary:
                    continue
                if select is not None:
                    name = select(name)
                    if name is None:
                        continue
                value = f.get_tensor(key)
                if (kind == "vae" and ".mid.attn_1." in key and value.ndim == 4
                        and value.shape[-2:] == (1, 1)):
                    value = value[:, :, 0, 0]
                layout = part.get("quantization", {}).get(key)
                extras = {}
                if layout:
                    extras = {role: f.get_tensor(k) for role, k in layout["tensors"].items()}
                    if "relative" in extras:
                        if extras["relative"].dtype == torch.uint8:
                            extras["relative"] = extras["relative"].view(torch.float8_e4m3fn)
                        if layout["format"] == grouped.W4 and "levels" not in extras:
                            extras["levels"] = torch.arange(-8, 8, dtype=torch.float32, device="cpu")
                    if layout.get("unit_scale"):
                        extras["scale"] = torch.ones((), dtype=torch.float32, device="cpu")
                    if (scale := extras.get("scale")) is not None:
                        # Validate once while the small side tensor is on the
                        # host. Never synchronize the GPU in a forward pass.
                        values = scale.float()
                        if not torch.isfinite(values).all() or (values < 0).any():
                            raise UserError(f"量化比例包含非有限值或负值 {key}")
                    if "relative" in extras and (("levels" in extras and not torch.isfinite(extras["levels"].float()).all())
                                                  or not _valid_group_scales(extras["relative"])):
                        raise UserError(f"分组比例或码表包含非有限值 {key}")
                rotation = layout["rotation"] if layout else 0
                if kind == "transformer" and name.endswith(".proj.qkv.weight"):
                    prefix = name.removesuffix("qkv.weight")
                    rows = value.shape[0] // 3
                    if not layout and storage == "nvfp4":
                        from .nvfp4_load import factor_for

                        # Match the model-manager copy, which quantizes the
                        # unsplit projection with one shared FP32 factor.
                        extras["shared_factor"] = factor_for(name, value)
                    for i, proj in enumerate("qkv"):
                        sl = slice(i * rows, (i + 1) * rows)
                        split = {k: (v[sl] if k != "levels" and v.numel() > 1 else v)
                                 for k, v in extras.items()}
                        yield prefix + proj + ".weight", value[sl], rotation, split
                else:
                    yield name, value, rotation, extras


def assign(model, part, kind, *, device="cpu", dtype=None, on_cpu=(), storage="native",
           items=None, quantize_if=None, fp32_if=None, accelerate_compression=False, stream_if=None, encoder=None):
    """Accept an architecture-specific, bounded tensor iterator without an extra state copy."""
    if storage not in STORAGE_MODES:
        raise UserError(f"未知的底模存储精度 {storage}")
    streamed = _stream_linears(model, stream_if)
    expected = {key: v.shape for key, v in model.state_dict().items()}
    model.requires_grad_(False)

    def eligible(key):
        if quantize_if is not None:
            return quantize_if(key)
        return kind == "transformer" and key.startswith("layers.") and ".proj." in key

    with reuse(model, part, kind, device, dtype, on_cpu, storage, streamed, accelerate_compression) as cached:
        state, replacements = cached or ({}, {})
        if not state and not replacements:
            iterator = items if items is not None else tensors(part, kind, storage=storage)
            source = nullcontext(iterator)
            if kind == "transformer" and storage == "nvfp4" and encoder is not None:
                from .scale_pipeline import preparing

                source = preparing(iterator, part, expected, eligible, encoder)
            elif (encoder is None and accelerate_compression and storage in ("int8", "fp8")
                  and torch.device(device).type == "cuda"):
                from .load_compression import LoadEncoder

                encoder = LoadEncoder(device, storage, fused=False)
            with source as rows:
                _read(track(rows, part, kind, eligible), model, kind, device, dtype, on_cpu, storage,
                      eligible, fp32_if, streamed, expected, state, replacements, encoder)
    if missing := expected.keys() - state.keys() - replacements.keys():
        raise UserError(f"{kind} 缺少张量 {', '.join(sorted(missing)[:5])}")
    result = model.load_state_dict(state, strict=False, assign=True)
    if set(result.missing_keys) != set(replacements) or result.unexpected_keys:
        raise UserError(f"{kind} 权重不完整 {result}")
    for key, projection in replacements.items():
        model.set_submodule(key.removesuffix(".weight"), projection, strict=True)
    return model.eval()


def _storage_dtype(value, key, storage):
    dtype = torch.float16 if storage == "fp16" else torch.bfloat16
    if value.dtype != dtype and (dtype == torch.float16 or value.dtype == torch.float32):
        # Reduce in the source type before narrowing. Never materialize a
        # full FP32 copy of a BF16 projection just to validate its range.
        low, high = torch.aminmax(value)
        limit = torch.finfo(dtype).max
        if not (-limit <= float(low) and float(high) <= limit):
            raise UserError(f"{key} 超出 {storage.upper()} 有限范围，请改用更高精度的底模存储")
    return dtype


def _read(rows, model, kind, device, dtype, on_cpu, storage, eligible, fp32_if,
          streamed, expected, state, replacements, encoder):
    for key, value, rotation, extras in rows:
        if isinstance(value, FrozenProjection):
            dims = (value.out_features, value.in_features)
            if (key not in expected or key in state or key in replacements or expected[key] != dims
                    or extras or rotation or not key.endswith(".weight")
                    or not isinstance(leaf := model.get_submodule(key.removesuffix(".weight")), nn.Linear)
                    or leaf.bias is not None or value.embedding):
                raise UserError(f"{kind} 中的压缩投影未匹配 {key} {dims}")
            replacements[key] = value.requires_grad_(False)
            continue
        shape = value.shape
        if "relative" in extras:
            shape = (shape[0], grouped_width(shape[1], extras.get("levels")))
        elif "block_scale" in extras:
            shape = (shape[0], shape[1] * 2)
        if (key not in expected or key in state or key in replacements or expected[key] != shape):
            raise UserError(f"{kind} 中的张量未匹配 {key} {tuple(shape)}")
        paged = key.startswith(on_cpu)
        where = "cpu" if paged or (streamed and key.rpartition(".")[0] in streamed) else device
        keep_float = fp32_if(key) if fp32_if is not None else key == "rope.bands"
        target = torch.float32 if keep_float else dtype or value.dtype
        if not extras and not value.is_floating_point():
            target = value.dtype
        quantize = storage in COMPRESSED_STORAGE and eligible(key)
        stored = target
        if storage in DENSE_STORAGE and not extras and not keep_float and eligible(key):
            stored = _storage_dtype(value, key, storage)
        if extras or paged or quantize or stored != target:
            leaf = model.get_submodule(key.removesuffix(".weight"))
            embed = isinstance(leaf, nn.Embedding)
            if not (isinstance(leaf, nn.Linear) and leaf.bias is None or embed):
                raise UserError(f"不支持压缩含偏置或非线性投影 {key}")
            if embed and "relative" in extras:
                raise UserError("词嵌入仅支持 INT8 / FP8 或浮点权重")
            if quantize and storage == "nf4" and not extras:
                from .nf4 import load_projection

                if kind != "transformer" or embed or rotation:
                    raise UserError(f"不支持此 NF4 投影 {key}")
                replacements[key] = load_projection(value, where, target, scratch_device=device)
                continue
            if quantize and storage == "nvfp4" and (not extras or extras.keys() == {"shared_factor"}):
                from .nvfp4_load import load_projection

                if kind != "transformer" or embed or rotation:
                    raise UserError(f"不支持此 NVFP4 投影 {key}")
                replacements[key] = load_projection(key, value, where, target, factor=extras.get("shared_factor"),
                                                    encoder=encoder)
                continue
            if "block_scale" in extras:
                from .nvfp4_storage import PackedProjection

                if kind != "transformer" or embed or rotation:
                    raise UserError(f"不支持此 NVFP4 投影 {key}")
                # Validate and unswizzle on CPU before transferring anything.
                # A QKV slice starts on a 128-row boundary (checked in headers).
                replacements[key] = PackedProjection(value, dtype=dtype, **extras).to(where)
                continue
            if extras:
                value = value.to(where)
                extras = {k: v.to(where) for k, v in extras.items()}
            elif quantize:
                value, extras["scale"] = (encoder.convert(value, where, paged=paged)
                                          if encoder is not None else compress(value.to(where), storage))
            else:
                value = value.to(device=where, dtype=stored)
            replacements[key] = FrozenProjection(value, rotation=rotation, embedding=embed,
                                                  dtype=target, **extras)
        else:
            state[key] = value.to(device=where, dtype=target)
