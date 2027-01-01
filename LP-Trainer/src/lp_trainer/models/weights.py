"""Stream or map tensors into uninitialized modules without a second full copy."""

import sys

import torch
from safetensors import safe_open
from torch import nn

from ..files import UserError
from .frozen_reuse import reuse
from .inputs import canonical_key
from .quant import FrozenProjection, compress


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
    # Repeatedly mapping a combined Krea RAW on Windows can exhaust commit
    # before get_tensor() returns. Read one tensor at a time if the destination
    # is immediately converted. Keep mmap for native host-resident weights.
    if stream and sys.platform == "win32":
        try:
            return safe_open(filename, framework="pt", device="cpu", backend="pread")
        except TypeError as exc:
            if "backend" not in str(exc):
                raise
            # Older safetensors builds do not expose the backend parameter.
    return safe_open(filename, framework="pt", device="cpu")


def tensors(part, kind, *, select=None, stream=False):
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
                rotation = layout["rotation"] if layout else 0
                if kind == "transformer" and name.endswith(".proj.qkv.weight"):
                    prefix = name.removesuffix("qkv.weight")
                    rows = value.shape[0] // 3
                    for i, proj in enumerate("qkv"):
                        sl = slice(i * rows, (i + 1) * rows)
                        split = {k: (v[sl] if k != "levels" and v.numel() > 1 else v)
                                 for k, v in extras.items()}
                        yield prefix + proj + ".weight", value[sl], rotation, split
                else:
                    yield name, value, rotation, extras


def assign(model, part, kind, *, device="cpu", dtype=None, on_cpu=(), storage="native",
           items=None, quantize_if=None, fp32_if=None, accelerate_compression=False, stream_if=None):
    """Accept an architecture-specific, bounded tensor iterator without an extra state copy."""
    streamed = _stream_linears(model, stream_if)
    expected = {key: v.shape for key, v in model.state_dict().items()}
    model.requires_grad_(False)
    with reuse(model, part, kind, device, dtype, on_cpu, storage, streamed, accelerate_compression) as cached:
        state, replacements = cached or ({}, {})
        if not state and not replacements:
            _read(model, part, kind, device, dtype, on_cpu, storage, items, quantize_if, fp32_if,
                  accelerate_compression, streamed, expected, state, replacements)
    if missing := expected.keys() - state.keys() - replacements.keys():
        raise UserError(f"{kind} 缺少张量 {', '.join(sorted(missing)[:5])}")
    result = model.load_state_dict(state, strict=False, assign=True)
    if set(result.missing_keys) != set(replacements) or result.unexpected_keys:
        raise UserError(f"{kind} 权重不完整 {result}")
    for key, projection in replacements.items():
        model.set_submodule(key.removesuffix(".weight"), projection, strict=True)
    return model.eval()


def _read(model, part, kind, device, dtype, on_cpu, storage, items, quantize_if, fp32_if,
          accelerate_compression, streamed, expected, state, replacements):
    iterator = items if items is not None else tensors(part, kind)
    cuda_compress = accelerate_compression and torch.device(device).type == "cuda"
    for key, value, rotation, extras in iterator:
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
            shape = (shape[0], shape[1] * 2)
        if (key not in expected or key in state or key in replacements or expected[key] != shape):
            raise UserError(f"{kind} 中的张量未匹配 {key} {tuple(shape)}")
        paged = key.startswith(on_cpu)
        where = "cpu" if paged or (streamed and key.rpartition(".")[0] in streamed) else device
        keep_float = fp32_if(key) if fp32_if is not None else key == "rope.bands"
        target = torch.float32 if keep_float else dtype or value.dtype
        if not extras and not value.is_floating_point():
            target = value.dtype
        quantize = storage != "native" and (quantize_if(key) if quantize_if is not None else
                                             kind == "transformer" and key.startswith("layers.") and ".proj." in key)
        if extras or paged or quantize:
            leaf = model.get_submodule(key.removesuffix(".weight"))
            embed = isinstance(leaf, nn.Embedding)
            if not (isinstance(leaf, nn.Linear) and leaf.bias is None or embed):
                raise UserError(f"不支持压缩含偏置或非线性投影 {key}")
            if embed and "relative" in extras:
                raise UserError("词嵌入仅支持 INT8 / FP8 或浮点权重")
            if extras:
                value = value.to(where)
                extras = {k: v.to(where) for k, v in extras.items()}
            elif quantize:
                if paged and cuda_compress:
                    try:
                        value, extras["scale"] = compress(value, storage, scratch_device=device)
                    except torch.cuda.OutOfMemoryError:
                        # No mutation of the mapped weight has occurred. Fall back
                        # after leaving the failed CUDA allocation's traceback.
                        cuda_compress = False
                if not (paged and cuda_compress):
                    value, extras["scale"] = compress(value.to(where), storage)
            else:
                value = value.to(device=where, dtype=target)
            replacements[key] = FrozenProjection(value, rotation=rotation, embedding=embed,
                                                  dtype=target, **extras)
        else:
            state[key] = value.to(device=where, dtype=target)
