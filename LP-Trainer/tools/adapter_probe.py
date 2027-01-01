"""ComfyUI-side CPU probe. No imports from the training Python environment."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def loader(source):
    if not (source / "comfy" / "lora.py").is_file():
        raise ValueError("请指定可信的本地 ComfyUI 根目录")
    sys.dont_write_bytecode = True
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(source))
    from comfy.cli_args import args

    args.cpu = True
    args.disable_xformers = True
    args.use_pytorch_cross_attention = True
    import comfy.lora
    import comfy.model_base
    import comfyui_version
    import torch

    print(f"ComfyUI {comfyui_version.__version__}, PyTorch {torch.__version__}, CPU")
    return comfy, torch


def probe(comfy, torch, job):
    cls = getattr(comfy.model_base, job["cls"])
    state = {k: torch.empty(shape, device="meta") for k, shape in job["base"].items()}

    class ShapeModel(cls):
        def __init__(self):
            self.model_config = SimpleNamespace(unet_config={"layers": job["depth"]})

        def state_dict(self):
            return state

    return state, comfy.lora.model_lora_keys_unet(ShapeModel(), {})


def butterfly(torch, patch, key, blocks, layer):
    # The rotation acts on output channels and is independent of input width.
    # A few random columns exercise every group without a dense model allocation.
    origin = torch.randn(layer.shape[1], 8, generator=torch.Generator().manual_seed(38))
    _, groups, width, _ = blocks.shape
    skew = blocks - blocks.transpose(-1, -2)
    if layer.alpha:
        skew *= (layer.alpha / (skew.norm() + 1e-8)).clamp_max(1.)
    eye = torch.eye(width)
    residuals = torch.linalg.solve(eye - skew, 2 * skew)
    for strength in (-1., 0., .75, 1.):
        w = origin
        for stage, residual in enumerate(residuals):
            span = (width // 2) << stage
            order = torch.arange(len(origin)).reshape(-1, 2, span).transpose(1, 2).reshape(-1)
            change = residual @ w[order].reshape(groups, width, -1)
            w = w + strength * change.flatten(0, 1)[order.argsort()]
        actual = patch.calculate_weight(origin.clone(), key, strength, 1., None, lambda x: x)
        torch.testing.assert_close(actual, origin + strength * (w - origin), rtol=1e-5, atol=3e-6)
    return bool(torch.count_nonzero(skew))


def numerical(torch, patch, key, state, layer):

    def data(role):
        return state[layer.keys[role]].float()

    if layer.adapter == "boft":
        return butterfly(torch, patch, key, data("oft_blocks"), layer)
    if layer.adapter == "loha":
        delta = (data("hada_w1_a") @ data("hada_w1_b")) * (data("hada_w2_a") @ data("hada_w2_b"))
    elif layer.adapter == "lora":
        delta = data("lora_up.weight") @ data("lora_down.weight")
    else:
        right = data("lokr_w2_a") @ data("lokr_w2_b") if layer.rank else data("lokr_w2")
        delta = torch.kron(data("lokr_w1"), right)
    scale = layer.alpha / layer.rank if layer.rank and layer.alpha is not None else 1.
    # Check both Slider endpoints and the zero setting with the consumer's own
    # patch math. Never patch any real base weights.
    origin = torch.zeros_like(delta)
    expected = delta * scale
    if "dora_scale" in layer.keys:
        # A zero reference would turn the local output-axis denominator into
        # epsilon. Use a finite, nonuniform reproducible matrix for this probe.
        origin.normal_(generator=torch.Generator().manual_seed(38), std=delta.shape[1] ** -.5)
        combined = origin + expected
        if layer.dora == "comfy_base":
            denom = origin.norm(dim=1, keepdim=True) + torch.finfo(origin.dtype).eps
        else:
            denom = combined.norm(dim=1, keepdim=True).clamp_min(1e-12)
        expected = combined * (data("dora_scale") / denom) - origin
    for strength in (-1., 0., .75, 1.):
        actual = patch.calculate_weight(origin.clone(), key, strength, 1., None, lambda x: x)
        torch.testing.assert_close(actual, origin + expected * strength, rtol=1e-5, atol=1e-6)
        del actual
    return bool(torch.count_nonzero(delta))


def check(comfy, torch, job):
    import hashlib

    from safetensors.torch import load_file

    file = Path(job["file"])
    h = hashlib.sha256()
    with file.open("rb") as stream:
        while block := stream.read(2**20):
            h.update(block)
    if h.hexdigest() != job["sha256"]:
        raise ValueError("文件在检查后发生了变化")
    base, mapping = probe(comfy, torch, job)
    state = load_file(file, device="cpu")
    patches = comfy.lora.load_lora(state, mapping, log_missing=False)
    entries = job["layers"]
    if len(patches) != len(entries):
        raise ValueError(f"ComfyUI 命中 {len(patches)} / {len(entries)} 层，请核对命名或转换文件")
    tested = nonzero = 0
    for row in entries:
        layer = SimpleNamespace(**row)
        item = mapping[layer.prefix]
        dest, offset = item if isinstance(item, tuple) else (item, None)
        shape = list(base[dest].shape)
        if offset is not None:
            dim, start, length = offset
            if (dim != 0 or layer.part is None or start != layer.part * length or shape[dim] != 3 * length):
                raise ValueError(f"QKV 偏移不匹配 {layer.prefix}")
            shape[dim] = length
        if dest != layer.target or list(reversed(shape)) != layer.shape:
            raise ValueError(f"ComfyUI 投影或尺寸不匹配 {layer.prefix}")
        patch = patches[item]
        if tested < job["count"]:
            nonzero += numerical(torch, patch, dest, state, layer)
            tested += 1
    print(f"PASS {file.name} | {job['model']} {job['adapter']} | mapped {len(entries)} | "
          f"calculated {tested} ({nonzero} nonzero)")


if __name__ == "__main__":
    comfy, torch = loader(Path(sys.argv[1]).resolve(strict=True))
    with torch.inference_mode():
        for job in json.loads(sys.stdin.buffer.read()):
            check(comfy, torch, job)
