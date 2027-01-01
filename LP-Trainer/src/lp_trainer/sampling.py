"""Euler previews. The default schedule follows the OpenMOSS Apache-2.0 pipeline."""

import gc
import json
import random
from contextlib import contextmanager

import torch
from PIL import Image, PngImagePlugin

from . import __version__
from .components.memory import device_space
from .files import UserError, atomic_file
from .kernels.hardware import indexed_device
from .models.encoders import Images
from .plan import preview_due as due  # noqa: F401 - compatibility for preview callers


def sigmas(steps, shift):
    """Snap a shifted inference grid to the nearest discrete training time."""
    times = torch.linspace(1., shift / (999 + shift), steps)
    raw = shift * times / (1 + (shift - 1) * times)
    grid = torch.linspace(1., .001, 1000).flip(0)
    hi = torch.searchsorted(grid, raw).clamp_max_(999)
    lo = (hi - 1).clamp_min_(0)
    nearest = torch.where((raw - grid[lo]).abs() <= (grid[hi] - raw).abs(), lo, hi)
    return torch.cat((grid[nearest].unique_consecutive(), torch.zeros(1)))


@contextmanager
def isolated(model, device):
    """Even VAE initialization and failed previews must leave training RNGs untouched."""
    python = random.getstate()
    modes = [(m, m.training) for m in model.modules()]
    devices = [indexed_device(device).index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            model.eval()
            yield
    finally:
        random.setstate(python)
        for module, training in modes:
            module.training = training


def sample_for(sample, index):
    """Resolve one image without mutating the submitted config shared with the next preview."""
    row = sample["prompts"][index]
    return {**sample, **(row if isinstance(row, dict) else {"prompt": row})}


def largest_sample(sample):
    return max((sample_for(sample, i) for i in range(len(sample.get("prompts", [])))),
               key=lambda row: row["width"] * row["height"], default=sample)


def denoise(run, model, reader, device, step, index, *, schedule=None):
    sample = sample_for(run.cfg["sample"], index)
    seed = sample["seed"] + index
    conds = run.inputs["conditions"]
    positive = reader.tensor(conds[str(index)], "text", device)
    negative = reader.tensor(conds["negative"], "text", device) if sample["guidance"] > 1 else None
    channels = run.parts["transformer"]["config"]["latent_channels"]
    stride = run.component.stride
    shape = (1, channels, sample["height"] // stride, sample["width"] // stride)
    noise = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(shape, generator=noise, dtype=torch.float32).to(device)
    times = (schedule or sigmas)(sample["steps"], sample["shift"]).to(device)
    # Keep at most two projected conditions. All tensors go out of scope
    # before the VAE is loaded, even on cancellation or sampling failure.
    conditions = {}
    for i in range(len(times) - 1):
        if run.stopping():
            return None
        t = times[i:i + 1] * 1000
        pred = model(latent, t, positive, preview_cache=conditions).float()
        if negative is not None:
            if run.stopping():
                return None
            uncond = model(latent, t, negative, skip_layer=sample.get("skip_layer", -1),
                           preview_cache=conditions).float()
            pred = uncond + sample["guidance"] * (pred - uncond)
        latent.add_((times[i + 1] - times[i]) * pred)
        run.emit("sample_progress", step=step, index=index, iteration=i + 1,
                 iterations=len(times) - 1)
    if not torch.isfinite(latent).all():
        raise UserError("采样去噪结果含非有限值")
    return latent


def decode(run, latent, device, *, image_factory=None, cache=None):
    factory = image_factory or Images
    policy = run.cfg["sample"]["decode_device"]
    runtime = run.cfg.get("runtime", {})
    if policy == "cpu" or (policy == "auto" and runtime.get("low_vram")):
        device = torch.device("cpu")
    if policy == "auto" and device.type == "cuda" and device_space(device, runtime)[1] < 2 * 2**30:
        torch.cuda.empty_cache()
        if device_space(device, runtime)[1] < 2 * 2**30:
            device = torch.device("cpu")

    def apply(target):
        decoder = cache.get(target) if cache is not None else None
        if decoder is None:
            if cache is not None:
                cache.clear()
            decoder = factory(run.parts, run.cfg, target, run.emit)
        pixels = decoder.decode(latent)
        if cache is not None:
            # Never keep a decoder across training updates. Leave headroom
            # for subsequent denoising even when prompt lengths differ.
            if target.type == "cpu" or device_space(target, runtime)[1] >= 3 * 2**30:
                cache[target] = decoder
            else:
                cache.clear()
        return pixels, str(target)

    try:
        return apply(device)
    except torch.cuda.OutOfMemoryError:
        if policy != "auto" or device.type != "cuda":
            raise
    # Release the failed allocation's stack before retrying.
    if cache is not None:
        cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    run.emit("warning", message="采样解码显存不足，本次改用 CPU")
    return apply(torch.device("cpu"))


def _write(run, pixels, step, epoch, index, device, *, schedule=None):
    cfg = sample_for(run.cfg["sample"], index)
    seed = cfg["seed"] + index
    manual = getattr(run, "resources", {}).get("manual_offset")
    if manual is not None:
        index += manual
    file = run.directory / "samples" / f"step_{step:08d}-{index+1:02d}-seed_{seed}.png"
    image = Image.fromarray(pixels.contiguous().numpy())
    if image.size != (cfg["width"], cfg["height"]):
        raise UserError(f"解码尺寸不符 {image.size}")
    info = PngImagePlugin.PngInfo()
    meta = {k: cfg[k] for k in ("steps", "shift", "guidance", "skip_layer", "negative_prompt") if k in cfg}
    meta.update(seed=seed, prompt=cfg["prompt"], step=step, epoch=epoch,
                **run.selection.ids, architecture=run.component.architecture,
                variant=run.component.variant, run_id=run.run_id, engine_version=__version__,
                sampler="euler", iterations=len((schedule or sigmas)(cfg["steps"], cfg["shift"])) - 1,
                width=image.width, height=image.height, decode_device=device,
                ema=bool(cfg["use_ema"] and step), precision=run.cfg["training"]["precision"],
                base_storage=run.cfg["runtime"]["base_storage"])
    if manual is not None:
        meta["manual"] = True
    if trial := getattr(run, "resources", {}).get("trial"):
        meta.update(trial=trial, ema=trial["ema"], adapter=trial.get("adapter", meta["adapter"]))
    info.add_itxt("lp_trainer", json.dumps(meta, ensure_ascii=False))
    with atomic_file(file, replace=False) as tmp:
        image.save(tmp, format="PNG", pnginfo=info)
    run.emit("sample", **run.selection.ids, step=step, epoch=epoch, index=index, seed=seed, decode_device=device,
             width=image.width, height=image.height,
             ema=meta["ema"], iterations=meta["iterations"],
             path=file.relative_to(run.directory).as_posix())


def _denoise_one(run, model, reader, device, step, index, schedule, cache):
    args = (run, model, reader, device, step, index)
    options = {"schedule": schedule} if schedule else {}
    try:
        return denoise(*args, **options)
    except torch.cuda.OutOfMemoryError:
        if not cache or device not in cache or device.type != "cuda":
            raise
    # Longer prompts may still need the decoder's space. Retry with the
    # same local seed only after the exception and cached decoder are gone.
    cache.clear()
    torch.cuda.empty_cache()
    if run.stopping():
        return None
    run.emit("warning", message="已释放上一张样图的解码器，使用相同种子重试当前提示词")
    return denoise(*args, **options)


def preview(run, model, reader, device, step, epoch, *, image_factory=None, schedule=None, schedule_for=None):
    """Sample the current adapter. Optional previews must never cost a checkpoint."""
    failed = 0
    count = len(run.cfg["sample"]["prompts"])
    cache = {} if count > 1 else None
    with isolated(model, device):
        for index in range(count):
            if run.stopping():
                break
            run.emit("sampling", step=step, epoch=epoch, index=index)
            try:
                current = schedule_for(sample_for(run.cfg["sample"], index)) if schedule_for else schedule
                latent = _denoise_one(run, model, reader, device, step, index, current, cache)
                if latent is None or run.stopping():
                    break
                pixels, where = decode(run, latent, device, image_factory=image_factory, cache=cache)
                del latent
                _write(run, pixels, step, epoch, index, where, schedule=current)
            except (RuntimeError, OSError, ValueError, MemoryError) as exc:
                if cache is not None:
                    cache.clear()
                failed += 1
                run.emit("sample_error", step=step, index=index,
                         error_type=type(exc).__name__, message=str(exc))
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    if cache is not None:
        cache.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return failed
