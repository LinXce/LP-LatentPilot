"""Per-projection input moments. Only the training worker imports torch."""

import random
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from ..files import UserError, atomic_file, fingerprint, plain_path


def _read(path, targets, kind, cache_key=None):
    result = {}
    with safe_open(path, framework="pt", device="cpu") as source:
        if cache_key and source.metadata() != {"key": cache_key, "kind": kind}:
            raise UserError("通道校准缓存来源不匹配")
        for name, layer in targets.items():
            if source.get_slice(name).get_shape() != [layer.down.shape[1]]:
                raise UserError(f"{kind} 维度与 {name} 不符")
            data = source.get_tensor(name).float()
            if not torch.isfinite(data).all() or (kind == "channel_stats" and data.min() < 0):
                raise UserError(f"{kind} 含无效统计值 {name}")
            result[name] = data
    return result


@torch.no_grad()
def _measure(run, reader, session, targets, samples, device, seed):
    sums, absolute, counts = {}, {}, {}
    def observe(key):
        def pre(_layer, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            # Bound temporary memory even when measuring the FFN of a long example.
            if key not in sums:
                sums[key] = torch.zeros(x.shape[1], device=x.device)
                absolute[key] = torch.zeros_like(sums[key])
                counts[key] = 0
            for rows in x.split(512):
                values = rows.float()
                sums[key].add_(values.sum(0))
                absolute[key].add_(values.abs().sum(0))
            counts[key] += x.shape[0]
        return pre

    model = session.model
    was_training = model.training
    handles = []
    rng = torch.Generator().manual_seed(seed)
    try:
        model.eval()
        for name, layer in targets.items():
            handles.append(layer.register_forward_pre_hook(observe(name)))
        for i, sample in enumerate(samples):
            if run.stopping():
                return None
            z = reader.tensor(sample, "latents", device).float()
            text = reader.tensor(sample, "text", device)
            noise = torch.randn(z.shape, generator=rng).to(device)
            # Fixed, stratified noise levels. Do not advance the training RNG.
            sigma = (i + 0.5) / len(samples)
            noisy = z.lerp(noise, sigma)
            if forward := getattr(session, "calibration_forward", None):
                forward(noisy, sigma, text)
            else:
                model(noisy, torch.tensor([sigma * 1000], device=device), text)
            run.emit("calibrating", completed=i+1, total=len(samples))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    if set(counts) != set(targets) or not all(counts.values()):
        raise UserError("通道校准未覆盖所有目标投影")
    return {kind: {k: (v / counts[k]).cpu() for k, v in stats.items()}
            for kind, stats in (("channel_mean", sums), ("channel_stats", absolute))}


def moments(run, reader, session, targets, device):
    opts = run.cfg["lora"]
    need = []
    if opts["down_init"] == "weight_svd_nodc":
        need.append("channel_mean")
    if opts["svd_drop_loud"]:
        need.append("channel_stats")
    if not need:
        return {}
    seed = run.cfg["training"]["seed"]
    items = [row for row in run.inputs["samples"] if not row.get("validation")]
    samples = random.Random(seed).sample(items, min(len(items), opts["calibration_samples"]))
    # Kernel paths can produce different activation summaries even with the same
    # quantized weights. Keep them separate, including the native fallback.
    key = fingerprint([2, run.identity["components"], run.identity["base_model"], seed,
                       run.identity["execution"], device.type, getattr(session, "fused", False),
                       run.cfg["training"]["precision"], run.cfg["runtime"]["base_storage"],
                       [(s["latents"], s["text"]) for s in samples], sorted(targets)])
    cache = Path(run.cfg["runtime"]["cache_dir"] or run.directory / "cache")
    folder = plain_path(cache / "calibration" / key)
    result = {}
    missing = []
    for kind in need:
        custom = opts[kind]
        path = Path(custom) if custom else plain_path(folder / (kind + ".safetensors"))
        try:
            result[kind] = _read(path, targets, kind, None if custom else key)
            run.emit("calibration", statistic=kind, source="file" if custom else "cache", samples=len(samples))
        except (OSError, ValueError, KeyError, SafetensorError) as error:
            if custom:
                raise UserError(f"lora.{kind} 统计文件不匹配 {error}") from error
            missing.append(kind)
    if missing:
        values = _measure(run, reader, session, targets, samples, device, seed)
        if values is None:
            return None
        for kind in missing:
            result[kind] = values[kind]
            if not all(torch.isfinite(t).all() for t in values[kind].values()):
                raise UserError(f"自动校准失败，{kind} 含非有限值")
            with atomic_file(folder / (kind + ".safetensors")) as tmp:
                save_file(result[kind], tmp, metadata={"key": key, "kind": kind})
            run.emit("calibration", statistic=kind, source="measured", samples=len(samples))
    return result
