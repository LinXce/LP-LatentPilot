"""Flow matching on MOSS latents, with independent noise and times per example."""

import math
from statistics import NormalDist

import torch
from torch.nn import functional as F

_NORMAL = NormalDist()


def timestep(generator, settings=None, *, schedule=None):
    """Default MOSS samples 1-sigmoid(Z) on the truncated, discretized training grid."""
    opts = settings or {}
    def uniform():
        return torch.rand((), generator=generator).item()

    full = opts.get("full_noise_prob", 0.)
    if full and uniform() < full:
        return 1000
    if schedule is not None and (chosen := schedule.draw(uniform)) is not None:
        return chosen
    mode = opts.get("timestep", "moss")
    mu, std = opts.get("sigma_mu", -1.09), opts.get("sigma_std", .95)
    if mode == "uniform" or (mode == "moss" and uniform() < opts.get("uniform_mix", .01)):
        return int(torch.randint(1, 1001, (), generator=generator).item())
    if mode == "logit_normal":
        z = mu + std * torch.randn((), generator=generator).item()
        sigma = 1. / (1. + math.exp(-z))
    else:
        cutoff = opts.get("sigma_cutoff", .95)
        # A bounded inverse-CDF draw avoids unbounded rejection for extreme tails.
        prob = 1. if cutoff == 1 else _NORMAL.cdf((mu - math.log((1. - cutoff) / cutoff)) / std)
        z = mu - std * _NORMAL.inv_cdf(max(1e-16, prob * uniform()))
        sigma = 1. / ((1. + math.exp(z)) * cutoff)
    return max(1, min(1000, math.ceil(sigma * 1000)))


def interpolate(clean, noise, sigma):
    return (1.0 - sigma) * clean + sigma * noise, noise - clean


def flow_draw(shape, device, generator, opts, *, schedule=None):
    """A pair of related examples must share the exact noise, sigma and time."""
    steps = [timestep(generator, opts, schedule=schedule) for _ in range(shape[0])]
    noise = torch.randn(shape, dtype=torch.float32, generator=generator).to(device)
    times = torch.tensor(steps, device=device, dtype=torch.float32)
    sigma = times / 1000
    shift = opts.get("time_shift", 1.)
    if shift != 1:
        sigma = shift * sigma / (1 + (shift - 1) * sigma)
        times = sigma * 1000
    return noise, times, sigma


def flow_loss(model, latent, context, generator, *, settings=None, mask=None,
              context_mask=None, weights=None, preservation=None):
    opts = settings or {}
    observer = getattr(model, "observation", None)
    schedule = observer.schedule if observer and observer.active else None
    noise, times, sigma = flow_draw(latent.shape, latent.device, generator, opts, schedule=schedule)
    noisy, velocity = interpolate(latent.float(), noise, sigma[:, None, None, None])
    if preservation is not None:
        from .methods.scales import frozen_prediction

        layers, preserve = preservation
        # Keep padding, conditioning and noise identical to the trainable pass.
        # Only preservation rows receive the frozen target, never instance images.
        with torch.no_grad(), frozen_prediction(model, layers):
            baseline = model(noisy, times, context, context_mask=context_mask).float()
            if all(preserve):
                velocity = baseline
            else:
                selected = torch.tensor(preserve, device=latent.device)[:, None, None, None]
                velocity = torch.where(selected, baseline, velocity)
            del baseline
    pred = model(noisy, times, context, context_mask=context_mask).float()
    return velocity_loss(pred, velocity, sigma, opts, mask, weights, observer=observer)


def velocity_loss(pred, velocity, sigma, opts, mask=None, weights=None, *, observer=None):
    if opts.get("loss") == "huber":
        error = F.huber_loss(pred, velocity, delta=opts["huber_delta"], reduction="none")
    elif opts.get("loss") == "mae":
        error = (pred - velocity).abs()
    else:
        error = (pred - velocity).square()
    if mask is not None:
        # Normalize each example by its visible area, then weight the examples.
        token = error.mean(1, keepdim=True)
        per_example = (token * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1e-8)
    else:
        per_example = error.mean((1, 2, 3))
    if observer is not None:
        observer.collect(per_example, sigma)
    if opts.get("weighting") == "x0":
        per_example = per_example * sigma.square()
    elif opts.get("weighting") == "eps":
        per_example = per_example * (1. - sigma).square()
    if weights is not None:
        per_example = per_example * weights
    return per_example.mean()
