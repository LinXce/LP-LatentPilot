"""Load a single resolution bucket and preserve per-example prompt lengths."""

from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence


class PrefixMask(NamedTuple):
    """Only the collation step can certify right padding without reading GPU memory."""
    mask: torch.Tensor
    lengths: tuple[int, ...]


def batch(reader, inputs, indices, device, generator, dropout, *, keep_lengths=False):
    selected = [inputs["samples"][i] for i in indices]
    has_mask = any("mask" in s for s in selected)
    latents, contexts, masks = [], [], []
    for sample in selected:
        latent = reader.tensor(sample, "latents", device)
        latents.append(latent)
        text = sample
        if dropout and torch.rand((), generator=generator).item() < dropout:
            text = inputs["conditions"]["empty"]
        elif variants := sample.get("caption_variants"):
            slot = torch.randint(len(variants) + 1, (), generator=generator).item()
            if slot:
                text = variants[slot - 1]
        contexts.append(reader.tensor(text, "text", device)[0])
        if has_mask:
            masks.append(reader.tensor(sample, "mask", device) if "mask" in sample
                         else torch.ones_like(latent[:, :1]))
    lengths = [ctx.shape[0] for ctx in contexts]
    attention = None
    if len(contexts) == 1:
        context = contexts[0].unsqueeze(0)
    elif len(set(lengths)) == 1:
        context = torch.stack(contexts)
    else:
        context = pad_sequence(contexts, batch_first=True)
        attention = torch.arange(context.shape[1], device=device) < torch.tensor(
            lengths, device=device).unsqueeze(-1)
        if keep_lengths:
            attention = PrefixMask(attention, tuple(lengths))
    mask = masks[0] if len(masks) == 1 else torch.cat(masks) if has_mask else None
    values = dict(latent=torch.cat(latents) if len(latents) > 1 else latents[0],
                context=context, context_mask=attention, mask=mask,
                weights=torch.tensor([s["weight"] for s in selected], device=device))
    if profile := getattr(reader, "profile", None):
        profile.mark("data")
    return values
