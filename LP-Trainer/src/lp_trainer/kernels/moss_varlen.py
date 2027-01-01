"""Mask-free MOSS self attention over independently bounded token spans."""
from typing import NamedTuple

import torch
from torch.nn import functional as F


class Segments(NamedTuple):
    mask: torch.Tensor
    lengths: tuple[int, ...]


def prepare(mask, image_tokens, caption_lengths):
    """The original mask stays available to all native and unsupported paths."""
    if (image_tokens <= 0 or not 2 <= len(caption_lengths) <= 8
            or not all(type(n) is int and n > 0 for n in caption_lengths)
            or min(caption_lengths) == max(caption_lengths) or mask is None or mask.dtype != torch.bool):
        return mask
    lengths = tuple(image_tokens + n for n in caption_lengths)
    if mask.shape != (len(lengths), 1, 1, max(lengths)):
        return mask
    return Segments(mask, lengths)


def segmented(q, k, v, lengths, dispatch):
    """Pad only Q. Each SDPA call sees exactly one image and its own text.

    Unbind instead of indexing one image at a time to collect gradients in
    one operation, without zeroing a full batch in each separate backward.
    """
    length = q.size(2)
    if tail := (-length) % 64:
        q = F.pad(q.transpose(1, 2), (0, 0, 0, 0, 0, tail)).transpose(1, 2)
    frozen = not (q.requires_grad or k.requires_grad or v.requires_grad)
    if frozen:
        q = q.detach().requires_grad_()
    pieces = []
    batches = (t.transpose(1, 2).unbind() for t in (q, k, v))
    for x, y, z, n in zip(*batches, lengths, strict=True):
        out = dispatch(*(t.unsqueeze(0).transpose(1, 2) for t in (x, y[:n], z[:n])))
        if frozen:
            out = out.detach()
        pieces.append(out[:, :, :length].transpose(1, 2))
    return torch.cat(pieces, dim=0).transpose(1, 2)
