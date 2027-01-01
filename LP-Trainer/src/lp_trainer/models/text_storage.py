"""Shared, torch-free storage rules for the Qwen text towers."""

import re

from .formats import mark_plain_fp8
from .projection_storage import source_counts


def canonical(raw):
    if raw.startswith(("model.visual.", "visual.", "lm_head.", "mtp.", "model.mtp.")):
        return None
    return raw.removeprefix("model.").removeprefix("language_model.")


def projection(raw, shape):
    """Count two-dimensional text blocks only. Exclude embeddings and the vision tower."""
    return (len(shape) == 2 and raw.endswith(".weight")
            and (canonical(raw) or "").startswith("layers."))


_ELIGIBLE = re.compile(
    r"layers\.\d+\.(?:mlp\.(?:down|gate|up)_proj|self_attn\.[qkvo]_proj|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))\.weight"
)


def packable(raw):
    # Retain the small Qwen3.5 time/decay and beta projections in their
    # original precision. We do not quantize embeddings, norms or convolutions.
    return _ELIGIBLE.fullmatch(canonical(raw) or "") is not None


def inspect_text(headers, layouts):
    def matrix(raw):
        return projection(raw, headers[raw][0])

    mark_plain_fp8(headers, layouts, matrix)
    return source_counts(headers, layouts, matrix)
