"""Row-bounded MOSS FFN. Never partition attention, batch or a reduction dimension."""
from ..components.adapters.base import uses_dropout
from .registry import allows


def chunk_limit(cfg):
    """A limit is in token rows per launch, across the whole microbatch."""
    if not allows(cfg, "ffn_chunks") or not cfg["training"].get("gradient_checkpointing"):
        return 0
    opts = cfg.get("lora", {})
    if uses_dropout(opts) or opts.get("mod_rank"):
        return 0
    runtime = cfg["runtime"]
    rows = runtime.get("ffn_chunk_rows", -1)
    if rows >= 0:
        return rows
    # Avoid replaying the same streamed weights for small inputs. Long batches
    # in low-memory mode still benefit from bounding the wide activations.
    return 4608 if runtime.get("low_vram") else 0


def partition(batch, tokens, limit):
    """Avoid a tiny final chunk while respecting the row ceiling."""
    if not limit or batch * tokens <= limit:
        return 0
    per_sample = max(1, limit // batch)
    count = (tokens + per_sample - 1) // per_sample
    return (tokens + count - 1) // count


def checkpoint_chunks(block, x, angles, mod, mask, width, retain):
    from torch import cat
    from torch.utils.checkpoint import checkpoint

    from ..models.attention import retain_joint_attention

    # Each part owns a checkpoint. Wrapping an already chunked loop with one
    # checkpoint would rematerialize *all* of the wide gates during backward.
    opts = {"use_reentrant": False, "preserve_rng_state": False}
    fast = block.kernels is not None
    attended = checkpoint(block.attention_residual, x, angles, mod, mask, fast, **opts,
                          **({"context_fn": retain_joint_attention} if retain else {}))
    # split backward concatenates once. Slice backward would allocate a zeroed
    # full sequence for every tail. Keep modulation broadcast over the tokens.
    outputs = [checkpoint(block.feed_residual, part, mod, fast, **opts)
               for part in attended.split(width, dim=1)]
    return cat(outputs, dim=1)
