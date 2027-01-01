"""Pure MOSS cache policy shared by placement and the training worker."""


def cache_factor(factor, rank):
    """Return W1 fanout for the standard MOSS widths, or zero to replay."""
    if factor in (0, 8) and rank in (16, 32, 64):
        return 8
    if factor == 16 and rank in range(0, 3072 // 16 + 1, 16):
        return 16
    return 0


def ffn_elements(rows, width, channels, rank, factor):
    """Saved BF16 adapter outputs and final matrices for the up/down pair."""
    if rank or factor == 1:
        return rank * (2 * rows * factor + (channels + width) // factor)
    # Full W2 preserves input width through W1. The up projection has
    # twice the hidden width of the down projection's input (SiTU).
    hidden = channels // 2
    return rows * (width + hidden) + 3 * (width // factor) * (hidden // factor)


def projection_elements(rows, width, rank, factor):
    """Per Q/K/V/O projection. Include both sides of W1 even on fallback."""
    inner = width // factor
    if rank:
        return factor ** 2 + rank * (2 * factor * rows + 2 * inner)
    return factor ** 2 + 2 * rows * width + inner ** 2
