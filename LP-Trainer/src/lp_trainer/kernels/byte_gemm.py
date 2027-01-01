"""Launch contract shared by INT8 and FP8 variants of the byte GEMM tile."""


def direct_group(rows):
    """LP_DIRECT always uses grouped indexing. Bound live activation rows even on long sequences."""
    return min(4, (rows + 127) // 128)


def launch(kernel, codes, rhs, steps, scale, out, backward, low=None, up=None, alpha=1., *,
           lokr=False, group=0, split=None):
    rows, cols = out.shape
    args = [codes, rhs, steps, scale, out, rows, cols, codes.size(1) // 16,
            0 if backward else scale.numel()]
    if lokr:
        args.append(float(alpha))
    elif up is not None:
        args.extend((low, up, float(alpha)))
    if split is not None:
        args.extend(split)
    tiles = (rows + 127) // 128
    grid = (group, cols // 128, (tiles + group - 1) // group) if group else (cols // 128, tiles, 1)
    kernel(grid=grid, block=(128, 1, 1), args=args)
