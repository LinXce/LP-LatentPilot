"""Comfy grouped integer weight geometry. Shared by header-only checks and loaders."""

from ..files import UserError

W4 = "asym_w4a8_int8"
W6 = "w6a8_int8"
BITS = {W4: 4, W6: 6}
# Local copies use one well-supported geometry, independent of the wider reader.
COPY_GROUP = 16
COPY_ROTATION = 256


def logical_width(fmt, packed, group, key):
    bits = BITS[fmt]
    width, remainder = divmod(packed * 8, bits)
    if (remainder or type(group) is not int or group < 4 or width % group
            or (bits == 4 and (width % 16 or (16 % group and group % 16)))
            or (bits == 6 and (width % 32 or group % 16))):
        raise UserError(f"W{bits}A8 存储宽度或分组无效 {key}")
    return width


def weight_bytes(entry, copies=1):
    """The per-row scales are promoted to FP32. Fused QKV splits share all rows."""
    rows, cols = entry["shape"]
    packed = rows * cols * BITS[entry["format"]] // 8
    return packed + rows * 4 + entry["relative_bytes"] + copies * entry["codebook_bytes"]
