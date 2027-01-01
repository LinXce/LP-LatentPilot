"""Encode the pixel paths of LP-Canvas/public/mark.svg in Windows icon sizes."""

import struct
import zlib


def image(size):
    def pixel(x, y):
        # L and the hollow P in the existing 34-unit mark.
        x, y = (x + 0.5) * 34 / size, (y + 0.5) * 34 / size
        if (
            (6 <= x < 10 and 9 <= y < 25)
            or (6 <= x < 16 and 21 <= y < 25)
            or (16 <= x < 20 and 9 <= y < 25)
            or (20 <= x < 26 and (9 <= y < 13 or 17 <= y < 21))
            or (24 <= x < 28 and 11 <= y < 19)
        ):
            return b"\xff\xff\xff"
        if (12 <= x < 14 and 9 <= y < 11) or (24 <= x < 28 and 23 <= y < 25):
            return b"\xa6\xba\xff"
        return b"\x00\x2f\xa7"

    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    rows = b"".join(b"\0" + b"".join(pixel(x, y) for x in range(size)) for y in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def icon():
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    data = b""
    for size in sizes:
        item = image(size)
        pos = 6 + 16 * len(sizes) + len(data)
        header += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 24, len(item), pos)
        data += item
    return header + data
