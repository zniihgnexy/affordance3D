"""Writes the 1024 px app icon: an orange tile with a white drawer outline (no third-party art).

Usage, from the repository root: python3 ios/tools/make_icon.py ios/DrawerMemory/Assets.xcassets/AppIcon.appiconset/icon_1024.png
"""
import struct, sys, zlib

W = 1024
ORANGE, WHITE = (255, 140, 0), (255, 255, 255)

def colour(x, y):
    # drawer body outline
    if 212 <= x <= 812 and 300 <= y <= 724:
        border = min(x - 212, 812 - x, y - 300, 724 - y)
        if border < 36:
            return WHITE
        # handle
        if 422 <= x <= 602 and 470 <= y <= 530:
            return WHITE
        return ORANGE
    return ORANGE

rows = b"".join(b"\x00" + bytes(c for x in range(W) for c in colour(x, y)) for y in range(W))
def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, W, 8, 2, 0, 0, 0)) \
    + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
