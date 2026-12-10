"""Two printable ARKit reference images (marker A on the drawer front, marker B on the cabinet body).

Each marker is a non-repetitive, high-contrast pattern of random shapes inside a thin black frame. The reference
PNG is exactly the printed square, so ARKit's physicalWidth is the printed side length (A: 0.10 m, B: 0.15 m).
One A4 page at 300 dpi holds both markers and a 10 cm check bar.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
DPI = 300
CM = DPI / 2.54
A4_PX = (round(21.0 * CM), round(29.7 * CM))
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
PALETTE = [(20, 20, 20), (200, 30, 40), (20, 90, 200), (240, 170, 0), (0, 140, 80), (120, 40, 160), (250, 110, 20)]
MARKERS = (("A", "drawer front", 10.0, 7), ("B", "cabinet body (side or top)", 15.0, 11))


def pattern(side_px: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (side_px, side_px), "white")
    d = ImageDraw.Draw(img)
    for _ in range(140):
        kind = rng.choice(("circle", "rect", "tri", "line"))
        color = rng.choice(PALETTE)
        cx, cy = rng.uniform(0, side_px), rng.uniform(0, side_px)
        r = rng.uniform(0.02, 0.11) * side_px
        if kind == "circle":
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
        elif kind == "rect":
            d.rectangle((cx - r, cy - r * rng.uniform(0.3, 1.0), cx + r, cy + r), fill=color)
        elif kind == "tri":
            a = rng.uniform(0, 2 * math.pi)
            pts = [(cx + r * math.cos(a + k * 2.1), cy + r * math.sin(a + k * 2.1)) for k in range(3)]
            d.polygon(pts, fill=color)
        else:
            a = rng.uniform(0, math.pi)
            d.line((cx, cy, cx + 2 * r * math.cos(a), cy + 2 * r * math.sin(a)), fill=color,
                   width=max(3, int(0.012 * side_px)))
    frame = max(4, int(0.02 * side_px))
    d.rectangle((0, 0, side_px - 1, side_px - 1), outline="black", width=frame)
    return img


def main() -> None:
    page = Image.new("RGB", A4_PX, "white")
    d = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONT, 40)
    small = ImageFont.truetype(FONT, 34)
    d.text((round(1.2 * CM), round(0.8 * CM)),
           "Print at \"Actual size / 100%\", not \"Fit to page\". Then measure marker A: its side must be 10.0 cm.", fill="black", font=small)
    y = round(1.6 * CM)
    for name, where, side_cm, seed in sorted(MARKERS, key=lambda m: -m[2]):
        side_px = round(side_cm * CM)
        img = pattern(side_px, seed)
        img.resize((1000, 1000), Image.LANCZOS).save(OUT / f"marker_{name}_{int(side_cm)}cm.png")
        x = (A4_PX[0] - side_px) // 2
        d.text((x, y), f"Marker {name}, {side_cm:.1f} cm, for the {where}. Cut along the outer black edge.", fill="black", font=font)
        y += round(0.8 * CM)
        page.paste(img, (x, y))
        y += side_px + round(0.6 * CM)
    y -= round(0.6 * CM)  # no gap after the last marker
    assert y < A4_PX[1] - round(0.7 * CM), y
    page.save(OUT / "markers_A4_print.pdf", resolution=DPI)
    page.resize((A4_PX[0] // 4, A4_PX[1] // 4), Image.LANCZOS).save(OUT / "markers_A4_preview.png")
    print("page", A4_PX, "content ends at", y, "px")


if __name__ == "__main__":
    main()
