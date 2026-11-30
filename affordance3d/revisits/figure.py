"""Spot-check figure: random pairs, the same frame of both visits side by side, every change boxed and labelled.

A box comes from the instance mask where the changed part or object is visible in that visit; where it is not (an
object before it is added or after it is removed), the box is its 3D bounding box from the other visit projected into
this view, drawn thin. Labels give the category and, for an articulation, theta before and after with its unit and
whether the part opens or closes. A second sheet gives every change of the same pairs its own close-up: the frame
where it is best seen in each visit (for a rigid move, its old place in visit 1 and its new place in visit 2).
The figures show third-party renders, so they are attached to the issue, not committed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from affordance3d.frames import Frame
from affordance3d.geometry import project

COLOURS = {"articulation": (230, 60, 40), "rigid_move": (40, 120, 230), "addition": (30, 170, 70),
           "removal": (200, 60, 200)}
SHORT = {"articulation": "ARTIC", "rigid_move": "MOVED", "addition": "ADDED", "removal": "REMOVED"}
CLOSEUP_HEIGHT, CLOSEUPS_PER_PAGE = 220, 15  # layout of the close-up sheet


def _font(size: int) -> ImageFont.ImageFont:
    try:
        from matplotlib import font_manager

        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except (ImportError, OSError, ValueError):  # matplotlib or the font missing: Pillow's own font
        return ImageFont.load_default()


def label(change: dict, meta: dict) -> str:
    if change["category"] == "articulation":
        part = next(p for p in meta["parts"] if p["name"] == change["target"])
        f0, f1 = (v["open_fraction"] for v in part["visits"])
        joint = part["name"].replace(part["fixture"], "").strip("_")
        return (f"{SHORT['articulation']} {part['fixture_type']} {joint}: theta {change['before']['theta']:+.2f} -> "
                f"{change['after']['theta']:+.2f} {part['unit']} ({'opens' if f1 > f0 else 'closes'})")
    obj = next(o for o in meta["objects"] if o["name"] == change["target"])
    extra = f" {change['distance_m']:.2f} m" if "distance_m" in change else ""
    return f"{SHORT[change['category']]} {obj['category'] or obj['name']}{extra}"


def best_frame(meta: dict, pixels: list[np.ndarray], min_pixels: int) -> int:
    """The frame index that shows the most changes (in either visit), then the most changed pixels; middle if the
    pair is unchanged."""
    if not meta["changes"]:
        return meta["visits"][0]["frames"] // 2
    shown = sum(np.maximum(*(p[:, c["instance"]] for p in pixels)) >= min_pixels for c in meta["changes"])
    area = sum(p[:, c["instance"]] for c in meta["changes"] for p in pixels)
    return int(np.lexsort((area, shown))[-1])


def _aabb(meta: dict, instance: int, visit: int) -> list | None:
    for item in meta["parts"] + meta["objects"]:
        if item["id"] == instance:
            return item["visits"][visit]["aabb_world"]
    return None


def change_box(meta: dict, change: dict, visit: int, mask: np.ndarray, cameras: dict, frame: int,
               min_pixels: int) -> tuple[tuple[int, int, int, int], bool] | None:
    """((u0, v0, u1, v1), from_mask) of a change in one visit's frame, or None when it falls outside the view."""
    rows, cols = np.nonzero(mask == change["instance"])
    if len(rows) >= min_pixels:
        return (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())), True
    box = _aabb(meta, change["instance"], visit) or _aabb(meta, change["instance"], 1 - visit)
    if box is None:
        return None
    lo, hi = np.asarray(box)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    h, w = mask.shape
    view = Frame(frame, np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.float32), np.asarray(cameras["K"]),
                 np.asarray(cameras["cam_to_world"][frame]))
    uv, z, _ = project(corners, view)
    uv = uv[z > 0]
    if len(uv) == 0:
        return None
    u0, v0 = np.clip(uv.min(axis=0), 0, [w - 1, h - 1])
    u1, v1 = np.clip(uv.max(axis=0), 0, [w - 1, h - 1])
    if u1 - u0 < 2 or v1 - v0 < 2:
        return None
    return (int(u0), int(v0), int(u1), int(v1)), False


def pair_panel(pair_dir: Path, panel_w: int, min_pixels: int, font, small) -> Image.Image:
    meta = json.loads((pair_dir / "meta.json").read_text())
    pixels = [np.load(pair_dir / v["dir"] / "instance_pixels.npy") for v in meta["visits"]]
    frame = best_frame(meta, pixels, min_pixels)
    panels = []
    for visit, v in enumerate(meta["visits"]):
        folder = pair_dir / v["dir"]
        rgb = Image.open(folder / "rgb" / f"{frame:06d}.png").convert("RGB")
        mask = np.asarray(Image.open(folder / "mask" / f"{frame:06d}.png"))
        cameras = json.loads((folder / "cameras.json").read_text())
        draw = ImageDraw.Draw(rgb)
        for k, change in enumerate(meta["changes"]):
            found = change_box(meta, change, visit, mask, cameras, frame, min_pixels)
            if found is None:
                continue
            (u0, v0, u1, v1), from_mask = found
            colour = COLOURS[change["category"]]
            draw.rectangle((u0, v0, u1, v1), outline=colour, width=4 if from_mask else 1)
            draw.text((u0 + 3, max(0, v0 - 18)), f"{k + 1}" + ("" if from_mask else " (not here)"), fill=colour,
                      font=small)
        scale = panel_w / rgb.width
        panels.append(rgb.resize((panel_w, int(rgb.height * scale))))
    lines = [(f"{meta['pair']}  layout {meta['scene']['layout']} style {meta['scene']['style']}  frame {frame}  "
              f"(left: visit 1, right: visit 2)")]
    lines += [f"{k + 1}. {label(c, meta)}" for k, c in enumerate(meta["changes"])] or ["no change"]
    header = 8 + 20 * len(lines)
    tile = Image.new("RGB", (2 * panel_w + 6, header + panels[0].height), "white")
    text = ImageDraw.Draw(tile)
    for i, line in enumerate(lines):
        colour = (0, 0, 0) if i == 0 or not meta["changes"] else COLOURS[meta["changes"][i - 1]["category"]]
        text.text((4, 4 + 20 * i), line, fill=colour, font=font)
    tile.paste(panels[0], (0, header))
    tile.paste(panels[1], (panel_w + 6, header))
    return tile


def closeup_frames(change: dict, pixels: list[np.ndarray]) -> list[int]:
    """Frame per visit for a change's close-up."""
    p0, p1 = (p[:, change["instance"]] for p in pixels)
    if change["category"] == "rigid_move":
        return [int(np.argmax(p0)), int(np.argmax(p1))]
    if change["category"] == "articulation":
        f = int(np.argmax(np.minimum(p0, p1))) if np.minimum(p0, p1).max() > 0 else int(np.argmax(p0 + p1))
        return [f, f]
    f = int(np.argmax(p0 if change["category"] == "removal" else p1))
    return [f, f]


def _crop(rgb: Image.Image, box: tuple[int, int, int, int] | None, margin: float, min_side: int) -> Image.Image:
    if box is None:
        return rgb
    u0, v0, u1, v1 = box
    half = max(min_side, (1 + margin) * max(u1 - u0, v1 - v0)) / 2
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    return rgb.crop((int(max(0, cu - half)), int(max(0, cv - half)), int(min(rgb.width, cu + half)),
                     int(min(rgb.height, cv + half))))


def closeup_tile(pair_dir: Path, meta: dict, k: int, height: int, min_pixels: int, font) -> Image.Image:
    """One change: visit 1 and visit 2 cropped around it, boxed, with its label."""
    change = meta["changes"][k]
    pixels = [np.load(pair_dir / v["dir"] / "instance_pixels.npy") for v in meta["visits"]]
    frames = closeup_frames(change, pixels)
    views, boxes = [], []
    for visit, v in enumerate(meta["visits"]):
        mask = np.asarray(Image.open(pair_dir / v["dir"] / "mask" / f"{frames[visit]:06d}.png"))
        cameras = json.loads((pair_dir / v["dir"] / "cameras.json").read_text())
        views.append(Image.open(pair_dir / v["dir"] / "rgb" / f"{frames[visit]:06d}.png").convert("RGB"))
        boxes.append(change_box(meta, change, visit, mask, cameras, frames[visit], min_pixels))
    crops = []
    for visit in (0, 1):
        found = boxes[visit] or (boxes[1 - visit] if frames[0] == frames[1] else None)
        if found is not None:
            ImageDraw.Draw(views[visit]).rectangle(found[0], outline=COLOURS[change["category"]],
                                                   width=3 if found[1] and found is boxes[visit] else 1)
        crop = _crop(views[visit], None if found is None else found[0], 1.5, 120)
        crops.append(crop.resize((max(1, int(crop.width * height / crop.height)), height)))
    line = f"{meta['pair']} change {k + 1}: {label(change, meta)}   frames {frames[0]} | {frames[1]}"
    tile = Image.new("RGB", (max(crops[0].width + crops[1].width + 6, 620), height + 24), "white")
    ImageDraw.Draw(tile).text((4, 3), line, fill=COLOURS[change["category"]], font=font)
    tile.paste(crops[0], (0, 24))
    tile.paste(crops[1], (crops[0].width + 6, 24))
    return tile


def _pages(tiles: list[Image.Image], per_page: int, stem: str, folder: Path, quality: int) -> list[Path]:
    pages = []
    for start in range(0, len(tiles), per_page):
        group = tiles[start:start + per_page]
        page = Image.new("RGB", (max(t.width for t in group), sum(t.height + 10 for t in group)), (200, 200, 200))
        y = 0
        for tile in group:
            page.paste(tile, (0, y))
            y += tile.height + 10
        path = folder / f"{stem}_{start // per_page + 1}.jpg"
        page.save(path, quality=quality)
        pages.append(path)
    return pages


def spot_check(folder: Path, cfg: dict) -> list[Path]:
    """Pick the pairs with the configured seed and write the figure pages into the run folder."""
    spec = cfg["spot_check"]
    entries = json.loads((folder / "manifest.json").read_text())
    rng = np.random.default_rng(spec["seed"])
    chosen = sorted(rng.choice(len(entries), size=min(spec["pairs"], len(entries)), replace=False))
    font, small = _font(15), _font(13)
    min_pixels = cfg["visibility"]["min_pixels"]
    tiles = [pair_panel(folder / "pairs" / entries[i]["pair"], spec["panel_width"], min_pixels, font, small)
             for i in chosen]
    pages = _pages(tiles, spec["pairs_per_page"], "spot_check", folder, spec["jpeg_quality"])
    closeups = []
    for i in chosen:
        pair_dir = folder / "pairs" / entries[i]["pair"]
        meta = json.loads((pair_dir / "meta.json").read_text())
        closeups += [closeup_tile(pair_dir, meta, k, CLOSEUP_HEIGHT, min_pixels, small)
                     for k in range(len(meta["changes"]))]
    pages += _pages(closeups, CLOSEUPS_PER_PAGE, "spot_check_closeups", folder, spec["jpeg_quality"])
    (folder / "spot_check_pairs.json").write_text(json.dumps([entries[i]["pair"] for i in chosen]))
    return pages
