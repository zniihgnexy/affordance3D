"""Drawing of the AR change-highlight demo (scripts/make_ar_demo.py, issue AFFO-37): the "now" panel with its marks,
the "last time" panel with thin outlines, and the 1280 x 720 slide around them (title band, legend, and in the corner
of every frame the "illustration: simulator ground truth" badge). What is drawn: report/ar_demo_scene.py.

Reuses the week-2 overlay (report/week2_interaction.py): translucent highlight with outline, 3D polyline arrows,
tag placement clear of the marks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from affordance3d.frames import Frame
from affordance3d.geometry import backproject_pixels, project
from report import ar_demo_scene as S
from report.week2_interaction import draw_polyline_arrow, highlight, place_tag

NEAR_M = 0.05


@lru_cache(maxsize=16)
def font(files: tuple[str, ...], face: str, size: int) -> ImageFont.FreeTypeFont:
    """The first existing font file, at the face whose name contains `face` (a .ttc holds several)."""
    for path in files:
        if not Path(path).exists():
            continue
        for index in range(12):
            try:
                candidate = ImageFont.truetype(path, size, index=index)
            except OSError:
                break
            if face in " ".join(candidate.getname()):
                return candidate
        return ImageFont.truetype(path, size)
    raise SystemExit(f"none of the fonts {files} exists: set font.regular and font.bold in the config to fonts that "
                     "have the text's characters, or give the text in English with a Latin font")


@dataclass
class Painter:
    """Style from the config plus the tag places kept per mark, so that tags do not jump between frames."""

    config: dict
    offsets: dict[str, tuple[float, float]] = field(default_factory=dict)

    def font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        f = self.config["font"]
        return font(tuple(f["bold" if bold else "regular"]), f["face"], size)

    def colour(self, kind: str) -> tuple[int, int, int]:
        return tuple(self.config["style"]["colours"][kind])


# ---------------------------------------------------------------- geometry of the marks

def carry_over(frame_0: Frame, mask_0: np.ndarray, instance: int, frame_1: Frame, depth_tol: float,
               close_px: int) -> tuple[np.ndarray, np.ndarray]:
    """The instance as seen in the "last time" frame, moved into the "now" frame with its depth (nearest point wins;
    hidden where the "now" frame has a nearer surface). Returns (RGB image, mask) of the now frame's size."""
    h, w = frame_1.image_hw
    image, seen = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool)
    rows, cols = np.nonzero(mask_0 == instance)
    if len(rows) == 0:
        return image, seen
    points, valid = backproject_pixels(frame_0, np.stack([cols, rows], axis=1).astype(float))
    colours = frame_0.rgb[rows[valid], cols[valid]]
    uv, z, inside = project(points[valid], frame_1)
    u, v = np.rint(uv[inside]).astype(int).T if inside.any() else (np.zeros(0, int), np.zeros(0, int))
    z, colours = z[inside], colours[inside]
    now = frame_1.depth_m[v, u]
    keep = (now <= 0) | (z <= now + depth_tol)
    order = np.argsort(-z[keep])  # far first, so the nearest point is written last
    image[v[keep][order], u[keep][order]] = colours[order]
    seen[v[keep], u[keep]] = True
    if close_px > 0:
        kernel = np.ones((close_px, close_px), np.uint8)
        filled = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
        image = np.where((filled & ~seen)[..., None], cv2.dilate(image, kernel), image)
        seen = filled
    return image, seen


def surface_anchor(frame: Frame, mask: np.ndarray, part: dict, far_share: float) -> np.ndarray | None:
    """Where the arrow of a changed part ends, on its visible surface (from the frame's depth): the median point; for a
    door, the median of the points at least `far_share` of the farthest point's distance from the hinge axis (its
    free edge, so that the arc is as long as the door is wide)."""
    rows, cols = np.nonzero(mask == part["id"])
    if len(rows) == 0:
        return None
    points, valid = backproject_pixels(frame, np.stack([cols, rows], axis=1).astype(float))
    points = points[valid]
    if len(points) == 0:
        return None
    if part["joint_type"] == "revolute":
        v = part["visits"][1]
        axis = np.asarray(v["axis_world"], dtype=float) / np.linalg.norm(v["axis_world"])
        offset = points - np.asarray(v["pivot_world"], dtype=float)
        radius = np.linalg.norm(offset - np.outer(offset @ axis, axis), axis=1)
        points = points[radius >= far_share * radius.max()]
    return np.median(points, axis=0)


def aabb_centre(item: dict, visit: int) -> np.ndarray:
    lo, hi = np.asarray(item["visits"][visit]["aabb_world"], dtype=float)
    return (lo + hi) / 2


def dashed_outline(image_bgr: np.ndarray, mask: np.ndarray, colour: tuple, width: int, dash: int) -> None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    bgr = tuple(int(c) for c in colour[::-1])
    for contour in contours:
        points = contour[:, 0, :]
        for start in range(0, len(points), 2 * dash):
            piece = points[start:start + dash]
            if len(piece) > 1:
                cv2.polylines(image_bgr, [piece], False, (20, 20, 20), width + 2, cv2.LINE_AA)
                cv2.polylines(image_bgr, [piece], False, bgr, width, cv2.LINE_AA)


def top_centre(mask: np.ndarray) -> tuple[float, float]:
    rows, cols = np.nonzero(mask)
    return float(cols.min() + cols.max()) / 2, float(rows.min())


def box_of(mask: np.ndarray) -> tuple[float, float, float, float]:
    rows, cols = np.nonzero(mask)
    return float(cols.min()), float(rows.min()), float(cols.max()), float(rows.max())


# ---------------------------------------------------------------- panels

def ramp(t: float, start: float, length: float) -> float:
    """0 before `start`, 1 after `start + length`, linear between (reveal animation; t in seconds)."""
    return float(np.clip((t - start) / length, 0.0, 1.0)) if length > 0 else float(t >= start)


def joint_arrow(image_bgr: np.ndarray, pair: S.Pair, mark: S.Mark, view: tuple, painter: Painter,
                grow: float) -> tuple[float, float] | None:
    """Arrow of a changed door or drawer from where its surface was (theta before) to where it is (theta after), drawn
    up to the share `grow` of its length; returns where it ends in pixels (the tag's anchor) or None."""
    (frame, mask), st = view, painter.config["style"]
    part = pair.part(mark.key)
    tip = surface_anchor(frame, mask, part, st["far_share"])
    if tip is None:
        return None
    change = next(c for c in pair.meta["changes"] if c["target"] == mark.key)
    path = S.motion_path(tip, part, change["before"]["theta"], change["after"]["theta"], st["arc_steps"])
    if grow > 0:
        draw_polyline_arrow(image_bgr, frame, path[: max(2, int(round(grow * len(path))))], painter.colour(mark.kind),
                            st["line_px"])
    uv, z, _ = project(path[-1:], frame)
    return (float(uv[0, 0]), float(uv[0, 1])) if z[0] > NEAR_M else None


def now_panel(pair: S.Pair, found: list[S.Mark], views: tuple, painter: Painter,
              reveal: float) -> tuple[np.ndarray, list[str]]:
    """The "now" frame with every mark seen in it, and the keys of the marks that got a tag; `reveal`: seconds since
    the overlay started (negative: nothing drawn; large: complete)."""
    (frame_0, mask_0), (frame_1, mask_1) = views
    st = painter.config["style"]
    image = frame_1.rgb[..., ::-1].copy()
    tags, blocked = [], [tuple(st["reserved_box"])]  # the panel's own chip sits there
    for k, mark in enumerate(found):
        colour, fade = painter.colour(mark.kind), ramp(reveal, 0.0, st["fade_s"])
        alpha = st["alpha"] * fade * (st["static_alpha_scale"] if mark.kind == "static_open" else 1.0)
        own = mask_1 == mark.instance
        anchor = None
        if mark.kind in ("removal", "rigid_move", "articulation"):
            ghost, ghost_mask = carry_over(frame_0, mask_0, mark.instance, frame_1, st["depth_tol_m"], st["close_px"])
            if mark.kind == "articulation":
                ghost_mask &= ~own
            if ghost_mask.sum() >= st["min_pixels"] and fade > 0:
                if mark.kind != "articulation":
                    a = st["ghost_alpha"] * fade
                    image[ghost_mask] = (image[ghost_mask] * (1 - a) + ghost[ghost_mask][..., ::-1] * a).astype(np.uint8)
                dashed_outline(image, ghost_mask, colour, st["line_px"] - 1, st["dash_px"])
                if mark.kind == "removal":
                    anchor = top_centre(ghost_mask)
                    blocked.append(box_of(ghost_mask))
        if own.sum() >= st["min_pixels"] and mark.kind != "removal" and fade > 0:
            highlight(image, own, colour, alpha, st["grow_px"])
            blocked.append(box_of(own))
            anchor = top_centre(own)
            grow = ramp(reveal, st["arrow_start_s"], st["arrow_s"])
            if mark.kind == "articulation":
                anchor = joint_arrow(image, pair, mark, (frame_1, mask_1), painter, grow) or anchor
            elif mark.kind == "rigid_move" and grow > 0:
                obj = pair.item(mark.instance)
                path = np.linspace(aabb_centre(obj, 0), aabb_centre(obj, 1), st["arc_steps"])
                draw_polyline_arrow(image, frame_1, path[: max(2, int(round(grow * len(path))))], colour, st["line_px"])
        if anchor is not None and reveal >= st["tag_start_s"] + k * st["tag_step_s"]:
            tags.append((mark, anchor))
    return draw_tags(image[..., ::-1], tags, blocked, painter), [mark.key for mark, _ in tags]


def draw_tags(image_rgb: np.ndarray, tags: list, blocked: list, painter: Painter) -> np.ndarray:
    st = painter.config["style"]
    title_font, detail_font = painter.font(st["tag_title_px"], bold=True), painter.font(st["tag_px"])
    canvas = Image.fromarray(np.ascontiguousarray(image_rgb)).convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    blocked = list(blocked)
    for mark, (x, y) in tags:
        colour = painter.colour(mark.kind)
        w = int(max(draw.textlength(mark.title, font=title_font), draw.textlength(mark.detail, font=detail_font))) + 22
        h = st["tag_title_px"] + st["tag_px"] + 18
        if mark.key in painter.offsets:
            dx, dy = painter.offsets[mark.key]
            left = min(max(x + dx, 4), canvas.width - w - 4)
            top = min(max(y + dy, 4), canvas.height - h - 4)
        else:
            left, top, _, _ = place_tag((x, y), w, h, blocked, canvas.size)
            painter.offsets[mark.key] = (left - x, top - y)
        right, bottom = left + w, top + h
        blocked.append((left, top, right, bottom))
        edge = (min(max(x, left), right), min(max(y, top), bottom))
        draw.line([(x, y), edge], fill=(*colour, 235), width=2)
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(*colour, 255), outline=(255, 255, 255, 255))
        draw.rounded_rectangle([left, top, right, bottom], radius=8, fill=(16, 18, 22, 215), outline=(*colour, 255), width=2)
        draw.rounded_rectangle([left, top, left + 6, bottom], radius=3, fill=(*colour, 255))
        draw.text((left + 13, top + 5), mark.title, font=title_font, fill=(*colour, 255))
        draw.text((left + 13, top + st["tag_title_px"] + 10), mark.detail, font=detail_font, fill=(255, 255, 255, 255))
    canvas.alpha_composite(overlay)
    return np.asarray(canvas.convert("RGB"))


def before_panel(found: list[S.Mark], view: tuple, painter: Painter, reveal: float) -> np.ndarray:
    """The "last time" frame with a thin dashed outline of every mark seen in it (no tags; none while reveal < 0)."""
    frame_0, mask_0 = view
    image = frame_0.rgb[..., ::-1].copy()
    for mark in found if reveal >= 0 else []:
        own = mask_0 == mark.instance
        if own.sum() >= painter.config["style"]["min_pixels"]:
            dashed_outline(image, own, painter.colour(mark.kind), 2, painter.config["style"]["dash_px"])
    return np.ascontiguousarray(image[..., ::-1])


# ---------------------------------------------------------------- the slide around the panels

def chip(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, f: ImageFont.FreeTypeFont, fill: tuple,
         ink: tuple = (255, 255, 255)) -> int:
    """A rounded label; returns its right edge."""
    x, y = xy
    w = int(draw.textlength(text, font=f)) + 20
    draw.rounded_rectangle([x, y, x + w, y + f.size + 14], radius=8, fill=fill)
    draw.text((x + 10, y + 5), text, font=f, fill=ink)
    return x + w


def badge(canvas: Image.Image, painter: Painter) -> None:
    """The illustration badge in the bottom-right corner (every frame carries it)."""
    lay, text = painter.config["layout"], painter.config["text"]
    f = painter.font(lay["badge_px"], bold=True)
    draw = ImageDraw.Draw(canvas)
    w = int(draw.textlength(text["badge"], font=f)) + 24
    x, y = canvas.width - w - 12, canvas.height - f.size - 26
    draw.rounded_rectangle([x, y, x + w, y + f.size + 16], radius=8, fill=tuple(lay["badge_fill"]), outline=(20, 20, 20), width=2)
    draw.text((x + 12, y + 6), text["badge"], font=f, fill=(20, 20, 20))


def legend(draw: ImageDraw.ImageDraw, y: int, painter: Painter) -> None:
    lay, text = painter.config["layout"], painter.config["text"]
    f = painter.font(lay["legend_px"])
    x = 16
    for kind in ("articulation", "addition", "removal", "rigid_move", "static_open"):
        draw.rounded_rectangle([x, y + 3, x + 18, y + 21], radius=4, fill=painter.colour(kind))
        draw.text((x + 26, y), text["legend"][kind], font=f, fill=(235, 235, 235))
        x += 26 + int(draw.textlength(text["legend"][kind], font=f)) + 26


def summary(draw: ImageDraw.ImageDraw, entries: list[tuple[str, str]], xy: tuple[int, int], max_x: int,
            painter: Painter) -> None:
    """The marks of the view in words, one coloured chip each, wrapping to a second row."""
    f = painter.font(painter.config["layout"]["summary_px"], bold=True)
    x0, y = xy
    x = x0
    for kind, line in entries:
        w = int(draw.textlength(line, font=f)) + 20
        if x + w > max_x and x > x0:
            x, y = x0, y + f.size + 22
        colour = painter.colour(kind)
        draw.rounded_rectangle([x, y, x + w, y + f.size + 14], radius=8, fill=(40, 43, 50), outline=colour, width=2)
        draw.text((x + 10, y + 5), line, font=f, fill=colour)
        x += w + 12


def slide(left: np.ndarray, right: np.ndarray, header: str, sub: str, painter: Painter,
          entries: list[tuple[str, str]]) -> np.ndarray:
    """1280 x 720 (config): title band, "last time" | "now" panels side by side, the view's changes in words, legend,
    and the illustration badge in the corner."""
    lay, text = painter.config["layout"], painter.config["text"]
    canvas = Image.new("RGB", (lay["width"], lay["height"]), tuple(lay["background"]))
    panel_w = lay["width"] // 2 - lay["gutter_px"] // 2
    panel_h = int(round(panel_w * left.shape[0] / left.shape[1]))
    top = lay["header_px"]
    for k, image in enumerate((left, right)):
        tile = Image.fromarray(image).resize((panel_w, panel_h), Image.LANCZOS)
        canvas.paste(tile, (k * (panel_w + lay["gutter_px"]), top))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), header, font=painter.font(lay["title_px"], bold=True), fill=(250, 250, 250))
    small = painter.font(lay["sub_px"])
    draw.text((lay["width"] - 16 - int(draw.textlength(sub, font=small)), 20), sub, font=small, fill=(170, 170, 170))
    chip_font = painter.font(lay["chip_px"], bold=True)
    chip(draw, (10, top + 10), text["before_panel"], chip_font, (60, 60, 60))
    chip(draw, (panel_w + lay["gutter_px"] + 10, top + 10), text["now_panel"], chip_font, (25, 110, 200))
    summary(draw, entries, (16, top + panel_h + 12), lay["width"] - 16, painter)
    legend(draw, lay["height"] - 64, painter)
    note = painter.font(lay["legend_px"] - 2)
    draw.text((16, lay["height"] - 30), text["footnote"], font=note, fill=(150, 150, 150))
    badge(canvas, painter)
    return np.asarray(canvas)


def title_card(painter: Painter) -> np.ndarray:
    lay, text = painter.config["layout"], painter.config["text"]
    canvas = Image.new("RGB", (lay["width"], lay["height"]), tuple(lay["background"]))
    draw = ImageDraw.Draw(canvas)
    big, mid = painter.font(lay["card_title_px"], bold=True), painter.font(lay["card_px"])
    y = lay["height"] // 2 - 140
    for line in text["card_title"]:
        draw.text((80, y), line, font=big, fill=(250, 250, 250))
        y += big.size + 18
    y += 20
    for line in text["card_lines"]:
        draw.text((80, y), line, font=mid, fill=(200, 200, 200))
        y += mid.size + 14
    legend(draw, lay["height"] - 120, painter)
    badge(canvas, painter)
    return np.asarray(canvas)
