"""2D drawing of the action-guidance stills from 3D points (scripts/make_ar_guidance.py; no MuJoCo here).

The points are projected with the render camera (`report.ar_guidance.Cam`); everything is drawn on a transparent layer at
`style.supersample` times the frame size and averaged down, so edges are smooth, then composited onto the plain render.
All sizes, colours and texts come from configs/report/ar_guidance.yaml. Every still carries the badge "Illustration:
simulator ground truth, not method output" (docs/HANDOVER.md 9.4).
(The font loader is small and local: report/ar_demo_draw.py has one, but it imports matplotlib, which the Mac env lacks.)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from report.ar_guidance import Cam, Guidance, box_corners

CUBE_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b).bit_count() == 1]


@lru_cache(maxsize=16)
def font(files: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    """The first existing font file at `size` px."""
    for path in files:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise SystemExit(f"none of the fonts {files} exists: set font.files in the config to a Latin font file")


def circle_points(centre, normal, radius: float, n: int = 48) -> np.ndarray:
    """`n` points of the circle of world `radius` about `centre` in the plane with `normal`."""
    centre, normal = np.asarray(centre, float), np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    helper = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return centre + radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))


class Canvas:
    """A transparent layer the size of the frame (times the supersampling), with 3D-aware drawing helpers."""

    def __init__(self, cam: Cam, style: dict, font_files: tuple[str, ...]):
        self.cam, self.style, self.files, self.ss = cam, style, tuple(font_files), int(style["supersample"])
        self.layer = Image.new("RGBA", (cam.width * self.ss, cam.height * self.ss), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.layer)

    def rgb(self, name: str) -> tuple[int, int, int]:
        return tuple(self.style["colours"][name])

    def _px(self, pts) -> list[tuple[float, float]]:
        return [(float(x) * self.ss, float(y) * self.ss) for x, y in np.asarray(pts)[:, :2]]

    def polyline(self, pts, rgb, width: float, alpha: int = 255, dash=None) -> None:
        """Pixel polyline, solid or dashed (`dash` = (on, off) lengths in px)."""
        pts, ss = np.asarray(pts, float), self.ss
        if dash is None:
            self.d.line(self._px(pts), fill=(*rgb, alpha), width=max(1, int(width * ss)), joint="curve")
            return
        on, off = dash
        carry, drawing = 0.0, True
        for a, b in zip(pts[:-1], pts[1:]):
            seg = float(np.linalg.norm(b[:2] - a[:2]))
            pos = 0.0
            while pos < seg:
                step = min((on if drawing else off) - carry, seg - pos)
                if drawing:
                    p, q = a + (b - a) * pos / seg, a + (b - a) * (pos + step) / seg
                    self.d.line(self._px([p, q]), fill=(*rgb, alpha), width=max(1, int(width * ss)))
                pos += step
                carry += step
                if carry >= (on if drawing else off) - 1e-9:
                    drawing, carry = not drawing, 0.0

    def polygon(self, pts, fill=None, outline=None, alpha: int = 255, width: float = 2) -> None:
        px = self._px(pts)
        if fill is not None:
            self.d.polygon(px, fill=(*fill, alpha))
        if outline is not None:
            self.d.line(px + [px[0]], fill=(*outline, 255), width=max(1, int(width * self.ss)), joint="curve")

    def text_tag(self, text: str, anchor, size: int, fill, text_rgb, alpha: int, pad: int = 8, align: str = "left",
                 radius: int = 7, margin: int = 8) -> tuple[int, int, int, int]:
        """A rounded tag; `anchor` is its top-left (align left), top-right (right) or top-centre (centre), kept inside the
        frame by `margin`. Returns (left, top, right, bottom) in px."""
        f, ss = font(self.files, size * self.ss), self.ss
        box = self.d.textbbox((0, 0), text, font=f)
        w, h = (box[2] - box[0]) / ss + 2 * pad, (box[3] - box[1]) / ss + 2 * pad
        x, y = anchor
        x = x - w if align == "right" else x - w / 2 if align == "centre" else x
        x = min(max(x, margin), self.cam.width - w - margin)
        y = min(max(y, margin), self.cam.height - h - margin)
        self.d.rounded_rectangle([x * ss, y * ss, (x + w) * ss, (y + h) * ss], radius=radius * ss, fill=(*fill, alpha))
        self.d.text(((x + pad) * ss - box[0], (y + pad) * ss - box[1]), text, font=f, fill=(*text_rgb, 255))
        return int(x), int(y), int(x + w), int(y + h)

    # --- 3D-aware helpers -------------------------------------------------------------------------------------------
    def wire_box(self, lo, hi, rgb, width: float, alpha: int = 255, dash=None) -> np.ndarray:
        px = self.cam.project(box_corners(lo, hi))
        for a, b in CUBE_EDGES:
            self.polyline(px[[a, b]], rgb, width, alpha, dash)
        return px

    def ring(self, centre, normal, radius: float, rgb, width: float, alpha: int = 255, dash=None, n: int = 64) -> None:
        px = self.cam.project(circle_points(centre, normal, radius, n))
        self.polyline(np.vstack([px, px[:1]]), rgb, width, alpha, dash)

    def disc(self, centre, normal, radius: float, rgb, alpha: int = 255, ring_rgb=None, ring_w: float = 0,
             n: int = 48) -> None:
        px = self.cam.project(circle_points(centre, normal, radius, n))
        self.polygon(px, fill=rgb, alpha=alpha)
        if ring_rgb is not None:
            self.polyline(np.vstack([px, px[:1]]), ring_rgb, ring_w)

    def arrow3d(self, path3d, rgb, width: float, head_len: float, head_half: float, outline=None) -> None:
        """A 3D polyline with an arrow head of world size `head_len` x 2 `head_half` at its end. The head is a flat triangle
        whose width runs perpendicular to the path and the view ray (it faces the camera); the shaft, cut at the head's
        base, has a dark outline."""
        spec = self.style["arrow"]
        outline = outline or self.rgb("ink")
        path3d = np.asarray(path3d, float)
        tip, tangent = path3d[-1], path3d[-1] - path3d[-2]
        tangent = tangent / np.linalg.norm(tangent)
        side = np.cross(tangent, tip - self.cam.eye)
        side /= np.linalg.norm(side)
        base = tip - tangent * head_len
        cut = path3d[:-1].copy()
        cut = np.vstack([cut, base]) if np.linalg.norm(path3d[-2] - tip) > head_len else np.vstack([cut[:-1], base])
        px = self.cam.project(cut)
        self.polyline(px, outline, width + spec["outline_extra"])
        head = self.cam.project(np.array([tip, base + side * head_half, base - side * head_half]))
        self.polygon(head, fill=rgb, outline=outline, width=spec["head_outline_width"])
        self.polyline(px, rgb, width)

    def badge(self, text: str) -> None:
        b = self.style["tags"]["badge"]
        self.text_tag(text, (self.cam.width - b["right"], b["top"]), b["size"], self.rgb("badge"), self.rgb("ink"),
                      b["alpha"], align="right")

    def composite(self, base: Image.Image) -> Image.Image:
        small = self.layer.resize((self.cam.width, self.cam.height), Image.LANCZOS)
        return Image.alpha_composite(base.convert("RGBA"), small).convert("RGB")


# ------------------------------------------------------------------------------------------------------------ scenes
def ghost_box(cv: Canvas, g: Guidance) -> None:
    s = cv.style["ghost_box"]
    cv.wire_box(*g.ghost_box, cv.rgb("sky"), s["sky"]["width"], s["sky"]["alpha"], tuple(s["dash"]))
    cv.wire_box(*g.ghost_box, cv.rgb("white"), s["white"]["width"], s["white"]["alpha"], tuple(s["dash"]))


def hotspot(cv: Canvas, g: Guidance) -> None:
    s, white, action = cv.style["hotspot"], cv.rgb("white"), cv.rgb("action")
    cv.disc(g.contact, g.normal, s["radius_m"], action, s["alpha"], ring_rgb=white, ring_w=s["disc_ring_width"])
    cv.ring(g.contact, g.normal, s["ring_radius_m"], white, s["ring_white"]["width"], s["ring_white"]["alpha"])
    cv.ring(g.contact, g.normal, s["ring_radius_m"], action, s["ring_action"]["width"], s["ring_action"]["alpha"])


def action_arrow(cv: Canvas, g: Guidance) -> None:
    a = cv.style["arrow"]
    cv.arrow3d(g.path, cv.rgb("action"), a["width"], a["head_len_m"], a["head_half_m"])


def tag_near(cv: Canvas, text: str, px, dy: float, fill: str = "tag", text_rgb: str = "white", size: int | None = None) -> None:
    t = cv.style["tags"]["action"]
    cv.text_tag(text, (px[0], px[1] + dy), size or t["size"], cv.rgb(fill), cv.rgb(text_rgb), t["alpha"], t["pad"],
                align="centre", radius=t["radius"], margin=t["margin"])


def corner_tags(cv: Canvas, text: dict, with_ghost: bool = True) -> None:
    t = cv.style["tags"]
    cv.text_tag(text["now"], t["now"]["xy"], t["now"]["size"], cv.rgb("tag"), cv.rgb("white"), t["now"]["alpha"])
    if with_ghost:
        cv.text_tag(text["ghost"], t["ghost"]["xy"], t["ghost"]["size"], cv.rgb("tag"), cv.rgb("sky"), t["ghost"]["alpha"],
                    t["ghost"]["pad"])


def draw_drawer(cv: Canvas, g: Guidance, text: dict) -> None:
    ghost_box(cv, g)
    action_arrow(cv, g)
    hotspot(cv, g)
    mid = cv.cam.project((g.path[0] + g.path[-1]) / 2)[0]
    tag_near(cv, g.label, mid, cv.style["drawer"]["label_dy"])
    corner_tags(cv, text)


def draw_door(cv: Canvas, g: Guidance, text: dict) -> None:
    s, ex = cv.style["door"], g.extra
    ghost_box(cv, g)
    ring = s["guide_ring"]
    cv.ring(ex["on_axis_at_contact"], ex["axis_world"], ex["radius"], cv.rgb("white"), ring["width"], ring["alpha"],
            tuple(ring["dash"]))  # the full circle about the hinge, then the swept fan and the arc
    cv.polygon(cv.cam.project(np.vstack([ex["on_axis_at_contact"], g.path])), fill=cv.rgb("action"), alpha=s["fan_alpha"])
    action_arrow(cv, g)
    hotspot(cv, g)
    h = s["hinge"]
    hinge = np.array([ex["pivot_world"] - ex["axis_world"] * h["half_length_m"],
                      ex["pivot_world"] + ex["axis_world"] * h["half_length_m"]])
    cv.polyline(cv.cam.project(hinge), cv.rgb("tag"), h["outline_width"])
    cv.polyline(cv.cam.project(hinge), cv.rgb("white"), h["width"])
    low = cv.cam.project(hinge[0])[0]
    cv.text_tag(text["hinge"], (low[0] + h["tag_dx"], low[1] + h["tag_dy"]), h["tag_size"], cv.rgb("tag"), cv.rgb("white"),
                h["tag_alpha"], h["tag_pad"])
    tag_near(cv, g.label, cv.cam.project(g.path[len(g.path) // 2])[0], s["label_dy"])
    corner_tags(cv, text)


def draw_object(cv: Canvas, g: Guidance, text: dict) -> None:
    s, ex, up = cv.style["object"], g.extra, np.array([0.0, 0.0, 1.0])
    white, sky = cv.rgb("white"), cv.rgb("sky")
    ob = s["old_box"]
    cv.wire_box(*g.ghost_box, white, ob["width"], ob["alpha"], tuple(ob["dash"]))  # faint: where it was
    for r in s["old_rings"]:
        cv.ring(ex["foot_old"], up, r["radius_m"], cv.rgb(r["colour"]), r["width"], r["alpha"], tuple(r["dash"]))
    oa, na = s["old_arrow"], s["now_arrow"]
    lift = s["arrow_from_m"]
    cv.arrow3d(np.array([ex["top_old"] + up * lift, ex["top_old"] + up * oa["to_m"]]), white, oa["width"], oa["head_len_m"],
               oa["head_half_m"], outline=cv.rgb("muted_outline"))
    nd = s["now_disc"]
    cv.disc(ex["foot_now"], up, nd["radius_m"], sky, nd["alpha"])  # target ring at the current position
    for r in s["now_rings"]:
        cv.ring(ex["foot_now"], up, r["radius_m"], cv.rgb(r["colour"]), r["width"], r["alpha"])
    cv.arrow3d(np.array([ex["top_now"] + up * lift, ex["top_now"] + up * na["to_m"]]), sky, na["width"], na["head_len_m"],
               na["head_half_m"])
    nb = s["now_box"]
    cv.wire_box(*g.now_box, white, nb["width"], nb["alpha"])
    tag_near(cv, g.label, cv.cam.project(ex["top_now"] + up * lift)[0], s["label_dy"])
    tag_near(cv, text["was_here"], cv.cam.project(ex["top_old"] + up * lift)[0], s["was_here_dy"], fill="white",
             text_rgb="muted_text", size=s["was_here_size"])
    corner_tags(cv, text, with_ghost=False)


DRAW = {"restore_drawer": draw_drawer, "close_door": draw_door, "retrieve_object": draw_object}


def render_still(g: Guidance, cam: Cam, plain: Image.Image, style: dict, text: dict, font_files, badge: str) -> tuple[Image.Image, Image.Image]:
    """(overlay still, plain still): the guidance on the "now" render, and the render itself; both with the badge."""
    cv = Canvas(cam, style, font_files)
    DRAW[g.kind](cv, g, text)
    cv.badge(badge)
    bare = Canvas(cam, style, font_files)
    bare.badge(badge)
    return cv.composite(plain), bare.composite(plain)
