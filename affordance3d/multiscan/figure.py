"""Check pages for the hand check of part pairs: the same part in its two scans, side by side, from the same cameras.

Each row is one part pair: [scan a, view 1 | scan b, view 1 | scan a, view 2 | scan b, view 2]. Both scans are drawn
in scan a's frame (scan b moved by the dataset's alignment), as coloured mesh vertices splatted with a depth test. The
paired part is tinted magenta, its annotated axis is a red arrow from the origin (yellow dot). View 1 looks at the part
from the front of the object that owns it; view 2 from the middle of the room (or turned when the two agree).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from affordance3d.multiscan.mesh import Mesh, part_vertex_ids
from affordance3d.revisits.figure import _font, _pages

MAGENTA = np.array([255, 0, 200], float)
BACKGROUND = (235, 235, 235)
UP = np.array([0.0, 0.0, 1.0])


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World-to-camera rotation (rows: right, down, forward), z up in the world."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, UP)
    right = right / np.linalg.norm(right) if np.linalg.norm(right) > 1e-6 else np.array([1.0, 0.0, 0.0])
    return np.stack([right, np.cross(forward, right), forward])


def project(points: np.ndarray, eye: np.ndarray, rotation: np.ndarray, size: tuple[int, int],
            fov_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (N, 2) and depth (N,) of world points; the field of view is horizontal."""
    width, height = size
    camera = (points - eye) @ rotation.T
    focal = 0.5 * width / math.tan(math.radians(fov_deg) / 2)
    z = camera[:, 2]
    safe = np.where(z > 1e-6, z, 1e-6)
    return np.column_stack([focal * camera[:, 0] / safe + width / 2, focal * camera[:, 1] / safe + height / 2]), z


def splat(points: np.ndarray, colours: np.ndarray, eye: np.ndarray, rotation: np.ndarray, size: tuple[int, int],
          fov_deg: float, radius_px: int, near_m: float = 0.2) -> np.ndarray:
    """An (H, W, 3) image of coloured points, each a square of side 2 * radius_px + 1, the nearest one winning."""
    width, height = size
    uv, z = project(points, eye, rotation, size, fov_deg)
    keep = z > near_m
    uv, z, colours = np.round(uv[keep]).astype(int), z[keep], colours[keep]
    offsets = [(dx, dy) for dx in range(-radius_px, radius_px + 1) for dy in range(-radius_px, radius_px + 1)]
    u = np.concatenate([uv[:, 0] + dx for dx, _ in offsets])
    v = np.concatenate([uv[:, 1] + dy for _, dy in offsets])
    depth, source = np.tile(z, len(offsets)), np.tile(np.arange(len(z)), len(offsets))
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pixel, depth, source = (v * width + u)[inside], depth[inside], source[inside]
    image = np.full((height * width, 3), BACKGROUND, np.uint8)
    if len(pixel):
        order = np.lexsort((depth, pixel))
        _, first = np.unique(pixel[order], return_index=True)
        winners = order[first]
        image[pixel[winners]] = colours[source[winners]]
    return image.reshape(height, width, 3)


def views(target: np.ndarray, front: np.ndarray | None, room_centre: np.ndarray, distance: float,
          view_cfg: dict) -> list[np.ndarray]:
    """Two camera positions looking at the target (scan a's frame)."""
    def horizontal(direction: np.ndarray) -> np.ndarray | None:
        flat = np.array([direction[0], direction[1], 0.0])
        return flat / np.linalg.norm(flat) if np.linalg.norm(flat) > 1e-6 else None

    to_room = horizontal(room_centre - target)
    first = horizontal(front) if front is not None else None
    first = first if first is not None else (to_room if to_room is not None else np.array([1.0, 0.0, 0.0]))
    second = to_room
    if second is None or float(first @ second) > math.cos(math.radians(30)):
        turn = math.radians(view_cfg["second_view_deg"])
        second = np.array([first[0] * math.cos(turn) - first[1] * math.sin(turn),
                           first[0] * math.sin(turn) + first[1] * math.cos(turn), 0.0])
    lift = math.radians(view_cfg["elevation_deg"])
    return [target + distance * (math.cos(lift) * d + math.sin(lift) * UP) for d in (first, second)]


def panel(mesh_points: np.ndarray, mesh: Mesh, part_id: int, origin: np.ndarray, axis: np.ndarray, eye: np.ndarray,
          target: np.ndarray, title: str, view_cfg: dict, font) -> Image.Image:
    """One view of one scan: the mesh (already in scan a's frame), the part tinted, the axis drawn."""
    size = (view_cfg["panel_width"], view_cfg["panel_height"])
    near = np.linalg.norm(mesh_points - target, axis=1) < view_cfg["crop_factor"] * np.linalg.norm(eye - target)
    colours = mesh.colours.astype(float)
    ids = part_vertex_ids(mesh, part_id)
    colours[ids] = 0.35 * colours[ids] + 0.65 * MAGENTA
    rotation = look_at(eye, target)
    image = Image.fromarray(splat(mesh_points[near], colours[near].astype(np.uint8), eye, rotation, size,
                                  view_cfg["fov_deg"], view_cfg["splat_px"]))
    draw = ImageDraw.Draw(image)
    ends = np.stack([origin - view_cfg["axis_back_m"] * axis, origin + view_cfg["axis_forward_m"] * axis, origin])
    (start, end, dot), depth = project(ends, eye, rotation, size, view_cfg["fov_deg"])
    if (depth > 0.2).all():
        draw.line([tuple(start), tuple(end)], fill=(220, 0, 0), width=3)
        tip = end - start
        if np.linalg.norm(tip) > 1:
            tip = tip / np.linalg.norm(tip) * 12
            side = np.array([-tip[1], tip[0]]) * 0.5
            draw.polygon([tuple(end), tuple(end - tip + side), tuple(end - tip - side)], fill=(220, 0, 0))
        draw.ellipse([dot[0] - 4, dot[1] - 4, dot[0] + 4, dot[1] + 4], fill=(255, 220, 0), outline=(0, 0, 0))
    draw.rectangle([0, 0, size[0], 18], fill=(255, 255, 255))
    draw.text((4, 2), title, fill=(0, 0, 0), font=font)
    return image


def row_tile(number: int, row: dict, panels: list[Image.Image], font) -> Image.Image:
    """The panels of one part pair with a header naming both parts, their states and the change."""
    unit = row["readable_unit"]
    factor = 180 / math.pi if row["joint_type"] == "rotation" else 100.0
    header = [
        (f"#{number}  {row['scan_a']} -> {row['scan_b']}   {row['joint_type']}   "
         f"change {row['delta_readable']:+.1f} {unit}   {'CHANGED' if row['changed'] else 'unchanged'}   "
         f"axis {row['angle_deg']:.1f} deg, line {100 * row['perp_m']:.1f} cm, along {100 * row['along_m']:.1f} cm"
         f"{'   AMBIGUOUS' if row['ambiguous'] else ''}"),
        (f"a: part {row['part_a']} {row['label_a']} of {row['object_a']}  state {row['state_a'] * factor:.1f} {unit} "
         f"({'closed' if row['closed_a'] else 'open'})      b: part {row['part_b']} {row['label_b']} of {row['object_b']}  "
         f"state {row['state_b'] * factor:.1f} {unit} ({'closed' if row['closed_b'] else 'open'})"),
    ]
    width = sum(p.width for p in panels) + 4 * (len(panels) - 1)
    tile = Image.new("RGB", (width, panels[0].height + 44), (255, 255, 255))
    draw = ImageDraw.Draw(tile)
    for k, line in enumerate(header):
        draw.text((4, 2 + 20 * k), line, fill=(0, 0, 0), font=font)
    x = 0
    for image in panels:
        tile.paste(image, (x, 44))
        x += image.width + 4
    return tile


def pages(tiles: list[Image.Image], view_cfg: dict, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    return _pages(tiles, view_cfg["rows_per_page"], "check", folder, view_cfg["jpeg_quality"])


def fonts() -> tuple:
    return _font(14), _font(12)
