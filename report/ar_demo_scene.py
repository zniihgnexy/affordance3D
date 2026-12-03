"""Truth side of the AR change-highlight demo (scripts/make_ar_demo.py, issue AFFO-37): what to draw on a frame.

Illustration only. Everything comes from the simulator's truth of a stage-1a pair (runs/stage1/<name>/pairs/pair_NNNN:
meta.json, per-visit cameras, depth and instance masks), never from a method. The "now" view is a frame of the second
visit; the "last time" view is the first visit's frame whose camera pose is nearest. On the "now" frame:
  changed door or drawer   outline, an arrow from where it was (theta before) to where it is (theta after), its value
  object added / moved     outline where it is now (a moved one also gets a ghost and an arrow from its old place)
  object removed           a ghost of it, carried over from the "last time" frame with its depth
  door or drawer ajar      grey outline, "open, but as last time" (open in both visits, unchanged)
The texts are templates from the config (configs/report/ar_demo.yaml), so the same code writes Chinese or English.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from affordance3d.frames import Frame
from affordance3d.revisits.manifest import rotation
from affordance3d.revisits.plan import PRISMATIC, REVOLUTE

DEPTH_SCALE = 1000.0  # stage-1a depth PNGs are uint16 millimetres


@dataclass(frozen=True)
class Visit:
    folder: Path
    intrinsics: np.ndarray
    poses: np.ndarray  # (F, 4, 4) camera to world, OpenCV axes
    pixels: np.ndarray  # (F, 1 + parts + objects) visible pixels of every instance id

    def frame(self, index: int) -> tuple[Frame, np.ndarray]:
        """The frame (RGB, depth in metres, camera) and its instance-id mask."""
        name = f"{index:06d}.png"
        rgb = np.asarray(Image.open(self.folder / "rgb" / name).convert("RGB"))
        depth = np.asarray(Image.open(self.folder / "depth" / name)).astype(np.float32) / DEPTH_SCALE
        mask = np.asarray(Image.open(self.folder / "mask" / name)).astype(np.int32)
        return Frame(index, rgb, depth, self.intrinsics, self.poses[index]), mask


@dataclass(frozen=True)
class Pair:
    name: str
    meta: dict
    visits: tuple[Visit, Visit]

    def part(self, name: str) -> dict:
        return next(p for p in self.meta["parts"] if p["name"] == name)

    def item(self, instance: int) -> dict:
        return next(i for i in self.meta["parts"] + self.meta["objects"] if i["id"] == instance)


def load_pair(folder: Path) -> Pair:
    meta = json.loads((folder / "meta.json").read_text())
    visits = []
    for v in meta["visits"]:
        cameras = json.loads((folder / v["dir"] / "cameras.json").read_text())
        visits.append(Visit(folder / v["dir"], np.asarray(cameras["K"], dtype=float),
                            np.asarray(cameras["cam_to_world"], dtype=float), np.load(folder / v["dir"] / "instance_pixels.npy")))
    return Pair(meta["pair"], meta, (visits[0], visits[1]))


def nearest_pose(poses: np.ndarray, pose: np.ndarray, metres_per_rad: float) -> int:
    """Index of the pose in `poses` nearest to `pose`: distance between camera centres plus the rotation angle between
    them weighted by `metres_per_rad`."""
    gap = np.linalg.norm(poses[:, :3, 3] - pose[:3, 3], axis=1)
    relative = np.einsum("nji,jk->nik", poses[:, :3, :3], pose[:3, :3])
    angle = np.arccos(np.clip((np.einsum("nii->n", relative) - 1) / 2, -1.0, 1.0))
    return int(np.argmin(gap + metres_per_rad * angle))


def move_points(points: np.ndarray, part: dict, visit: int, delta: float) -> np.ndarray:
    """World points of a part moved by `delta` of its joint coordinate: radians about the axis through the pivot
    (right-hand rule) for a revolute joint, metres along the axis for a prismatic one (the stage-1a convention)."""
    v = part["visits"][visit]
    axis = np.asarray(v["axis_world"], dtype=float)
    axis = axis / np.linalg.norm(axis)
    if part["joint_type"] == REVOLUTE:
        pivot = np.asarray(v["pivot_world"], dtype=float)
        return (points - pivot) @ rotation(axis, delta).T + pivot
    if part["joint_type"] == PRISMATIC:
        return points + delta * axis
    raise ValueError(f"unknown joint type {part['joint_type']}")


def motion_path(anchor: np.ndarray, part: dict, theta_from: float, theta_to: float, steps: int) -> np.ndarray:
    """(steps, 3): where a point of the part at `theta_to` (visit 2) was at each theta from `theta_from` to `theta_to`."""
    thetas = np.linspace(theta_from, theta_to, steps)
    return np.stack([move_points(anchor[None], part, 1, t - theta_to)[0] for t in thetas])


def amount(part: dict, theta_a: float, theta_b: float) -> float:
    """How far apart two joint values are, in display units: centimetres or degrees."""
    gap = abs(theta_b - theta_a)
    return gap * 100.0 if part["joint_type"] == PRISMATIC else float(np.degrees(gap))


def part_name(part: dict, names: dict) -> str:
    """Display name of a door or drawer: names[fixture_type][joint_type], else names["default"][joint_type]."""
    by_type = names.get(part["fixture_type"]) or names["default"]
    return by_type.get(part["joint_type"], names["default"][part["joint_type"]])


def object_name(category: str, names: dict) -> str:
    return names.get(category, category.replace("_", " "))


def articulation_text(part: dict, change: dict, text: dict) -> tuple[str, float]:
    """The line drawn for a changed door or drawer and the unrounded value it shows."""
    before, after, closed = change["before"]["theta"], change["after"]["theta"], part["theta_closed"]
    unit = text["units"][part["joint_type"]]
    if before == closed:
        value = amount(part, closed, after)
        return text["opened"].format(verb=text["verbs"][part["joint_type"]], amount=unit.format(value)), value
    if after == closed:
        value = amount(part, closed, before)
        return text["closed"].format(amount=unit.format(value)), value
    value = amount(part, before, after)
    return text["changed"].format(before=unit.format(amount(part, closed, before)),
                                  after=unit.format(amount(part, closed, after))), value


@dataclass(frozen=True)
class Mark:
    """One thing drawn on the "now" frame."""

    key: str  # stable id across frames (tag placement is kept per key)
    kind: str  # articulation | addition | removal | rigid_move | static_open
    instance: int
    title: str
    detail: str
    value: float | None = None  # the number shown (cm, degrees, or m for a move; unrounded), for the values table


def marks(pair: Pair, config: dict) -> list[Mark]:
    """Every change of the pair and every door or drawer ajar in both visits, as marks with their texts."""
    text, names = config["text"], config["names"]
    found = []
    for change in pair.meta["changes"]:
        kind = change["category"]
        if kind == "articulation":
            part = pair.part(change["target"])
            detail, value = articulation_text(part, change, text)
            found.append(Mark(part["name"], kind, part["id"], part_name(part, names["parts"]), detail, value))
            continue
        obj = next(o for o in pair.meta["objects"] if o["name"] == change["target"])
        label = object_name(obj["category"], names["objects"])
        value = change.get("distance_m") if kind == "rigid_move" else None
        detail = text[kind].format(amount=text["units"]["move"].format(value or 0.0))
        found.append(Mark(obj["name"], kind, obj["id"], text["titles"][kind].format(name=label), detail, value))
    for part in pair.meta["parts"]:
        if part["static_open"]:
            found.append(Mark(part["name"], "static_open", part["id"], part_name(part, names["parts"]),
                              text["static_open"], amount(part, part["theta_closed"], part["visits"][1]["theta"])))
    return found


def safe_counts(mask: np.ndarray, margin_px: int, size: int) -> np.ndarray:
    """Pixels of every instance id inside the frame minus a border of `margin_px` (a mark there is well in view)."""
    inner = mask[margin_px: mask.shape[0] - margin_px, margin_px: mask.shape[1] - margin_px]
    return np.bincount(inner.ravel(), minlength=size)[:size]


def visible_table(pair: Pair, metres_per_rad: float, margin_px: int) -> tuple[list[int], np.ndarray, np.ndarray]:
    """(nearest first-visit frame per second-visit frame, view score per frame and instance in visit 1, same in visit 0).
    The score is the instance's pixels; with margin_px > 0 (reads every mask) only those away from the border, times
    the square of the share of its pixels that are away from the border, so that a mark cut by the frame's edge
    scores low."""
    v0, v1 = pair.visits
    nearest = [nearest_pose(v0.poses, pose, metres_per_rad) for pose in v1.poses]
    if margin_px <= 0:
        return nearest, v1.pixels.astype(float), v0.pixels.astype(float)
    size = v1.pixels.shape[1]
    scores = []
    for v in (v0, v1):
        inner = np.stack([safe_counts(v.frame(i)[1], margin_px, size) for i in range(len(v.poses))]).astype(float)
        scores.append(inner * (inner / np.maximum(v.pixels, 1)) ** 2)
    return nearest, scores[1], scores[0]


def choose_view(pair: Pair, found: list[Mark], metres_per_rad: float, margin_px: int = 0) -> tuple[int, list[Mark], int]:
    """The "now" frame for a pair and the three marks it is chosen for: one door or drawer opened from closed, one
    object change, one part ajar in both visits. Over every such triple, the frame where the least visible of the three
    (a removed object: in the nearest first-visit frame; see visible_table for the score) scores highest.
    Returns (frame, triple, that score); raises ValueError when the pair lacks one of the kinds."""
    opened = [m for m in found if m.kind == "articulation" and pair.part(m.key)["visits"][0]["open_fraction"] == 0]
    objects = [m for m in found if m.kind in ("addition", "removal", "rigid_move")]
    ajar = [m for m in found if m.kind == "static_open"]
    if not (opened and objects and ajar):
        raise ValueError(f"{pair.name}: needs an opened door or drawer, an object change and a part ajar in both visits")
    nearest, now, last = visible_table(pair, metres_per_rad, margin_px)
    best = (-1.0, 0, [])
    for a in opened:
        for o in objects:
            for s in ajar:
                for i, j in enumerate(nearest):
                    score = min(float(last[j, m.instance] if m.kind == "removal" else now[i, m.instance]) for m in (a, o, s))
                    if score > best[0]:
                        best = (score, i, [a, o, s])
    return best[1], best[2], int(round(best[0]))


def walk_frames(view: int, count: int, frames: int) -> list[int]:
    """The "now" frames walked through before the view: the `count` before it, or when there are not that many, the
    `count` after it in reverse order (the walk then runs backwards up to the view)."""
    if view >= count:
        return list(range(view - count, view))
    return [f for f in range(view + count, view, -1) if f < frames]
