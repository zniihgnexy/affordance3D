"""What the AR demo draws, from a stage-1a pair's meta.json only (issue AFFO-38). No MuJoCo here; tested.

Illustration only: every value is the simulator's truth. Per mark, what each visit's view shows (visit 0 = "last visit",
visit 1 = "now"); the arrow, the label and the colour are the same in both:
    articulation  door or drawer moved: its box where it is in that visit; an arrow from where it was (theta before) to
                  where it is (theta after), along its joint: a drawer's runs above its top, a door's along its free edge
    rigid_move    object moved: its box where it is; a faint box where it is not (now: where it was); an arcing arrow
                  from the old place to the new one; in "now" a note "was here" at the old place
    removal       object removed: its box (last visit) or a faint box (now) where it stood
    addition      object added: a faint box (last visit) or its box (now) where it stands
    static_open   door or drawer open in both visits and unchanged: a grey box
The texts reuse the AFFO-37 templates (report/ar_demo_scene.py) with English strings from the config.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance3d.revisits.plan import PRISMATIC
from report.ar_demo_scene import amount, articulation_text, move_points, part_name

KINDS = ("articulation", "rigid_move", "removal", "addition", "static_open")
FREE_EDGE_SHARE = 0.98  # points of the box at least this share of the farthest distance from the hinge: the free edge


@dataclass(frozen=True)
class Box:
    lo: np.ndarray
    hi: np.ndarray

    @property
    def centre(self) -> np.ndarray:
        return (self.lo + self.hi) / 2

    @property
    def top(self) -> np.ndarray:
        return np.array([*self.centre[:2], self.hi[2]])

    def grown(self, margin: float) -> Box:
        return Box(self.lo - margin, self.hi + margin)

    def points(self) -> np.ndarray:
        """(27, 3): corners, edge and face midpoints and the centre."""
        axes = [np.array([lo, (lo + hi) / 2, hi]) for lo, hi in zip(self.lo, self.hi)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def as_box(aabb: list | None) -> Box | None:
    return None if aabb is None else Box(np.asarray(aabb[0], dtype=float), np.asarray(aabb[1], dtype=float))


@dataclass(frozen=True)
class Mark:
    key: str  # part or object name in meta.json
    kind: str
    label: str  # "Drawer: closed -> opened 29 cm"
    value: float | None  # the number in the label, unrounded (cm, degrees, or m of a move)
    boxes: tuple[Box | None, Box | None]  # highlighted box in visit 0 and visit 1
    ghosts: tuple[Box | None, Box | None]  # faint box in visit 0 and visit 1
    label_at: tuple[np.ndarray, np.ndarray]  # where the label floats in each visit
    arrow: np.ndarray | None = None  # (n, 3) polyline from where it was to where it is
    note: tuple[np.ndarray, str] | None = None  # extra label shown in "now" only ("Shaker: was here")


def display_object(category: str, names: dict) -> str:
    name = names.get(category, category.replace("_", " "))
    return name[:1].upper() + name[1:]


def arc(start: np.ndarray, end: np.ndarray, height: float, steps: int) -> np.ndarray:
    """(steps, 3) from start to end, bowed upwards by `height` in the middle."""
    t = np.linspace(0.0, 1.0, steps)[:, None]
    return (1 - t) * start + t * end + 4 * height * t * (1 - t) * np.array([0.0, 0.0, 1.0])


def drawer_arrow(part: dict, lift: float) -> np.ndarray:
    """A drawer's front at theta before -> at theta after, `lift` above its top (the drawer fills the path itself)."""
    v0, v1 = part["visits"]
    box0 = as_box(v0["aabb_world"])
    axis = np.asarray(v0["axis_world"], dtype=float)
    axis /= np.linalg.norm(axis)
    out = np.sign(v1["theta"] - v0["theta"]) * axis  # direction the part moved
    half = (box0.hi - box0.lo) / 2
    front = box0.centre + float(np.abs(out) @ half) * out
    front[2] = box0.hi[2] + lift
    return np.stack([front, move_points(front[None], part, 0, v1["theta"] - v0["theta"])[0]])


def door_arrow(part: dict, steps: int) -> np.ndarray:
    """The middle of a door's free edge swept from theta before to theta after about the hinge."""
    v0, v1 = part["visits"]
    axis = np.asarray(v0["axis_world"], dtype=float)
    axis /= np.linalg.norm(axis)
    points = as_box(v0["aabb_world"]).points()
    rel = points - np.asarray(v0["pivot_world"], dtype=float)
    dist = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
    edge = points[dist >= FREE_EDGE_SHARE * dist.max()].mean(axis=0)
    thetas = np.linspace(0.0, v1["theta"] - v0["theta"], steps)
    return np.stack([move_points(edge[None], part, 0, t)[0] for t in thetas])


def _articulation(part: dict, change: dict, cfg: dict) -> Mark:
    text = cfg["text"]
    detail, value = articulation_text(part, change, text)
    boxes = tuple(as_box(v["aabb_world"]).grown(cfg["box_grow_m"]) for v in part["visits"])
    arrow = drawer_arrow(part, cfg["arrow_lift_m"]) if part["joint_type"] == PRISMATIC else door_arrow(part, cfg["arc_steps"])
    title = part_name(part, cfg["names"]["parts"])
    return Mark(part["name"], "articulation", text["label"].format(title=title, detail=detail), value, boxes,
                (None, None), tuple(b.top + [0, 0, cfg["label_lift_m"]] for b in boxes), arrow)


def _object_change(obj: dict, change: dict, cfg: dict) -> Mark:
    text, kind, lift = cfg["text"], change["category"], np.array([0.0, 0.0, cfg["label_lift_m"]])
    places = [as_box(v["aabb_world"]) for v in obj["visits"]]  # None where absent
    places = [None if b is None else b.grown(cfg["box_grow_m"]) for b in places]
    name = display_object(obj["category"], cfg["names"]["objects"])
    value = change.get("distance_m") if kind == "rigid_move" else None
    detail = text[kind].format(amount=text["units"]["move"].format(value or 0.0))
    label = text["label"].format(title=text["titles"][kind].format(name=name), detail=detail)
    if kind == "rigid_move":
        arrow = arc(places[0].top + lift / 2, places[1].top + lift / 2, cfg["move_arc_m"], cfg["arc_steps"])
        note = (places[0].top + lift, text["was_here"].format(name=name))
        return Mark(obj["name"], kind, label, value, (places[0], places[1]), (places[1], places[0]),
                    (places[0].top + lift, places[1].top + lift), arrow, note)
    where = places[0] if kind == "removal" else places[1]
    boxes = (where, None) if kind == "removal" else (None, where)
    ghosts = (None, where) if kind == "removal" else (where, None)
    return Mark(obj["name"], kind, label, value, boxes, ghosts, (where.top + lift, where.top + lift))


def _static_open(part: dict, cfg: dict) -> Mark:
    box = as_box(part["visits"][1]["aabb_world"]).grown(cfg["box_grow_m"])
    title = part_name(part, cfg["names"]["parts"])
    label = cfg["text"]["label"].format(title=title, detail=cfg["text"]["static_open"])
    top = box.top + [0, 0, cfg["label_lift_m"]]
    return Mark(part["name"], "static_open", label, amount(part, part["theta_closed"], part["visits"][1]["theta"]),
                (box, box), (None, None), (top, top))


def marks(meta: dict, cfg: dict) -> list[Mark]:
    """Every change of the pair and every door or drawer open in both visits; `cfg` is the config's `overlay`."""
    parts = {p["name"]: p for p in meta["parts"]}
    objects = {o["name"]: o for o in meta["objects"]}
    found = []
    for change in meta["changes"]:
        if change["category"] == "articulation":
            found.append(_articulation(parts[change["target"]], change, cfg))
        else:
            found.append(_object_change(objects[change["target"]], change, cfg))
    found += [_static_open(p, cfg) for p in meta["parts"] if p["static_open"]]
    return sorted(found, key=lambda m: KINDS.index(m.kind))
