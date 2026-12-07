"""Action primitives of AR guidance and the tasks built from them, as JSON-serialisable frozen dataclasses.

A task is an ordered list of steps. Four kinds of step:
  articulate   turn or slide a door or drawer: where to touch (contact, world metres), the joint (type, axis and pivot
               in world coordinates), how far (delta in joint units: rad revolute, m prismatic) and the joint value
               to reach (theta_target). Ground truth also carries the contact REGION and why it may be unavailable.
  move_object  carry an object from one position to another (world metres)
  take_away    remove an object that is there now (it was not there before)
  missing      an object that was there before and is gone; cannot be restored, only reported (last seen position)

Theta follows the stage-1a convention (affordance3d/revisits/manifest.py CONVENTIONS): pose(theta) = pose(0) rotated
by theta about axis_world through pivot_world (right-hand rule), or translated by theta * axis_world.

Restore tasks have kind "restore"; a later generator can add other kinds (for example a retrieval that opens a
container first) with the same step list.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Union

import numpy as np

from affordance3d.revisits.plan import PRISMATIC, REVOLUTE, UNITS

SCHEMA = 1
ARTICULATE, MOVE_OBJECT, TAKE_AWAY, MISSING = "articulate", "move_object", "take_away", "missing"
STEP_KINDS = (ARTICULATE, MOVE_OBJECT, TAKE_AWAY, MISSING)
RESTORE = "restore"
TASK_KINDS = (RESTORE,)
REGION_OK = "ok"
Vec3 = tuple[float, float, float]


def vec3(value: object, name: str) -> Vec3:
    """Three finite floats, or ValueError naming the field."""
    try:
        out = tuple(float(v) for v in value)  # type: ignore[union-attr]
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name}: expected three numbers, got {value!r}") from err
    if len(out) != 3 or not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name}: expected three finite numbers, got {value!r}")
    return out  # type: ignore[return-value]


def _opt_vec3(value: object, name: str) -> Vec3 | None:
    return None if value is None else vec3(value, name)


def _finite(value: object, name: str) -> float:
    out = float(value)  # type: ignore[arg-type]
    if not math.isfinite(out):
        raise ValueError(f"{name}: not a finite number")
    return out


def _round(values: Vec3 | None, digits: int = 6) -> list[float] | None:
    return None if values is None else [round(float(v), digits) for v in values]


@dataclass(frozen=True)
class ContactRegion:
    """An oriented box in world metres: `axes` rows are two in-plane unit vectors and the off-plane (normal) one;
    `half` the half-extents along them (the off-plane one is 0 for a face). shape: "face" (a drawer front) or "slab"
    (the part of a door panel away from the hinge)."""

    centre: Vec3
    axes: tuple[Vec3, Vec3, Vec3]
    half: Vec3
    shape: str

    def local(self, point: Vec3) -> np.ndarray:
        """`point` in the region's frame (along the two in-plane axes, then the normal), relative to the centre."""
        return np.asarray(self.axes) @ (np.asarray(point, dtype=float) - np.asarray(self.centre))

    def to_dict(self) -> dict:
        return {"centre": _round(self.centre), "axes": [_round(a) for a in self.axes], "half": _round(self.half),
                "shape": self.shape}

    @staticmethod
    def from_dict(d: dict) -> "ContactRegion":
        axes = tuple(vec3(a, "region.axes") for a in d["axes"])
        if len(axes) != 3:
            raise ValueError("region.axes: expected three axes")
        return ContactRegion(vec3(d["centre"], "region.centre"), axes, vec3(d["half"], "region.half"),  # type: ignore[arg-type]
                             str(d["shape"]))


@dataclass(frozen=True)
class Articulate:
    target: str  # joint name (stage-1a part name)
    instance: int  # stage-1a instance id of the part
    joint_type: str  # REVOLUTE or PRISMATIC
    contact: Vec3 | None  # where to touch, world metres; a prediction may leave it out
    axis_world: Vec3
    pivot_world: Vec3
    delta: float  # joint units; theta_target - theta now
    theta_target: float
    region: ContactRegion | None = None  # ground truth only
    region_status: str = REGION_OK  # ground truth: REGION_OK or why the region is unavailable
    now_closed: bool | None = None  # ground truth: the part is closed now (within the closed tolerance)
    target_closed: bool | None = None  # ground truth: the target value is closed
    kind: ClassVar[str] = ARTICULATE

    def __post_init__(self) -> None:
        if self.joint_type not in UNITS:
            raise ValueError(f"articulate {self.target}: unknown joint type {self.joint_type!r}")

    @property
    def unit(self) -> str:
        return UNITS[self.joint_type]

    def to_dict(self) -> dict:
        out = {"kind": self.kind, "target": self.target, "instance": self.instance, "joint_type": self.joint_type,
               "unit": self.unit, "contact": _round(self.contact), "axis_world": _round(self.axis_world),
               "pivot_world": _round(self.pivot_world), "delta": round(self.delta, 6),
               "theta_target": round(self.theta_target, 6)}
        if self.region is not None or self.region_status != REGION_OK:
            out["region"] = None if self.region is None else self.region.to_dict()
            out["region_status"] = self.region_status
        if self.now_closed is not None:
            out["now_closed"], out["target_closed"] = self.now_closed, self.target_closed
        return out

    @staticmethod
    def from_dict(d: dict) -> "Articulate":
        region = d.get("region")
        return Articulate(str(d["target"]), int(d["instance"]), str(d["joint_type"]), _opt_vec3(d.get("contact"), "contact"),
                          vec3(d["axis_world"], "axis_world"), vec3(d["pivot_world"], "pivot_world"),
                          _finite(d["delta"], "delta"), _finite(d["theta_target"], "theta_target"),
                          None if region is None else ContactRegion.from_dict(region),
                          str(d.get("region_status", REGION_OK)), d.get("now_closed"), d.get("target_closed"))


@dataclass(frozen=True)
class MoveObject:
    target: str
    instance: int
    from_pos: Vec3
    to_pos: Vec3
    kind: ClassVar[str] = MOVE_OBJECT

    def to_dict(self) -> dict:
        return {"kind": self.kind, "target": self.target, "instance": self.instance, "from": _round(self.from_pos),
                "to": _round(self.to_pos)}

    @staticmethod
    def from_dict(d: dict) -> "MoveObject":
        return MoveObject(str(d["target"]), int(d["instance"]), vec3(d["from"], "from"), vec3(d["to"], "to"))


@dataclass(frozen=True)
class TakeAway:
    target: str
    instance: int
    position: Vec3
    kind: ClassVar[str] = TAKE_AWAY

    def to_dict(self) -> dict:
        return {"kind": self.kind, "target": self.target, "instance": self.instance, "position": _round(self.position)}

    @staticmethod
    def from_dict(d: dict) -> "TakeAway":
        return TakeAway(str(d["target"]), int(d["instance"]), vec3(d["position"], "position"))


@dataclass(frozen=True)
class Missing:
    target: str
    instance: int
    last_seen: Vec3
    kind: ClassVar[str] = MISSING

    def to_dict(self) -> dict:
        return {"kind": self.kind, "target": self.target, "instance": self.instance, "last_seen": _round(self.last_seen)}

    @staticmethod
    def from_dict(d: dict) -> "Missing":
        return Missing(str(d["target"]), int(d["instance"]), vec3(d["last_seen"], "last_seen"))


Step = Union[Articulate, MoveObject, TakeAway, Missing]
_STEP_TYPES = {cls.kind: cls for cls in (Articulate, MoveObject, TakeAway, Missing)}


def step_from_dict(d: dict) -> Step:
    kind = d.get("kind")
    if kind not in _STEP_TYPES:
        raise ValueError(f"unknown step kind {kind!r}; expected one of {STEP_KINDS}")
    return _STEP_TYPES[kind].from_dict(d)


@dataclass(frozen=True)
class Task:
    id: str
    pair: str
    kind: str
    steps: tuple[Step, ...]
    group: str = ""  # ground truth: "pair" (every change of the pair) or "single" (one change)
    changes: tuple[int, ...] = field(default=())  # ground truth: indices into meta.json "changes"

    def __post_init__(self) -> None:
        if self.kind not in TASK_KINDS:
            raise ValueError(f"task {self.id}: unknown kind {self.kind!r}")

    def to_dict(self) -> dict:
        return {"id": self.id, "pair": self.pair, "kind": self.kind, "group": self.group, "changes": list(self.changes),
                "steps": [s.to_dict() for s in self.steps]}

    @staticmethod
    def from_dict(d: dict) -> "Task":
        return Task(str(d["id"]), str(d["pair"]), str(d["kind"]), tuple(step_from_dict(s) for s in d["steps"]),
                    str(d.get("group", "")), tuple(int(i) for i in d.get("changes", ())))


def motion_direction(joint_type: str, axis: Vec3, pivot: Vec3, delta: float, point: Vec3 | None,
                     eps_m: float) -> np.ndarray | None:
    """Unit direction in which `point` starts to move when the joint turns or slides by `delta`: sign(delta) * axis
    for a prismatic joint, the tangent sign(delta) * axis x (point - pivot) for a revolute one. None when it is
    undefined: delta 0, a revolute joint without a point, or a point within eps_m of the hinge axis."""
    if delta == 0:
        return None
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    if joint_type == PRISMATIC:
        return np.sign(delta) * a
    if joint_type != REVOLUTE:
        raise ValueError(f"unknown joint type {joint_type!r}")
    if point is None:
        return None
    tangent = np.cross(a, np.asarray(point, dtype=float) - np.asarray(pivot, dtype=float))
    size = float(np.linalg.norm(tangent))
    return None if size < eps_m else np.sign(delta) * tangent / size


def hinge_radius(axis: Vec3, pivot: Vec3, point: Vec3) -> float:
    """Distance of `point` from the line through `pivot` along `axis`."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    r = np.asarray(point, dtype=float) - np.asarray(pivot, dtype=float)
    return float(np.linalg.norm(r - (r @ a) * a))


def tasks_document(tasks: list[Task], kind: str, extra: dict) -> dict:
    """The JSON document of a task file (ground truth or predictions)."""
    return {"schema": SCHEMA, "kind": kind, **extra, "tasks": [t.to_dict() for t in tasks]}


def load_tasks(path: Path) -> tuple[dict, list[Task]]:
    """(the document without its tasks, the tasks) of a task or prediction file."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {doc.get('schema')!r}, expected {SCHEMA}")
    tasks = [Task.from_dict(t) for t in doc["tasks"]]
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate task ids")
    return {k: v for k, v in doc.items() if k != "tasks"}, tasks
