"""Articulated parts of a MultiScan scan, and the alignment that puts two scans of one scene in one frame.

From the dataset documentation (smartscenes/multiscan, docs/read-the-docs/dataset/files/annotation.rst, output.rst):
- `<scan>.annotations.json` lists objects (with an oriented box and the ids of their parts) and parts. A part may
  carry `articulations`: type (rotation | translation), origin and axis in the scan's frame, state, rangeMin,
  rangeMax, isClosed. `parentId` is the id of the parent part. Part ids are numbered per scan.
- `<scan>.align.json` of every scan but a scene's reference holds `reference_scan_alignment`: the target scan and the
  column-major 4 x 4 transform that takes this scan's frame to the target's frame.
What `state` and the range mean is checked on the data by `state_audit` rather than taken from the documentation,
which contradicts itself (range "relative to the current state", yet "state is within [rangeMin, rangeMax]").
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from affordance3d.geometry import transform_points

JOINT_TYPES = ("rotation", "translation")
STATE_UNIT = {"rotation": "rad", "translation": "m"}
READABLE_UNIT = {"rotation": "deg", "translation": "cm"}
READABLE_FACTOR = {"rotation": 180.0 / math.pi, "translation": 100.0}


@dataclass(frozen=True)
class Joint:
    """One articulation of one part of one scan; origin and axis in the frame the record was made for."""

    scan: str
    part_id: int
    index: int  # position in the part's articulation list
    label: str
    joint_type: str
    origin: tuple[float, float, float]
    axis: tuple[float, float, float]  # unit length
    state: float
    range_min: float
    range_max: float
    is_closed: bool
    parent_label: str | None
    object_label: str | None

    @property
    def category(self) -> str:
        """The part category, for example "door" for the label "door.3"."""
        return self.label.split(".")[0]


def scene_of(scan: str) -> str:
    """scene_00012_03 -> scene_00012."""
    return scan.rsplit("_", 1)[0]


def scan_index(scan: str) -> int:
    """scene_00012_03 -> 3."""
    return int(scan.rsplit("_", 1)[1])


def column_major(values: list[float]) -> np.ndarray:
    """The 4 x 4 matrix stored as 16 numbers in column-major order."""
    if len(values) != 16:
        raise ValueError(f"a 4 x 4 transform needs 16 numbers, got {len(values)}")
    return np.reshape(np.asarray(values, float), (4, 4), order="F")


def readable(joint_type: str, value: float) -> float:
    """A state or state difference in degrees (rotation) or centimetres (translation)."""
    return value * READABLE_FACTOR[joint_type]


def from_readable(joint_type: str, value: float) -> float:
    """Degrees or centimetres back to radians or metres."""
    return value / READABLE_FACTOR[joint_type]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def joints(annotation: dict) -> list[Joint]:
    """Every articulation of every part of one scan's annotations."""
    scan = annotation["scanId"]
    labels = {part["partId"]: part["label"] for part in annotation["parts"]}
    owner = {pid: obj["label"] for obj in annotation["objects"] for pid in obj.get("partIds", [])}
    out = []
    for part in annotation["parts"]:
        for index, art in enumerate(part.get("articulations") or []):
            if art["type"] not in JOINT_TYPES:
                raise ValueError(f"{scan} part {part['partId']}: unknown articulation type {art['type']!r}")
            axis = np.asarray(art["axis"], float)
            norm = float(np.linalg.norm(axis))
            if norm < 1e-9:
                raise ValueError(f"{scan} part {part['partId']}: zero-length axis")
            out.append(Joint(
                scan=scan, part_id=int(part["partId"]), index=index, label=part["label"], joint_type=art["type"],
                origin=tuple(float(v) for v in art["origin"]), axis=tuple(float(v) for v in axis / norm),
                state=float(art["state"]), range_min=float(art["rangeMin"]), range_max=float(art["rangeMax"]),
                is_closed=bool(art["isClosed"]), parent_label=labels.get(part.get("parentId")),
                object_label=owner.get(part["partId"])))
    return out


def moved(joint: Joint, transform: np.ndarray) -> Joint:
    """A copy of the joint with origin and axis carried by a rigid 4 x 4 transform."""
    origin = transform_points(transform, np.asarray([joint.origin]))[0]
    axis = transform[:3, :3] @ np.asarray(joint.axis)
    axis = axis / np.linalg.norm(axis)
    return replace(joint, origin=tuple(float(v) for v in origin), axis=tuple(float(v) for v in axis))


def reference_link(align: dict) -> tuple[str | None, np.ndarray]:
    """(target scan, transform from this scan's frame to the target's), or (None, identity) for a reference scan."""
    link = align.get("reference_scan_alignment")
    if not link:
        return None, np.eye(4)
    return link["target_id"], column_major(link["transformation"])


def root_transforms(links: dict[str, tuple[str | None, np.ndarray]]) -> dict[str, tuple[str, np.ndarray]]:
    """For every scan: the root of its chain of reference scans, and the transform from its frame to the root's.

    Stops on a target that is not a scan of the dataset, on a target in another scene, and on a cycle.
    """
    out = {}
    for scan in links:
        chain, current, transform = [scan], scan, np.eye(4)
        while True:
            target, step = links[current]
            if target is None:
                break
            if target not in links:
                raise ValueError(f"{current}: reference scan {target} is not in the dataset")
            if scene_of(target) != scene_of(current):
                raise ValueError(f"{current}: reference scan {target} is in another scene")
            if target in chain:
                raise ValueError(f"{scan}: cycle of reference scans {chain + [target]}")
            transform = step @ transform
            chain.append(target)
            current = target
        out[scan] = (current, transform)
    return out


def pair_transform(roots: dict[str, tuple[str, np.ndarray]], scan_a: str, scan_b: str) -> np.ndarray:
    """The transform from scan b's frame to scan a's frame; both scans must have the same root."""
    root_a, to_root_a = roots[scan_a]
    root_b, to_root_b = roots[scan_b]
    if root_a != root_b:
        raise ValueError(f"{scan_a} and {scan_b} are aligned to different roots ({root_a}, {root_b})")
    return np.linalg.inv(to_root_a) @ to_root_b


def object_front(annotation: dict, part_id: int) -> np.ndarray | None:
    """The front direction of the oriented box of the object that owns the part, if there is one."""
    for obj in annotation["objects"]:
        if part_id in obj.get("partIds", []) and obj.get("obb", {}).get("front"):
            front = np.asarray(obj["obb"]["front"], float)
            return front / np.linalg.norm(front)
    return None
