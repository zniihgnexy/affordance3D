"""One MultiScan scan pair as the explanation ladder sees it (stage 2b, AFFO-74): the same `Pair` as a stage-1a
RoboCasa pair, read from two real scans of one room.

    frames   each scan's depth RENDERED from its own mesh at its own recorded camera poses (every `frame_step`-th
             frame, LiDAR image geometry 192 x 256, cut at `max_depth_m`; see `multiscan.render` for why); a pixel
             without a surface is unknown to the see-through test, not free space (`unknown_as_unseen`); both scans
             in scan a's frame: scan b moved by the dataset's alignment (stage 1b's `transform_b_to_a`), no other
             registration. Colour: the mesh's vertex colours at the hit.
    labels   the part or object of the face hit (the mesh's per-face ids); scan b's are translated into scan a's ids
             through stage 1b's part pairs and used only by the upper-bound row and for scoring, as in stage 2a
    units    every articulated part of scan a with its non-articulated descendants (knobs, stickers), its annotated
             joint type, axis, origin, range and state (the memory's theta); every movable object of scan a
    truth    only for parts that stage 1b paired and did not flag ambiguous: changed (|state_b - state_a| at least
             10 deg or 3 cm) or unchanged. Unpaired and ambiguous parts and all objects stay in the memory but are
             not scored: MultiScan has no object correspondence across scans.

Conventions: rotation -> revolute, translation -> prismatic; theta in radians or metres from the closed pose, positive
about the annotated axis by the right-hand rule or along it (stage 1b), as in stage 1a, so the ladder is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance3d.explain.scene import (
    OBJECT,
    PART,
    PART_STATE,
    UNCHANGED,
    Frames,
    Pair,
    Unit,
    build_cloud,
    make_frames,
)
from affordance3d.multiscan import streams as S
from affordance3d.multiscan.annotations import load_json
from affordance3d.multiscan.mesh import Mesh, read_mesh
from affordance3d.multiscan.render import render

JOINT = {"rotation": "revolute", "translation": "prismatic"}
OBJECT_BASE = 1_000_000  # instance id of an object unit: OBJECT_BASE + objectId (part ids are far below)
MOVABLE = "movable"
UNKNOWN_DEPTH = 0.0  # see `unknown_as_unseen`


@dataclass(frozen=True)
class Truth:
    units: tuple[Unit, ...]
    unit_of_id: dict    # memory instance id -> uid
    labels_a: dict      # scan a: part id -> memory instance id, and ("object", objectId) -> memory instance id
    labels_b: dict      # scan b: part id -> memory instance id (paired parts and their descendants only)
    scored: frozenset   # uids with truth
    rows: dict          # uid -> stage-1b part-pair row (every paired part, ambiguous ones included)


def owners(annotation: dict) -> dict:
    """part id -> the id of its nearest articulated ancestor (itself when articulated); parts without one are absent."""
    parts = {p["partId"]: p for p in annotation["parts"]}
    out = {}
    for pid, part in parts.items():
        current, seen = part, set()
        while current is not None and current["partId"] not in seen:
            if current.get("articulations"):
                out[pid] = current["partId"]
                break
            seen.add(current["partId"])
            current = parts.get(current.get("parentId"))
    return out


def _part_unit(part: dict, uid: int, members: list[int], parent: int | None, row: dict | None) -> Unit:
    art = part["articulations"][0]
    changed = row is not None and bool(row["changed"])
    axis = np.asarray(art["axis"], float)
    return Unit(uid=uid, kind=PART, name=f"{part['label']}#{part['partId']}", ids=tuple(sorted(members)), parent=parent,
                joint_type=JOINT[art["type"]], axis=axis / np.linalg.norm(axis), pivot=np.asarray(art["origin"], float),
                range=(float(art["rangeMin"]), float(art["rangeMax"])), theta0=float(art["state"]),
                gt=PART_STATE if changed else UNCHANGED, gt_delta=float(row["delta"]) if changed else None)


def build_truth(annotation_a: dict, annotation_b: dict, rows: list[dict]) -> Truth:
    """Units, instance-id maps and truth of one scan pair (`rows`: its stage-1b part pairs)."""
    parts = {p["partId"]: p for p in annotation_a["parts"]}
    owner_a, owner_b = owners(annotation_a), owners(annotation_b)
    order = sorted(pid for pid, p in parts.items() if p.get("articulations"))
    uid_of = {pid: k for k, pid in enumerate(order)}
    row_of = {r["part_a"]: r for r in rows}
    units, scored, unit_rows = [], set(), {}
    for pid in order:
        parent = owner_a.get(parts[pid].get("parentId"))
        row = row_of.get(pid)
        units.append(_part_unit(parts[pid], uid_of[pid], [q for q, o in owner_a.items() if o == pid],
                                None if parent is None else uid_of[parent], row))
        if row is not None:
            unit_rows[uid_of[pid]] = row
            if not row["ambiguous"]:
                scored.add(uid_of[pid])
    labels_a = {q: q for q in owner_a}
    for obj in sorted(annotation_a["objects"], key=lambda o: o["objectId"]):
        if obj["mobilityType"] == MOVABLE and any(q not in owner_a for q in obj.get("partIds", [])):
            ident = OBJECT_BASE + obj["objectId"]
            # in the memory, without truth; it has no pose in scan b (never asked for: no scan-b point is an object)
            units.append(Unit(uid=len(units), kind=OBJECT, name=f"{obj['label']}#{obj['objectId']}", ids=(ident,),
                              parent=None, pose=(np.eye(4), None)))
            labels_a[("object", obj["objectId"])] = ident
    pair_of_b = {r["part_b"]: r["part_a"] for r in rows}
    labels_b = {q: pair_of_b[o] for q, o in owner_b.items() if o in pair_of_b}
    return Truth(units=tuple(units), unit_of_id={i: u.uid for u in units for i in u.ids}, labels_a=labels_a,
                 labels_b=labels_b, scored=frozenset(scored), rows=unit_rows)


def face_labels(mesh: Mesh, labels: dict) -> np.ndarray:
    """Per face, the memory instance id of its part, else of its movable object, else 0."""
    out = np.zeros(len(mesh.faces), np.int64)
    for q, ident in labels.items():
        if not isinstance(q, tuple):
            out[mesh.face_part == q] = ident
    for q, ident in labels.items():
        if isinstance(q, tuple):
            out[(out == 0) & (mesh.face_object == q[1])] = ident
    return out


@dataclass(frozen=True)
class Scan:
    root: Path  # folder holding one sub-folder per scan
    scan: str

    def path(self, suffix: str) -> Path:
        return self.root / self.scan / f"{self.scan}{suffix}"

    def poses(self) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3, 3) colour intrinsics and (N, 4, 4) camera-to-world poses in the scan's own frame (x right, y down,
        z ahead)."""
        K, arkit = S.read_cameras(self.path(".jsonl"))
        return K, S.cameras_in_scan(arkit, load_json(self.path(".align.json")))


def chosen_frames(n_frames: int, cfg: dict) -> list[int]:
    return S.frame_indices(n_frames, cfg["input"]["frame_step"], cfg["input"]["frame_offset"])


def read_scan(scan: Scan, to_pair: np.ndarray, labels: dict, cfg: dict, indices: list[int] | None = None
              ) -> tuple[Frames, np.ndarray, np.ndarray]:
    """One scan's rendered frames in the pair's frame: Frames, depth (inf: no surface) and per-pixel instance ids."""
    inp = cfg["input"]
    K_all, poses = scan.poses()
    indices = chosen_frames(len(poses), cfg) if indices is None else indices
    K = S.depth_intrinsics(np.median(K_all[indices], axis=0), stride=inp["stride"])
    shape = (S.FRAME_SHAPE[0] // inp["stride"], S.FRAME_SHAPE[1] // inp["stride"])
    mesh = read_mesh(scan.path(".ply"))
    shot = render(mesh, K, poses[indices], shape)
    depth = np.where(shot.depth < inp["max_depth_m"], shot.depth, np.inf).astype(np.float32)
    ids = np.where(np.isfinite(depth) & (shot.face >= 0), face_labels(mesh, labels)[np.maximum(shot.face, 0)], 0)
    frames = unknown_as_unseen(K, to_pair @ poses[indices], depth, shot.rgb, cfg["evidence"]["window_px"])
    return frames, depth, ids.astype(np.int32)


def unknown_as_unseen(K: np.ndarray, cam_to_world: np.ndarray, depth: np.ndarray, rgb: np.ndarray, window: int
                      ) -> Frames:
    """Frames for the see-through test in which a pixel without a surface (inf: a hole in the mesh, no sensor
    return, or farther than the depth cut) is UNKNOWN, not free space: it gets depth 0, so neither it nor its window
    contradicts a point (a point is contradicted only when the nearest depth in the window lies beyond it) and it
    confirms nothing. In stage 2a's RoboCasa renders every pixel has a surface, so there an empty pixel is free space;
    in a real scan it means "not measured". The clouds keep surfaces only (inf stays inf there)."""
    return make_frames(K, cam_to_world, np.where(np.isfinite(depth), depth, UNKNOWN_DEPTH).astype(np.float32), rgb,
                       window)


def load_ms_pair(entry: dict, rows: list[dict], cfg: dict, root: Path) -> tuple[Pair, Truth]:
    """The pair of `entry` (a row of stage 1b's scan_pairs.json) with its truth."""
    data = root / cfg["data"]["scans_dir"]
    scans = Scan(data, entry["scan_a"]), Scan(data, entry["scan_b"])
    truth = build_truth(load_json(scans[0].path(".annotations.json")), load_json(scans[1].path(".annotations.json")),
                        rows)
    to_pair = (np.eye(4), np.asarray(entry["transform_b_to_a"], float))
    read = [read_scan(s, T, lab, cfg) for s, T, lab in zip(scans, to_pair, (truth.labels_a, truth.labels_b))]
    clouds = [build_cloud(f, d, m, cfg["input"]["voxel_m"]) for f, d, m in read]
    meta = {"pair": entry["pair"], "scan_a": entry["scan_a"], "scan_b": entry["scan_b"],
            "frames": [len(r[0].world_to_cam) for r in read]}
    pair = Pair(name=entry["pair"], meta=meta, visits=(read[0][0], read[1][0]), memory=clouds[0], observed=clouds[1],
                units=truth.units, unit_of_id=truth.unit_of_id)
    return pair, truth


def scan_halves(entry: dict, cfg: dict, root: Path) -> tuple[list, Truth]:
    """Scan a alone, its selected frames split into even and odd (the noise check; scan b is never read)."""
    scan = Scan(root / cfg["data"]["scans_dir"], entry["scan_a"])
    annotation = load_json(scan.path(".annotations.json"))
    truth = build_truth(annotation, annotation, [])
    _, poses = scan.poses()
    chosen = chosen_frames(len(poses), cfg)
    return [read_scan(scan, np.eye(4), truth.labels_a, cfg, chosen[k::2]) for k in (0, 1)], truth
