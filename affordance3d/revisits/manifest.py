"""Pair records (meta.json), the run's manifest, and the checks run on them (no simulator needed).

A pair folder holds meta.json (the truth), timing.json, and visit_0/ and visit_1/ with rgb/, depth/ and mask/
(one PNG per frame), cameras.json (K and camera-to-world per frame) and instance_pixels.npy (pixels of every instance
per frame). The manifest (manifest.json) has one entry per pair: scene, changes, and every part's theta in both visits.

`check_run` compares the manifest with the files on disk and checks that theta has the stated units and sign: the
recorded body pose of every part in the second visit must equal its first-visit pose moved by the theta difference
about (or along) the recorded axis.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from affordance3d.revisits.plan import CATEGORIES, PRISMATIC, REVOLUTE, UNITS, allocate_pairs, closed_theta

SCHEMA = 1
CONVENTIONS = {
    "theta": "joint coordinate; rad for revolute, m for prismatic; pose(theta) = pose(0) rotated by theta about "
             "axis_world through pivot_world (right-hand rule), or translated by theta * axis_world",
    "camera": "cam_to_world 4x4, OpenCV axes (x right, y down, z forward); pixel centres at integer (u, v)",
    "depth": "planar depth in mm, uint16 PNG, 0 = no surface within max_depth_m",
    "mask": "uint16 PNG of instance ids: parts 1..P, objects P+1..P+O (ids in meta.json), 0 = everything else",
    "quat": "w, x, y, z",
}
FRAME_DIRS = ("rgb", "depth", "mask")


def pair_meta(index: int, attempt: int, drawn: dict, categories: tuple[str, ...], inv, truth: list[dict],
              records: list[dict], visits: list[dict], static_open: tuple[str, ...], walk: dict) -> dict:
    """The truth of one pair. `inv` is robocasa_scene.Inventory; `truth` holds one dict per visit."""
    parts = [{"id": k + 1, "name": p["name"], "fixture": p["fixture"], "fixture_type": p["fixture_type"],
              "joint_type": p["joint_type"], "unit": UNITS[p["joint_type"]], "range": [round(r, 6) for r in p["range"]],
              "theta_closed": closed_theta(*p["range"]), "eligible": bool(p["eligible"]), "parent": p["parent"],
              "static_open": p["name"] in static_open, "visits": [truth[0]["parts"][k], truth[1]["parts"][k]]}
             for k, p in enumerate(inv.parts)]
    first = len(parts) + 1
    objects = [{"id": first + k, "name": o["name"], "category": o["category"], "asset": o["asset"],
                "visits": [truth[0]["objects"][k], truth[1]["objects"][k]]} for k, o in enumerate(inv.objects)]
    return {"schema": SCHEMA, "pair": f"pair_{index:04d}", "index": index, "attempt": attempt,
            "scene": {"layout": drawn["layout"], "style": drawn["style"], "env_seed": drawn["env_seed"],
                      "object_slots": drawn["slots"]},
            "planned_categories": list(categories), "conventions": CONVENTIONS, "parts": parts, "objects": objects,
            "changes": records, "visits": visits,
            "walk": {"free_cells": walk["free_cells"], "clusters": walk["clusters"],
                     "viewpoints": [{"eye": np.round(v.eye, 4).tolist(), "target": np.round(v.target, 4).tolist()}
                                    for v in walk["viewpoints"]]}}


def manifest_entry(meta: dict) -> dict:
    keys = ("category", "target", "instance", "before", "after", "delta", "unit", "distance_m", "carries", "seen_frames")
    return {"pair": meta["pair"], "index": meta["index"], "attempt": meta["attempt"],
            "layout": meta["scene"]["layout"], "style": meta["scene"]["style"],
            "categories": [c["category"] for c in meta["changes"]],
            "changes": [{k: c[k] for k in keys if k in c} for c in meta["changes"]],
            "thetas": {p["name"]: [p["visits"][0]["theta"], p["visits"][1]["theta"]] for p in meta["parts"]},
            "present": {o["name"]: [o["visits"][0]["present"], o["visits"][1]["present"]] for o in meta["objects"]},
            "frames": [v["frames"] for v in meta["visits"]]}


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix about unit `axis` by `angle` radians (right-hand rule)."""
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def quat_matrix(q_wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(q_wxyz, dtype=float) / np.linalg.norm(q_wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def angle_between(r_a: np.ndarray, r_b: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(r_a.T @ r_b) - 1) / 2, -1.0, 1.0)))


def part_motion_errors(part: dict, tol_m: float, tol_rad: float) -> list[str]:
    """The second visit's body pose must be the first moved by the theta difference about/along the recorded axis."""
    v0, v1 = part["visits"]
    delta = v1["theta"] - v0["theta"]
    if part["unit"] != UNITS[part["joint_type"]]:
        return [f"{part['name']}: unit {part['unit']} for a {part['joint_type']} joint"]
    errors = []
    lo, hi = part["range"]
    for v in (v0, v1):
        if not lo - 1e-6 <= v["theta"] <= hi + 1e-6:
            errors.append(f"{part['name']}: theta {v['theta']} outside range {part['range']}")
    axis, pivot = np.asarray(v0["axis_world"]), np.asarray(v0["pivot_world"])
    p0, p1 = np.asarray(v0["body_pos"]), np.asarray(v1["body_pos"])
    r0, r1 = quat_matrix(v0["body_quat_wxyz"]), quat_matrix(v1["body_quat_wxyz"])
    if part["joint_type"] == REVOLUTE:
        turn = rotation(axis, delta)
        expected_p, expected_r = turn @ (p0 - pivot) + pivot, turn @ r0
    elif part["joint_type"] == PRISMATIC:
        expected_p, expected_r = p0 + delta * axis / np.linalg.norm(axis), r0
    else:
        return [f"{part['name']}: unknown joint type {part['joint_type']}"]
    gap_m, gap_rad = float(np.linalg.norm(p1 - expected_p)), angle_between(expected_r, r1)
    if gap_m > tol_m or gap_rad > tol_rad:
        errors.append(f"{part['name']}: pose after delta theta {delta:+.4f} {part['unit']} is off by {gap_m:.5f} m "
                      f"and {gap_rad:.5f} rad")
    return errors


def carried(meta: dict) -> set[str]:
    """Parts nested under a part that changed (they move with it although their own theta stays)."""
    parent = {p["name"]: p.get("parent") for p in meta["parts"]}
    changed = {c["target"] for c in meta["changes"] if c["category"] == "articulation"}
    moved = set()
    for name, first in parent.items():
        above = first
        while above is not None:
            if above in changed:
                moved.add(name)
                break
            above = parent.get(above)
    return moved


def change_errors(meta: dict, cfg: dict) -> list[str]:
    """Changed parts and objects are exactly the recorded changes, each of the right kind and size."""
    errors = []
    min_delta = {REVOLUTE: cfg["changes"]["min_delta"]["revolute_rad"],
                 PRISMATIC: cfg["changes"]["min_delta"]["prismatic_m"]}
    by_target = {c["target"]: c for c in meta["changes"]}
    if sorted(c["category"] for c in meta["changes"]) != sorted(meta["planned_categories"]):
        errors.append(f"changes {[c['category'] for c in meta['changes']]} differ from the plan")
    for part in meta["parts"]:
        v0, v1 = part["visits"]
        change = by_target.get(part["name"])
        if change is None and v0["theta"] != v1["theta"]:
            errors.append(f"{part['name']}: theta changed without a recorded change")
        if change is not None:
            if abs(v1["theta"] - v0["theta"]) < min_delta[part["joint_type"]] - 1e-6:
                errors.append(f"{part['name']}: change {v1['theta'] - v0['theta']:+.4f} below the minimum")
            if (change["before"]["theta"], change["after"]["theta"]) != (v0["theta"], v1["theta"]):
                errors.append(f"{part['name']}: change record differs from the part's visits")
    expected = {"addition": (False, True), "removal": (True, False), "rigid_move": (True, True)}
    for obj in meta["objects"]:
        v0, v1 = obj["visits"]
        change = by_target.get(obj["name"])
        present = (v0["present"], v1["present"])
        if change is None:
            if present != (True, True) or v0["pos"] != v1["pos"] or v0["quat_wxyz"] != v1["quat_wxyz"]:
                errors.append(f"{obj['name']}: differs between visits without a recorded change")
            continue
        if present != expected[change["category"]]:
            errors.append(f"{obj['name']}: present {present} for a {change['category']}")
        if change["category"] == "rigid_move":
            moved = float(np.linalg.norm(np.subtract(v1["pos"][:2], v0["pos"][:2])))
            if moved < cfg["scenes"]["move_min_distance_m"] - 1e-6:
                errors.append(f"{obj['name']}: moved only {moved:.3f} m")
    for change in meta["changes"]:
        exists = (change["before"] is not None, change["after"] is not None)
        for seen, there in zip(change["seen_frames"], exists):
            if there and seen < cfg["visibility"]["min_frames"]:
                errors.append(f"{change['target']}: seen in {seen} frames")
    return errors


def file_errors(pair_dir: Path, meta: dict, cfg: dict) -> list[str]:
    """Every frame's RGB, depth and mask exist and are not empty; first and last decode at the right size."""
    from PIL import Image

    cam, errors = cfg["camera"], []
    for visit in meta["visits"]:
        folder = pair_dir / visit["dir"]
        cameras = json.loads((folder / "cameras.json").read_text())
        poses = np.asarray(cameras["cam_to_world"])
        if visit["frames"] != cam["frames_per_visit"] or len(poses) != visit["frames"]:
            errors.append(f"{visit['dir']}: {len(poses)} poses, {visit['frames']} frames recorded")
        rot = poses[:, :3, :3]
        if np.abs(rot @ rot.transpose(0, 2, 1) - np.eye(3)).max() > 1e-4 or np.abs(np.linalg.det(rot) - 1).max() > 1e-4:
            errors.append(f"{visit['dir']}: a camera rotation is not a rotation")
        if visit["pose_check_max_m"] > cfg["check"]["pose_check_max_m"]:
            errors.append(f"{visit['dir']}: depth and ray cast disagree by {visit['pose_check_max_m']} m")
        names = {sub: set(os.listdir(folder / sub)) for sub in FRAME_DIRS}
        for i in range(visit["frames"]):
            for sub in FRAME_DIRS:
                name = f"{i:06d}.png"
                if name not in names[sub] or (folder / sub / name).stat().st_size == 0:
                    errors.append(f"{visit['dir']}/{sub}/{name} missing or empty")
        for i in {0, visit["frames"] - 1}:
            for sub, shape in (("rgb", (cam["height"], cam["width"], 3)), ("depth", (cam["height"], cam["width"])),
                               ("mask", (cam["height"], cam["width"]))):
                path = folder / sub / f"{i:06d}.png"
                if path.exists() and np.asarray(Image.open(path)).shape != shape:
                    errors.append(f"{visit['dir']}/{sub}/{i:06d}.png has the wrong shape")
        pixels = np.load(folder / "instance_pixels.npy")
        if pixels.shape != (visit["frames"], 1 + len(meta["parts"]) + len(meta["objects"])):
            errors.append(f"{visit['dir']}: instance_pixels.npy has shape {pixels.shape}")
    return errors


def category_stats(entries: list[dict]) -> dict:
    """Counts and shares of the change categories, and pairs by number of changes."""
    counts = {c: sum(e["categories"].count(c) for e in entries) for c in CATEGORIES}
    total = sum(counts.values())
    sizes: dict[int, int] = {}
    for e in entries:
        sizes[len(e["categories"])] = sizes.get(len(e["categories"]), 0) + 1
    return {"pairs": len(entries), "unchanged_pairs": sizes.get(0, 0), "changes": total, "per_category": counts,
            "share": {c: round(n / total, 4) if total else 0.0 for c, n in counts.items()},
            "pairs_by_number_of_changes": {str(k): v for k, v in sorted(sizes.items())}}


def check_run(folder: Path, cfg: dict) -> dict:
    """Manifest against disk, theta units and signs, changes against the plan; the report also goes to check.json."""
    entries = json.loads((folder / "manifest.json").read_text())
    plans = allocate_pairs(cfg["pairs"], cfg["changes"]["p_unchanged_pair"], tuple(cfg["changes"]["per_pair"]),
                           cfg["changes"]["category_weights"], cfg["seed"])
    errors = [] if len(entries) == cfg["pairs"] else [f"{len(entries)} pairs in the manifest, {cfg['pairs']} planned"]
    tol = cfg["check"]
    on_disk = sorted(p.name for p in (folder / "pairs").iterdir() if p.is_dir() and p.name.startswith("pair_"))
    if on_disk != sorted(e["pair"] for e in entries):
        errors.append("pair folders on disk differ from the manifest")
    for entry in entries:
        pair_dir = folder / "pairs" / entry["pair"]
        meta = json.loads((pair_dir / "meta.json").read_text())
        found = [f"{entry['pair']}: manifest entry differs from meta.json"] if manifest_entry(meta) != entry else []
        if sorted(entry["categories"]) != sorted(plans[entry["index"]].categories):
            found.append(f"{entry['pair']}: categories differ from the plan")
        riders = carried(meta)
        for part in meta["parts"]:
            if part["name"] in riders:  # its own theta must stay; its pose follows the changed part above it
                if part["visits"][0]["theta"] != part["visits"][1]["theta"]:
                    found.append(f"{entry['pair']}: {part['name']}: theta changed on a carried part")
                continue
            found += [f"{entry['pair']}: {e}" for e in part_motion_errors(part, tol["pose_m"], tol["pose_rad"])]
        found += [f"{entry['pair']}: {e}" for e in change_errors(meta, cfg) + file_errors(pair_dir, meta, cfg)]
        errors += found
    size = sum(f.stat().st_size for f in (folder / "pairs").rglob("*") if f.is_file())
    report = {"errors": errors, "pairs_checked": len(entries), "stats": category_stats(entries),
              "planned": category_stats([{"categories": list(p.categories)} for p in plans]),
              "disk_bytes": size, "disk_gb": round(size / 1e9, 2)}
    (folder / "check.json").write_text(json.dumps(report, indent=1))
    return report


def file_digests(pair_dir: Path, skip: tuple[str, ...] = ("timing.json",)) -> dict[str, str]:
    """sha256 of every file under a pair folder, by relative path."""
    return {str(f.relative_to(pair_dir)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(pair_dir.rglob("*")) if f.is_file() and f.name not in skip}


def compare_pairs(first: Path, second: Path, names: list[str]) -> dict:
    """Files that differ between two generations of the same pairs (timing.json aside)."""
    differences = {}
    for name in names:
        a, b = file_digests(first / name), file_digests(second / name)
        bad = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if bad:
            differences[name] = bad[:20] + ([f"... {len(bad) - 20} more"] if len(bad) > 20 else [])
    return {"pairs": names, "files_compared": sum(len(file_digests(first / n)) for n in names),
            "differences": differences}
