"""The stages of stage 1b (`scripts/multiscan_pairs.py`); each reads what the earlier stages wrote in the run folder.

Downloaded files go to <data_dir>/scans/<scan>/ (shared with later stages, never committed) and every download is
appended to <data_dir>/download_ledger.jsonl. Files of a run, in runs/stage1/<name>/:
  scans.json             the dataset listing (scan -> zip bytes), the ids in scans/scans.txt, and their agreement
  fetch.json             per scan: the zip directory, the files extracted, the bytes fetched
  scan_pairs.json        THE SCAN-PAIR LIST: per consecutive pair of scans of a scene: pair id, scene, scan_a, scan_b,
                         the scene's root scan, transform_b_to_a (4 x 4, row-major lists; maps scan b's frame to scan
                         a's), and the paths of both scans' annotations and alignment files
  pairs_check.json       the list against the dataset's file listing
  part_matches.json/.csv THE PART-PAIR TABLE: one row per matched articulation (see pairing.match_row); all geometry in
                         scan a's frame; state in rad (rotation) or m (translation); delta = state_b - state_a
  unmatched.json/.csv    articulations without a partner, with the reason
  pair_summary.json      per scan pair: joints, matches, changes, alignment residual
  state_audit.json       the field checks of `state` over every scan
  stats.json             counts and distributions of the changes; the download total
  check_sample.json, mesh_fetch.json, state_mesh_check.json, check_pages/check_<k>.jpg, check_verdict.json
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from affordance3d.geometry import transform_points
from affordance3d.multiscan import hub
from affordance3d.multiscan.annotations import (
    JOINT_TYPES,
    joints,
    load_json,
    moved,
    object_front,
    pair_transform,
    readable,
    reference_link,
    root_transforms,
    scene_of,
)
from affordance3d.multiscan.pairing import (
    check_sample,
    check_verdict,
    match_joints,
    match_row,
    scan_pairs,
    unmatched_row,
)
from affordance3d.multiscan.state_audit import agreement, field_checks, measured_delta, quantiles
from affordance3d.multiscan.stats import summarise

GB = 1e9


def _write(folder: Path, name: str, data: object) -> None:
    (folder / name).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def _read(folder: Path, name: str) -> object:
    return json.loads((folder / name).read_text(encoding="utf-8"))


def _flatten(row: dict) -> dict:
    flat = {}
    for key, value in row.items():
        if isinstance(value, list) and len(value) == 3 and all(isinstance(v, (int, float)) for v in value):
            flat.update({f"{key}_{axis}": v for axis, v in zip("xyz", value)})
        elif isinstance(value, list) and len(value) == 2:
            flat.update({f"{key}_min": value[0], f"{key}_max": value[1]})
        elif isinstance(value, (dict, list)):
            flat[key] = json.dumps(value)
        else:
            flat[key] = value
    return flat


def write_table(rows: list[dict], folder: Path, stem: str) -> None:
    """The rows as <stem>.json (authoritative) and <stem>.csv (vectors split into _x, _y, _z columns)."""
    _write(folder, f"{stem}.json", rows)
    flat = [_flatten(row) for row in rows]
    fields = list(dict.fromkeys(key for row in flat for key in row))
    with (folder / f"{stem}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)


def _paths(cfg: dict, root: Path) -> tuple[Path, Path]:
    data = root / cfg["data_dir"]
    return data / "scans", data / "download_ledger.jsonl"


def _check_budget(cfg: dict, ledger: Path, planned: int) -> None:
    done = hub.ledger_total(ledger)["total_bytes"]
    if done + planned > cfg["fetch"]["budget_gb"] * GB:
        raise SystemExit(f"downloaded {done / GB:.2f} GB, this stage plans {planned / GB:.2f} GB: above the approved "
                         f"{cfg['fetch']['budget_gb']} GB. Stop and ask the project lead.")


def _fetch_many(cfg: dict, scans: list[str], sizes: dict, suffixes: list[str], stage: str, root: Path) -> list[dict]:
    """Fetch the members with these suffixes from every scan's zip, in parallel; each scan is logged when done."""
    dest, ledger = _paths(cfg, root)
    revision, fetch_cfg = cfg["dataset"]["revision"], cfg["fetch"]
    records = []
    with ThreadPoolExecutor(fetch_cfg["workers"]) as pool:
        futures = [pool.submit(hub.fetch_scan, hub.hub_fetch(revision, f"scans/{scan}.zip", fetch_cfg["attempts"]),
                               sizes[scan], scan, suffixes, dest, fetch_cfg["small_read_bytes"]) for scan in scans]
        for future in as_completed(futures):
            record = future.result()
            hub.append_ledger(ledger, stage, [record])
            records.append(record)
    return sorted(records, key=lambda r: r["scan"])


def stage_fetch(cfg: dict, folder: Path, root: Path) -> None:
    revision = cfg["dataset"]["revision"]
    listing = hub.list_scans(revision)
    listed = hub.scan_ids_in_text(hub.read_file(revision, cfg["dataset"]["scan_list_file"]).decode("utf-8"))
    _write(folder, "scans.json", {
        "revision": revision, "zip_bytes": listing, "dataset_bytes": sum(listing.values()), "scans_txt": listed,
        "only_in_listing": sorted(set(listing) - set(listed)), "only_in_scans_txt": sorted(set(listed) - set(listing))})
    dest, ledger = _paths(cfg, root)
    _check_budget(cfg, ledger, 0)
    records = _fetch_many(cfg, list(listing), listing, cfg["fetch"]["annotation_suffixes"], "fetch", root)
    missing = [s for s in listing for kind in ("annotations", "align") if not (dest / s / f"{s}.{kind}.json").exists()]
    _write(folder, "fetch.json", {"scans": records, "fetched_bytes": sum(r["fetched_bytes"] for r in records),
                                  "missing": missing, "download": hub.ledger_total(ledger)})
    print(f"{len(records)} scans, {sum(r['fetched_bytes'] for r in records) / 1e6:.1f} MB fetched by this stage")
    if missing:
        raise SystemExit(f"missing annotation files: {missing[:10]}")


def _files(cfg: dict, scan: str, kind: str) -> str:
    return f"{cfg['data_dir']}/scans/{scan}/{scan}.{kind}.json"


def stage_pairs(cfg: dict, folder: Path, root: Path) -> None:
    listing = _read(folder, "scans.json")
    scans = sorted(listing["zip_bytes"])
    links = {scan: reference_link(load_json(root / _files(cfg, scan, "align"))) for scan in scans}
    roots = root_transforms(links)
    entries = [{"pair": f"{a}__{b}", "scene": scene_of(a), "scan_a": a, "scan_b": b, "root": roots[a][0],
                "transform_b_to_a": np.round(pair_transform(roots, a, b), 9).tolist(), "frame": a,
                "annotations_a": _files(cfg, a, "annotations"), "annotations_b": _files(cfg, b, "annotations"),
                "align_a": _files(cfg, a, "align"), "align_b": _files(cfg, b, "align")} for a, b in scan_pairs(scans)]
    per_scene = Counter(scene_of(scan) for scan in scans)
    multi = {scene: n for scene, n in per_scene.items() if n >= 2}
    roots_per_scene = Counter(len({roots[s][0] for s in scans if scene_of(s) == scene}) for scene in per_scene)
    check = {
        "scenes": len(per_scene), "scans": len(scans), "multi_scan_scenes": len(multi),
        "scans_in_multi_scan_scenes": sum(multi.values()), "pairs": len(entries),
        "pairs_expected": sum(n - 1 for n in multi.values()),
        "scenes_by_scan_count": dict(sorted(Counter(per_scene.values()).items())),
        "listing_equals_scans_txt": not listing["only_in_listing"] and not listing["only_in_scans_txt"],
        "scenes_by_number_of_roots": dict(roots_per_scene),
        "reference_targets": dict(Counter("none" if links[s][0] is None else ("scan 00" if links[s][0].endswith("_00")
                                                                             else "other") for s in scans)),
    }
    _write(folder, "scan_pairs.json", entries)
    _write(folder, "pairs_check.json", check)
    print(json.dumps(check))


def stage_match(cfg: dict, folder: Path, root: Path) -> None:
    rows, unmatched, summary = [], [], []
    for entry in _read(folder, "scan_pairs.json"):
        a, b = entry["scan_a"], entry["scan_b"]
        joints_a = joints(load_json(root / entry["annotations_a"]))
        own_b = joints(load_json(root / entry["annotations_b"]))
        joints_b = [moved(j, np.asarray(entry["transform_b_to_a"])) for j in own_b]
        matches, left = match_joints(joints_a, joints_b, cfg["match"])
        pair_rows = [match_row(a, b, joints_a[m["i"]], joints_b[m["j"]], m, cfg["changed"]) for m in matches]
        rows.extend(pair_rows)
        unmatched.extend(unmatched_row(a, b, (joints_a if u["side"] == "a" else own_b)[u["k"]], u) for u in left)
        steady = [r["perp_m"] for r in pair_rows if not r["changed"]]
        summary.append({"pair": entry["pair"], "scene": entry["scene"], "scan_a": a, "scan_b": b,
                        "joints_a": len(joints_a), "joints_b": len(own_b), "matched": len(pair_rows),
                        "changed": sum(r["changed"] for r in pair_rows), "ambiguous": sum(r["ambiguous"] for r in pair_rows),
                        "unmatched_a": sum(u["side"] == "a" for u in left), "unmatched_b": sum(u["side"] == "b" for u in left),
                        "alignment_residual_m": round(statistics.median(steady), 4) if steady else None})
    write_table(rows, folder, "part_matches")
    write_table(unmatched, folder, "unmatched")
    _write(folder, "pair_summary.json", summary)
    print(f"{len(rows)} part pairs, {sum(r['changed'] for r in rows)} changed, {len(unmatched)} unmatched")


def stage_audit(cfg: dict, folder: Path, root: Path) -> None:
    scans = sorted(_read(folder, "scans.json")["zip_bytes"])
    every = [j for scan in scans for j in joints(load_json(root / _files(cfg, scan, "annotations")))]
    report = {"scans": len(scans), "joints": len(every), **field_checks(every, cfg["state"]["closed_threshold"])}
    _write(folder, "state_audit.json", report)
    for joint_type in JOINT_TYPES:
        checks = {k: f"{v['pass']}/{v['of']}" for k, v in report[joint_type].items() if isinstance(v, dict) and "pass" in v}
        print(joint_type, report[joint_type]["joints"], json.dumps(checks))


def stage_stats(cfg: dict, folder: Path, root: Path) -> None:
    stats = summarise(_read(folder, "pair_summary.json"), _read(folder, "part_matches.json"),
                      _read(folder, "unmatched.json"), cfg)
    stats["download"] = hub.ledger_total(_paths(cfg, root)[1])
    _write(folder, "stats.json", stats)
    print(json.dumps({k: v for k, v in stats.items() if k != "by_type"}, indent=1))


def stage_sample(cfg: dict, folder: Path, root: Path) -> None:
    sample = check_sample(_read(folder, "part_matches.json"), cfg["check"], cfg["dev_scenes"])
    _write(folder, "check_sample.json", sample)
    print(f"{len(sample)} part pairs from {len({(r['scan_a'], r['scan_b']) for r in sample})} scan pairs")


def _sample_scans(folder: Path) -> list[str]:
    sample = _read(folder, "check_sample.json")
    return sorted({r["scan_a"] for r in sample} | {r["scan_b"] for r in sample})


def stage_mesh(cfg: dict, folder: Path, root: Path) -> None:
    scans = _sample_scans(folder)
    directory = {r["scan"]: r for r in _read(folder, "fetch.json")["scans"]}
    suffixes = tuple(cfg["fetch"]["mesh_suffixes"])
    planned = sum(packed for s in scans for name, _, packed in directory[s]["members"] if name.endswith(suffixes))
    _check_budget(cfg, _paths(cfg, root)[1], planned)
    records = _fetch_many(cfg, scans, {s: directory[s]["zip_bytes"] for s in scans}, list(suffixes), "mesh", root)
    _write(folder, "mesh_fetch.json", {"scans": scans, "planned_bytes": planned,
                                       "fetched_bytes": sum(r["fetched_bytes"] for r in records),
                                       "records": [{k: v for k, v in r.items() if k != "members"} for r in records],
                                       "download": hub.ledger_total(_paths(cfg, root)[1])})
    print(f"{len(scans)} meshes, {sum(r['fetched_bytes'] for r in records) / 1e6:.1f} MB fetched")


def _pair_meshes(cfg: dict, root: Path, entry: dict) -> tuple:
    from affordance3d.multiscan.mesh import read_mesh

    dest = _paths(cfg, root)[0]
    mesh_a = read_mesh(dest / entry["scan_a"] / f"{entry['scan_a']}.ply")
    mesh_b = read_mesh(dest / entry["scan_b"] / f"{entry['scan_b']}.ply")
    return mesh_a, mesh_b, transform_points(np.asarray(entry["transform_b_to_a"]), mesh_b.vertices)


def stage_mesh_state(cfg: dict, folder: Path, root: Path) -> None:
    from affordance3d.multiscan.mesh import part_points, part_vertex_ids

    entries = {e["pair"]: e for e in _read(folder, "scan_pairs.json")}
    wanted = sorted({f"{r['scan_a']}__{r['scan_b']}" for r in _read(folder, "check_sample.json")})
    rows = [r for r in _read(folder, "part_matches.json") if f"{r['scan_a']}__{r['scan_b']}" in wanted]
    parts = []
    for pair in wanted:
        entry = entries[pair]
        mesh_a, mesh_b, points_b = _pair_meshes(cfg, root, entry)
        own = {(j.part_id, j.index): j for j in joints(load_json(root / entry["annotations_a"]))}
        for r in (r for r in rows if r["scan_a"] == entry["scan_a"] and r["scan_b"] == entry["scan_b"]):
            m = measured_delta(own[(r["part_a"], r["art_a"])], part_points(mesh_a, r["part_a"]),
                               points_b[part_vertex_ids(mesh_b, r["part_b"])], cfg["state"]["min_radius_m"])
            item = {k: r[k] for k in ("scan_a", "scan_b", "part_a", "part_b", "label_a", "joint_type", "state_a",
                                      "state_b", "delta", "delta_readable", "changed")}
            item.update(m)
            if m["measured"] is not None:
                item["measured_readable"] = round(readable(r["joint_type"], m["measured"]), 3)
                item.update(agreement(r["joint_type"], r["delta"], m["measured"], cfg["state"]["mesh_tolerance"]))
            parts.append(item)
    summary = {}
    for joint_type in JOINT_TYPES:
        for changed in (True, False):
            group = [p for p in parts if p["joint_type"] == joint_type and p["changed"] == changed]
            measured = [p for p in group if p["measured"] is not None]
            summary[f"{joint_type}_{'changed' if changed else 'unchanged'}"] = {
                "parts": len(group), "measured": len(measured), "within_tolerance": sum(p["within"] for p in measured),
                "sign_agrees": sum(p["sign_agrees"] for p in measured) if changed else None,
                "abs_error_readable": quantiles([abs(p["error_readable"]) for p in measured])}
    changed_measured = [p for p in parts if p["changed"] and p["measured"] is not None]
    share = sum(p["within"] for p in changed_measured) / len(changed_measured) if changed_measured else None
    summary["changed_within_share"] = None if share is None else round(share, 4)
    summary["expected_share"] = cfg["state"]["min_agreeing_share"]
    _write(folder, "state_mesh_check.json", {"summary": summary, "parts": parts})
    print(json.dumps(summary, indent=1))


def stage_figure(cfg: dict, folder: Path, root: Path) -> None:
    from affordance3d.multiscan import figure as F
    from affordance3d.multiscan.mesh import part_points

    view = cfg["check"]["figure"]
    entries = {e["pair"]: e for e in _read(folder, "scan_pairs.json")}
    font, small = F.fonts()
    tiles, cache = [], {}
    for r in _read(folder, "check_sample.json"):
        entry = entries[f"{r['scan_a']}__{r['scan_b']}"]
        if entry["pair"] not in cache:
            cache = {entry["pair"]: _pair_meshes(cfg, root, entry)}
        mesh_a, mesh_b, points_b = cache[entry["pair"]]
        annotation = load_json(root / entry["annotations_a"])
        mine = part_points(mesh_a, r["part_a"])
        target = mine.mean(axis=0) if len(mine) else np.asarray(r["origin_a"])
        extent = float(np.linalg.norm(np.ptp(mine, axis=0))) if len(mine) else 0.5
        distance = float(np.clip(view["distance_factor"] * extent + view["distance_offset_m"], *view["distance_m"]))
        box = annotation["scanBbox"]
        centre = (np.asarray(box["min"]) + np.asarray(box["max"])) / 2
        panels = []
        for eye in F.views(target, object_front(annotation, r["part_a"]), centre, distance, view):
            panels.append(F.panel(mesh_a.vertices, mesh_a, r["part_a"], np.asarray(r["origin_a"]), np.asarray(r["axis_a"]),
                                  eye, target, f"a {r['scan_a']} part {r['part_a']}", view, small))
            panels.append(F.panel(points_b, mesh_b, r["part_b"], np.asarray(r["origin_b"]), np.asarray(r["axis_b"]),
                                  eye, target, f"b {r['scan_b']} part {r['part_b']}", view, small))
        tiles.append(F.row_tile(r["row"], r, panels, font))
    for path in F.pages(tiles, view, folder / "check_pages"):
        print(path)


def stage_verdict(cfg: dict, folder: Path, root: Path) -> None:
    path = root / cfg["check"]["judgements"]
    if not path.exists():
        raise SystemExit(f"judge the check pages first and write {cfg['check']['judgements']}")
    verdict = check_verdict(_read(folder, "check_sample.json"), load_json(path)["rows"], cfg["check"]["pass_share"])
    _write(folder, "check_verdict.json", verdict)
    print(json.dumps(verdict, indent=1))


STAGES = {"fetch": stage_fetch, "pairs": stage_pairs, "match": stage_match, "audit": stage_audit,
          "stats": stage_stats, "sample": stage_sample, "mesh": stage_mesh, "mesh_state": stage_mesh_state,
          "figure": stage_figure, "verdict": stage_verdict}
