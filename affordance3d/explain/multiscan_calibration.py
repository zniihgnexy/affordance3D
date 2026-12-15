"""Cross-scan calibration of stage 2c (AFFO-77): the depth tolerance and the noise line of the explanation ladder, set
on MultiScan scan pairs in which no part changed, before any test pair is run.

Stage 2b (`ladder_gt_multiscan_v1`) kept the tolerance its noise check found within ONE scan (even frames against
odd ones). That check cannot see what differs between two scans of a room that did not change: two independent
reconstructions and the dataset's alignment. On the test pairs most unchanged parts then crossed the line. Here two
scans are compared exactly as the test compares them, on pairs where nothing changed:

    pairs    stage 1b's scan pairs with no part whose state changed (10 deg or 3 cm), minus the misaligned ones by the
             test's own rule (`data.misaligned.max_unmatched_share`); none of them is a test pair (`check_pairs`).
             Only their paired, unambiguous parts are measured, and all are unchanged; objects are not measured (no
             correspondence across scans, and nothing says they stayed put).
    input    the test's: each scan's depth rendered from its own mesh, scan b in scan a's frame by the dataset's
             alignment only (`multiscan_pair.load_ms_pair`); the shared residual (`residual.prepare`) at every
             tolerance of the grid (relative term kept).
    per part, its own points as the ladder counts them:
             V   area of its memory points that scan b sees through       O   area scan b could check
             A   area of its own scan-b points that scan a sees through and that L0 keeps (clusters at or above the
                 area line)                                               Ob  area of its scan-b points scan a could check
    crossing at (tolerance t, fraction f):  (V >= area and V >= f * O)  or  A >= area
             the two ways an unchanged part draws the ladder's attention. The vanished side is `residual.above_noise`
             (the L1 gate; removal needs V >= 0.5 O, inside it while f <= 0.5). The appeared side has no share term:
             L0, the L1 gate (`c_area`) and `report_added` act on any cluster at or above the area.
    checked  a part counts when scan b could check it (O >= area) or scan a could check its scan-b points (Ob >= area);
             a part neither side could check cannot cross and would only pad the share.
The rule (`choose`, fixed in the config before any calibration pair is read): the smallest tolerance t on the grid, and
at it the smallest fraction f on its grid (starting at stage 2b's 20%, at most the removal share 50%), at which at
least `pass_share` of the checked parts do not cross. Tolerance first because it is also the band of the state search
(a wider band costs state precision directly); the fraction only gates which parts are examined. The area line is not
calibrated: it is also the scoring threshold of `metrics.unit_records` and the visibility threshold, which the
re-judgment keeps. No (t, f) on the grids: nothing is chosen and no test pair may run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from affordance3d.explain.multiscan_noise import with_tolerance
from affordance3d.explain.multiscan_pair import load_ms_pair
from affordance3d.explain.multiscan_run import pair_jobs
from affordance3d.explain.residual import prepare
from affordance3d.explain.run import _plain
from affordance3d.explain.scene import UNCHANGED
from affordance3d.multiscan.pairset import misaligned_pairs

SUFFIX = "_calibration"
CALIBRATED = (("evidence", "tol_abs_m"), ("noise_line", "fraction"))  # what the calibration sets in the config


def _read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def calibration_view(cfg: dict) -> dict:
    """The config the calibration runs under: its own name, the values it sets left out. It is the same before and
    after those values are written into the config, so the calibration's run folder stays valid."""
    view = {**cfg, "name": cfg["name"] + SUFFIX}
    for section, key in CALIBRATED:
        view[section] = {**cfg[section], key: None}
    return view


def calibration_folder(cfg: dict, root: Path) -> Path:
    return root / cfg["outputs"] / (cfg["name"] + SUFFIX)


def is_calibrated(cfg: dict) -> bool:
    return all(cfg[section][key] is not None for section, key in CALIBRATED)


def _stage1(cfg: dict, root: Path) -> tuple[list[dict], dict, dict]:
    folder = root / cfg["data"]["stage1_dir"]
    summary = _read(folder / "pair_summary.json")
    entries = {e["pair"]: e for e in _read(folder / "scan_pairs.json")}
    rows: dict[str, list[dict]] = {}
    for row in _read(folder / "part_matches.json"):
        rows.setdefault(f"{row['scan_a']}__{row['scan_b']}", []).append(row)
    return summary, entries, rows


def expected_pairs(summary: list[dict], max_unmatched_share: float) -> list[str]:
    """The rule: stage 1b's scan pairs with no changed part, minus the misaligned ones."""
    misaligned = set(misaligned_pairs(summary, max_unmatched_share))
    return sorted(p["pair"] for p in summary if p["changed"] == 0 and p["pair"] not in misaligned)


def sharing(calibration: list[str], test: list[str], by_pair: dict) -> dict:
    """How many calibration pairs share a scene, or a scan, with the given test pairs (a different scan pair is not
    a leak, but it is reported)."""
    scenes = {by_pair[p]["scene"] for p in test}
    scans = {by_pair[p][k] for p in test for k in ("scan_a", "scan_b")}
    return {"test_pairs": len(test),
            "share_scene": sorted(p for p in calibration if by_pair[p]["scene"] in scenes),
            "share_scan": sorted(p for p in calibration if {by_pair[p]["scan_a"], by_pair[p]["scan_b"]} & scans)}


def check_pairs(cfg: dict, root: Path) -> dict:
    """Stop unless the config's calibration list is the rule's list and holds no test pair; report what is shared."""
    summary, _, rows = _stage1(cfg, root)
    listed = sorted(cfg["calibration"]["pairs"])
    rule = expected_pairs(summary, cfg["data"]["misaligned"]["max_unmatched_share"])
    if listed != rule:
        raise SystemExit(f"calibration pairs in the config differ from the rule's: {sorted(set(listed) ^ set(rule))}")
    test = [e["pair"] for e, _ in pair_jobs(cfg, root)]
    if set(listed) & set(test):
        raise SystemExit(f"calibration pairs that are test pairs: {sorted(set(listed) & set(test))}")
    if any(r["changed"] for p in listed for r in rows.get(p, [])):
        raise SystemExit("a calibration pair has a changed part")
    by_pair = {p["pair"]: p for p in summary}
    misaligned = set(cfg["data"]["misaligned"]["pairs"])
    return {"pairs": len(listed), "scenes": len({by_pair[p]["scene"] for p in listed}),
            "pairs_with_scored_parts": sum(any(not r["ambiguous"] for r in rows.get(p, [])) for p in listed),
            "all_test_pairs": sharing(listed, test, by_pair),
            "main_test_pairs": sharing(listed, [p for p in test if p not in misaligned], by_pair)}


def calibration_jobs(cfg: dict, root: Path) -> list[tuple[dict, list[dict]]]:
    """(scan-pair entry, its part-pair rows) for the calibration pairs with at least one part to measure."""
    _, entries, rows = _stage1(cfg, root)
    return [(entries[p], rows[p]) for p in sorted(cfg["calibration"]["pairs"])
            if any(not r["ambiguous"] for r in rows.get(p, []))]


def pair_record(entry: dict, rows: list[dict], cfg: dict, root: Path) -> dict:
    """V, O, A, Ob (and the recoloured area R, the scan-b area B; reported only) of every measured part of one
    calibration pair, at every tolerance of the grid."""
    pair, truth = load_ms_pair(entry, rows, cfg, root)
    units = [u for u in pair.units if u.uid in truth.scored]
    if any(u.gt != UNCHANGED for u in units):
        raise SystemExit(f"{entry['pair']}: a measured part is not unchanged")
    grid = []
    for t in cfg["calibration"]["tolerance_grid_m"]:
        res = prepare(pair, with_tolerance(cfg, t))
        va = res.voxel_area
        parts = []
        for u in units:
            own_b = res.obs_uid == u.uid
            s = res.stats[u.uid]
            parts.append({"uid": u.uid, "name": u.name, "joint_type": u.joint_type, "V": s.vanished,
                          "O": s.observed, "R": s.recoloured, "A": va * float(np.sum(own_b & res.appeared)),
                          "Ob": va * float(np.sum(own_b & res.obs.informative)), "B": va * float(np.sum(own_b))})
        grid.append({"tol_abs_m": t, "units": parts})
    return _plain({"pair": entry["pair"], "frames": pair.meta["frames"], "grid": grid})


def vanished_crosses(u: dict, area: float, fraction: float) -> bool:
    return u["V"] >= area and u["V"] >= fraction * u["O"]


def appeared_crosses(u: dict, area: float) -> bool:
    return u["A"] >= area


def crosses(u: dict, area: float, fraction: float) -> bool:
    return vanished_crosses(u, area, fraction) or appeared_crosses(u, area)


def checked(u: dict, area: float) -> bool:
    return u["O"] >= area or u["Ob"] >= area


def share_row(units: list[dict], area: float, fraction: float) -> dict:
    """Checked parts, how many cross and why, and the share that does not cross (overall and per joint type)."""
    seen = [u for u in units if checked(u, area)]
    over = [u for u in seen if crosses(u, area, fraction)]
    row = {"parts": len(units), "checked": len(seen), "crossing": len(over),
           "vanished_side": sum(vanished_crosses(u, area, fraction) for u in seen),
           "appeared_side": sum(appeared_crosses(u, area) for u in seen),
           "share": None if not seen else 1.0 - len(over) / len(seen)}
    for joint in ("revolute", "prismatic"):
        mine = [u for u in seen if u["joint_type"] == joint]
        row[f"share_{joint}"] = None if not mine else 1.0 - sum(crosses(u, area, fraction) for u in mine) / len(mine)
    return row


def choose(records: list[dict], cfg: dict) -> dict:
    """The rule (module docstring): every (t, f) in order, tolerance first; the first one that meets `pass_share`."""
    c, area = cfg["calibration"], cfg["noise_line"]["area_m2"]
    grid, fractions = c["tolerance_grid_m"], c["fraction_grid"]
    if list(grid) != sorted(grid) or list(fractions) != sorted(fractions):
        raise SystemExit("the calibration grids must be in ascending order")
    table = []
    for k, t in enumerate(grid):
        units = [u for r in records for u in r["grid"][k]["units"]]
        table += [{"tol_abs_m": t, "fraction": f, **share_row(units, area, f)} for f in fractions]
    ok = [row for row in table if row["share"] is not None and row["share"] >= c["pass_share"]]
    best = ok[0] if ok else None
    return {"table": table, "found": best is not None, "tol_abs_m": best["tol_abs_m"] if best else None,
            "fraction": best["fraction"] if best else None}


def per_pair(records: list[dict], cfg: dict, tol: float, fraction: float) -> list[dict]:
    k = list(cfg["calibration"]["tolerance_grid_m"]).index(tol)
    area = cfg["noise_line"]["area_m2"]
    return [{"pair": r["pair"], **share_row(r["grid"][k]["units"], area, fraction)} for r in records]


def summarise(records: list[dict], cfg: dict, pairs: dict) -> dict:
    """The rule's choice with its whole table, the counts, and per pair the crossings at the choice (or, when nothing
    was found, at the largest tolerance and fraction)."""
    choice = choose(records, cfg)
    c = cfg["calibration"]
    tol = choice["tol_abs_m"] if choice["found"] else c["tolerance_grid_m"][-1]
    fraction = choice["fraction"] if choice["found"] else c["fraction_grid"][-1]
    every = [u for r in records for u in r["grid"][0]["units"]]
    return _plain({"pairs": pairs, "measured_pairs": len(records),
                   "parts": {"all": len(every), "revolute": sum(u["joint_type"] == "revolute" for u in every),
                             "prismatic": sum(u["joint_type"] == "prismatic" for u in every)},
                   "choice": choice,
                   "per_pair_at": {"tol_abs_m": tol, "fraction": fraction},
                   "per_pair": per_pair(records, cfg, tol, fraction) if records else []})


def config_state(summary: dict, cfg: dict) -> str:
    """'unset' (the config does not hold the values yet), 'matches' or 'differs'."""
    if not is_calibrated(cfg):
        return "unset"
    choice = summary["choice"]
    if not choice["found"]:
        return "differs"
    same = (math.isclose(cfg["evidence"]["tol_abs_m"], choice["tol_abs_m"]) and
            math.isclose(cfg["noise_line"]["fraction"], choice["fraction"]))
    return "matches" if same else "differs"


def require_calibration(cfg: dict, root: Path) -> dict:
    """Stop unless the calibration ran and the config holds exactly what it chose (no test pair runs otherwise)."""
    path = calibration_folder(cfg, root) / "calibration.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the calibrate stage first")
    summary = _read(path)
    state = config_state(summary, cfg)
    if state != "matches":
        raise SystemExit(f"the config's tolerance and noise line ({state}) are not the calibration's choice "
                         f"{summary['choice']['tol_abs_m']}, {summary['choice']['fraction']}")
    return summary
