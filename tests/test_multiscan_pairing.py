import csv
import json
from pathlib import Path

import pytest

from affordance3d.multiscan import pairing as P
from affordance3d.multiscan.annotations import Joint
from affordance3d.multiscan.stages import write_table

RULE = {"same_category": True, "signed_axis": True, "gates": {"angle_deg": 15.0, "perp_m": 0.15, "along_m": 0.5},
        "scales": {"angle_deg": 5.0, "perp_m": 0.05, "along_m": 0.15}, "ambiguity_margin": 1.0}
CHANGED = {"primary": {"rotation_rad": 0.174533, "translation_m": 0.03},
           "secondary": {"rotation_rad": 0.35, "translation_m": 0.08}}


def joint(part: int, origin: tuple, axis: tuple = (0.0, 0.0, 1.0), label: str = "door.1", kind: str = "rotation",
          state: float = 0.0, scan: str = "scene_00010_00") -> Joint:
    return Joint(scan=scan, part_id=part, index=0, label=label, joint_type=kind, origin=origin, axis=axis,
                 state=state, range_min=0.0, range_max=1.57, is_closed=state < 0.1, parent_label="cabinet.1",
                 object_label="cabinet.1")


def test_scan_pairs_are_consecutive_scans_of_scenes_with_two_or_more() -> None:
    scans = ["scene_00002_00", "scene_00001_02", "scene_00001_00", "scene_00003_00", "scene_00001_01",
             "scene_00002_01", "scene_00001_10"]

    pairs = P.scan_pairs(scans)

    assert pairs == [("scene_00001_00", "scene_00001_01"), ("scene_00001_01", "scene_00001_02"),
                     ("scene_00001_02", "scene_00001_10"), ("scene_00002_00", "scene_00002_01")]


def test_geometry_splits_the_origin_offset_along_and_across_the_axis() -> None:
    g = P.joint_geometry(joint(1, (0.0, 0.0, 0.0)), joint(2, (0.03, 0.04, 0.4), axis=(0.0, 0.0, -1.0)))

    assert g["perp_m"] == pytest.approx(0.05) and g["along_m"] == pytest.approx(0.4)
    assert g["angle_deg"] == pytest.approx(180.0)
    unsigned = P.joint_geometry(joint(1, (0.0, 0.0, 0.0)), joint(2, (0.0, 0.0, 0.0), axis=(0.0, 0.0, -1.0)), False)
    assert unsigned["angle_deg"] == pytest.approx(0.0)


def test_doors_on_one_hinge_line_opening_apart_are_not_swapped() -> None:
    # two doors share a hinge line and open away from each other (opposite axes); door 2 is open in scan b
    scan_a = [joint(1, (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)), joint(6, (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))]
    scan_b = [joint(11, (0.01, 0.0, 1.0), (0.0, 0.0, 1.0), state=1.3), joint(12, (0.0, 0.01, 1.0), (0.0, 0.0, -1.0))]

    matches, unmatched = P.match_joints(scan_a, scan_b, RULE)

    assert {(scan_a[m["i"]].part_id, scan_b[m["j"]].part_id) for m in matches} == {(1, 12), (6, 11)}
    assert not unmatched and not any(m["ambiguous"] for m in matches)


def test_stacked_doors_on_one_line_are_told_apart_by_the_origin_offset() -> None:
    scan_a = [joint(1, (0.0, 0.0, 0.2)), joint(2, (0.0, 0.0, 1.1))]
    scan_b = [joint(7, (0.0, 0.02, 1.05)), joint(8, (0.02, 0.0, 0.3))]

    matches, _ = P.match_joints(scan_a, scan_b, RULE)

    assert {(scan_a[m["i"]].part_id, scan_b[m["j"]].part_id) for m in matches} == {(1, 8), (2, 7)}


def test_a_good_match_is_not_given_up_for_two_poor_ones() -> None:
    # a1 fits b1 almost exactly; a2 could only take b1; a1 could also take b2 at a cost near the gates
    scan_a = [joint(1, (0.0, 0.0, 0.0)), joint(2, (0.13, 0.0, 0.0))]
    scan_b = [joint(1, (0.0, 0.0, 0.0)), joint(2, (-0.14, 0.0, 0.45))]

    matches, unmatched = P.match_joints(scan_a, scan_b, RULE)

    assert [(m["i"], m["j"]) for m in matches] == [(0, 0)]
    assert {(u["side"], u["reason_code"]) for u in unmatched} == {("a", "taken"), ("b", "taken")}


def test_unmatched_parts_carry_the_reason() -> None:
    scan_a = [joint(1, (0.0, 0.0, 0.0)), joint(2, (5.0, 0.0, 0.0), label="lid.1"),
              joint(3, (9.0, 0.0, 0.0), kind="translation", label="drawer.1")]
    scan_b = [joint(4, (0.0, 0.0, 0.0), axis=(0.0, 0.0, -1.0)), joint(5, (5.6, 0.0, 0.0), label="lid.1")]

    matches, unmatched = P.match_joints(scan_a, scan_b, RULE)
    reasons = {(u["side"], u["k"]): u for u in unmatched}

    assert not matches
    assert reasons[("a", 0)]["reason_code"] == "gates" and "axis reversed" in reasons[("a", 0)]["reason"]
    assert reasons[("a", 1)]["reason_code"] == "gates" and "perp_m" in reasons[("a", 1)]["reason"]
    assert reasons[("a", 2)]["reason_code"] == "no_comparable" and reasons[("a", 2)]["nearest_part"] is None


def test_category_and_type_must_agree() -> None:
    matches, unmatched = P.match_joints([joint(1, (0, 0, 0), label="door.1")],
                                        [joint(2, (0, 0, 0), label="window.1")], RULE)

    assert not matches and unmatched[0]["reason_code"] == "no_comparable"


def test_close_rivals_make_a_match_ambiguous() -> None:
    scan_a = [joint(1, (0.0, 0.0, 0.0))]
    scan_b = [joint(2, (0.0, 0.0, 0.01)), joint(3, (0.0, 0.0, 0.08))]

    matches, unmatched = P.match_joints(scan_a, scan_b, RULE)

    assert matches[0]["j"] == 0 and matches[0]["ambiguous"]
    assert unmatched[0]["reason_code"] == "taken"


def test_match_row_records_change_in_units_and_flags() -> None:
    p = joint(1, (0.0, 0.0, 0.0), state=0.0)
    q = joint(9, (0.01, 0.0, 0.0), state=1.2, scan="scene_00010_01")
    match = {"angle_deg": 1.0, "perp_m": 0.01, "along_m": 0.0, "cost": 0.4, "second_cost": None, "ambiguous": False}

    row = P.match_row("scene_00010_00", "scene_00010_01", p, q, match, CHANGED)

    assert row["delta"] == pytest.approx(1.2) and row["delta_readable"] == pytest.approx(68.755, abs=1e-3)
    assert row["unit"] == "rad" and row["readable_unit"] == "deg" and row["frame"] == "scene_00010_00"
    assert row["changed"] and row["changed_secondary"] and row["closed_flip"]
    small = P.match_row("scene_00010_00", "scene_00010_01", joint(1, (0, 0, 0), kind="translation", label="drawer.1"),
                        joint(2, (0, 0, 0), kind="translation", label="drawer.1", state=0.05), match, CHANGED)
    assert small["changed"] and not small["changed_secondary"] and small["readable_unit"] == "cm"


ROW_KEYS = ["scene", "scan_a", "scan_b", "part_a", "art_a", "part_b", "art_b", "label_a", "label_b", "category",
            "joint_type", "unit", "frame", "axis_a", "origin_a", "axis_b", "origin_b", "state_a", "state_b", "delta"]


def test_part_table_format_json_and_csv(tmp_path: Path) -> None:
    match = {"angle_deg": 1.0, "perp_m": 0.01, "along_m": 0.0, "cost": 0.4, "second_cost": 2.0, "ambiguous": False}
    row = P.match_row("scene_00010_00", "scene_00010_01", joint(1, (1.0, 2.0, 3.0)), joint(9, (1.0, 2.0, 3.0)),
                      match, CHANGED)

    write_table([row], tmp_path, "part_matches")
    back = json.loads((tmp_path / "part_matches.json").read_text())
    with (tmp_path / "part_matches.csv").open() as stream:
        flat = list(csv.DictReader(stream))

    assert list(back[0])[:len(ROW_KEYS)] == ROW_KEYS and back[0]["origin_a"] == [1.0, 2.0, 3.0]
    assert flat[0]["origin_a_y"] == "2.0" and flat[0]["range_a_max"] == "1.57" and "axis_b_z" in flat[0]


def test_matcher_output_writes_as_plain_json(tmp_path: Path) -> None:
    # the matcher works on numpy arrays; its flags and costs must come out as plain Python values
    scan_a = [joint(1, (0.0, 0.0, 0.0)), joint(2, (4.0, 0.0, 0.0))]
    scan_b = [joint(3, (0.0, 0.0, 0.01), state=0.5), joint(4, (0.0, 0.0, 0.08))]

    matches, unmatched = P.match_joints(scan_a, scan_b, RULE)
    rows = [P.match_row("scene_00010_00", "scene_00010_01", scan_a[m["i"]], scan_b[m["j"]], m, CHANGED)
            for m in matches]
    lost = [P.unmatched_row("scene_00010_00", "scene_00010_01", (scan_a if u["side"] == "a" else scan_b)[u["k"]], u)
            for u in unmatched]
    write_table(rows, tmp_path, "part_matches")
    write_table(lost, tmp_path, "unmatched")

    back = json.loads((tmp_path / "part_matches.json").read_text())
    assert back[0]["ambiguous"] is True and back[0]["changed"] is True and isinstance(back[0]["second_cost"], float)
    assert {u["reason_code"] for u in json.loads((tmp_path / "unmatched.json").read_text())} == {"taken", "gates"}


def _rows(n_changed: int, n_steady: int) -> list[dict]:
    rows = []
    for k in range(n_changed + n_steady):
        scene = f"scene_{k % 12:05d}"
        rows.append({"scene": scene, "scan_a": f"{scene}_00", "scan_b": f"{scene}_01", "part_a": k, "part_b": k,
                     "changed": k < n_changed})
    return rows


def test_check_sample_is_seeded_stratified_outside_dev_scenes_and_one_per_pair() -> None:
    rows = _rows(40, 40)
    check = {"seed": 3, "changed": 4, "unchanged": 4, "one_per_pair": True}

    sample = P.check_sample(rows, check, ["scene_00000", "scene_00001"])

    assert sample == P.check_sample(rows, check, ["scene_00000", "scene_00001"])
    assert [r["row"] for r in sample] == list(range(1, 9))
    assert sum(r["changed"] for r in sample) == 4
    assert not {r["scene"] for r in sample} & {"scene_00000", "scene_00001"}
    assert len({(r["scan_a"], r["scan_b"]) for r in sample}) == 8


def test_check_verdict_counts_only_right_rows_and_checks_the_judged_parts() -> None:
    sample = [{"row": k, "scan_a": "s_00", "part_a": k, "scan_b": "s_01", "part_b": k} for k in range(1, 5)]
    judged = [{"row": k, "scan_a": "s_00", "part_a": k, "scan_b": "s_01", "part_b": k,
               "match": "right" if k < 4 else "unclear", "state": "consistent"} for k in range(1, 5)]

    verdict = P.check_verdict(sample, judged, 0.95)

    assert verdict["right"] == 3 and verdict["unclear"] == [4] and not verdict["passed"]
    judged[0]["part_b"] = 99
    with pytest.raises(ValueError, match="another part pair"):
        P.check_verdict(sample, judged, 0.95)
