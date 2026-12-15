"""Stage 2c (AFFO-77): the cross-scan calibration rule, the order it enforces, the unchanged-parts line, the v1 column
and the trace of deleted changed parts."""

import json

import numpy as np
import pytest

from affordance3d.explain import multiscan_calibration as C
from affordance3d.explain import multiscan_report as MR
from affordance3d.explain import multiscan_stages as S
from affordance3d.explain import multiscan_trace as T
from affordance3d.explain.tables import state_table

AREA = 0.002


def _cfg(tol=None, fraction=None, calibration=True) -> dict:
    cfg = {"name": "v2", "outputs": "runs", "evidence": {"tol_abs_m": tol, "tol_rel": 0.01},
           "noise_line": {"area_m2": AREA, "fraction": fraction},
           "data": {"stage1_dir": "s1", "pairs": "changed", "misaligned": {"max_unmatched_share": 0.4, "pairs": []}}}
    if calibration:
        cfg["calibration"] = {"replaces": "v1", "pass_share": 0.95, "tolerance_grid_m": [0.02, 0.04, 0.06],
                              "fraction_grid": [0.2, 0.5], "pairs": []}
    return cfg


def _part(V=0.0, O=0.1, A=0.0, Ob=0.1, joint="revolute") -> dict:
    return {"V": V, "O": O, "A": A, "Ob": Ob, "R": 0.0, "B": Ob, "joint_type": joint}


def _records(per_tolerance: list[list[dict]]) -> list[dict]:
    """One calibration pair whose parts at grid tolerance k are per_tolerance[k]."""
    return [{"pair": "p", "grid": [{"tol_abs_m": t, "units": units}
                                   for t, units in zip([0.02, 0.04, 0.06], per_tolerance)]}]


def test_crossing_vanished_side_needs_area_and_share_appeared_side_only_area() -> None:
    assert C.crosses(_part(V=0.003, O=0.01), AREA, 0.2)            # 30% of what scan b could check
    assert not C.crosses(_part(V=0.003, O=0.1), AREA, 0.2)         # 3%: under the share
    assert not C.crosses(_part(V=0.001, O=0.002), AREA, 0.2)       # 50%, but under 20 cm^2
    assert C.crosses(_part(A=0.002, Ob=1.0), AREA, 0.5)            # appeared: any share once at the area


def test_parts_neither_scan_could_check_are_left_out() -> None:
    row = C.share_row([_part(O=0.001, Ob=0.001), _part(V=0.05, O=0.1)], AREA, 0.2)

    assert row["parts"] == 2 and row["checked"] == 1 and row["crossing"] == 1 and row["share"] == 0.0


def test_choose_takes_the_smallest_tolerance_then_the_smallest_fraction() -> None:
    quiet = [_part() for _ in range(19)]
    vanishing = _part(V=0.03, O=0.1)                                # 30%: crosses at f=0.2, not at f=0.5
    records = _records([quiet + [vanishing, _part(A=0.01), _part(A=0.01)],  # t=2 cm: 90.9% at best (f=0.5)
                        quiet + [vanishing, _part()],               # t=4 cm: one of 21 crosses at f=0.2 (95.2%)
                        quiet + [_part(), _part()]])

    choice = C.choose(records, _cfg())

    assert choice["found"] and choice["tol_abs_m"] == 0.04 and choice["fraction"] == 0.2
    assert [(r["tol_abs_m"], r["fraction"]) for r in choice["table"]][:3] == [(0.02, 0.2), (0.02, 0.5), (0.04, 0.2)]


def test_choose_raises_the_fraction_only_at_the_smallest_tolerance_that_allows_it() -> None:
    quiet = [_part() for _ in range(9)]
    records = _records([quiet + [_part(V=0.03, O=0.1)]] * 3)        # 1 of 10 crosses at f=0.2, none at f=0.5

    choice = C.choose(records, _cfg())

    assert (choice["tol_abs_m"], choice["fraction"]) == (0.02, 0.5)


def test_a_fraction_cannot_hide_appeared_points() -> None:
    records = _records([[_part(A=0.01)] * 2] * 3)

    choice = C.choose(records, _cfg())

    assert not choice["found"] and choice["tol_abs_m"] is None and choice["fraction"] is None


def test_choose_needs_ascending_grids() -> None:
    cfg = _cfg()
    cfg["calibration"]["fraction_grid"] = [0.5, 0.2]

    with pytest.raises(SystemExit):
        C.choose(_records([[_part()]] * 3), cfg)


def test_the_calibration_view_does_not_change_when_the_values_are_written() -> None:
    before, after = C.calibration_view(_cfg()), C.calibration_view(_cfg(tol=0.06, fraction=0.2))

    assert before == after and before["name"] == "v2_calibration"
    assert before["evidence"]["tol_abs_m"] is None and before["noise_line"] == {"area_m2": AREA, "fraction": None}


def test_config_state_unset_matches_differs() -> None:
    summary = {"choice": {"found": True, "tol_abs_m": 0.06, "fraction": 0.2}}

    assert C.config_state(summary, _cfg()) == "unset"
    assert C.config_state(summary, _cfg(0.06, 0.2)) == "matches"
    assert C.config_state(summary, _cfg(0.05, 0.2)) == "differs"
    assert C.config_state({"choice": {"found": False}}, _cfg(0.06, 0.2)) == "differs"


def _stage1(tmp_path, calibration_pairs: list[str]) -> dict:
    """Four scan pairs: changed (test), unchanged with parts, unchanged without parts, unchanged misaligned."""
    folder = tmp_path / "s1"
    folder.mkdir()
    summary = [{"pair": "a_00__a_01", "scene": "a", "scan_a": "a_00", "scan_b": "a_01", "changed": 1},
               {"pair": "a_01__a_02", "scene": "a", "scan_a": "a_01", "scan_b": "a_02", "changed": 0},
               {"pair": "b_00__b_01", "scene": "b", "scan_a": "b_00", "scan_b": "b_01", "changed": 0},
               {"pair": "c_00__c_01", "scene": "c", "scan_a": "c_00", "scan_b": "c_01", "changed": 0,
                "unmatched_a": 3, "unmatched_b": 3}]
    for p in summary:
        p.setdefault("unmatched_a", 0)
        p.setdefault("unmatched_b", 0)
        p.update(joints_a=4, joints_b=4)
    rows = [{"scan_a": "a_00", "scan_b": "a_01", "changed": True, "ambiguous": False},
            {"scan_a": "a_01", "scan_b": "a_02", "changed": False, "ambiguous": False}]
    (folder / "pair_summary.json").write_text(json.dumps(summary))
    (folder / "scan_pairs.json").write_text(json.dumps([{k: p[k] for k in ("pair", "scan_a", "scan_b")}
                                                        for p in summary]))
    (folder / "part_matches.json").write_text(json.dumps(rows))
    cfg = _cfg()
    cfg["calibration"]["pairs"] = calibration_pairs
    return cfg


def test_check_pairs_takes_the_rule_list_and_reports_what_it_shares_with_the_test(tmp_path) -> None:
    cfg = _stage1(tmp_path, ["a_01__a_02", "b_00__b_01"])           # c is misaligned (75% unmatched)

    out = C.check_pairs(cfg, tmp_path)

    assert out["pairs"] == 2 and out["pairs_with_scored_parts"] == 1
    assert out["all_test_pairs"]["share_scene"] == ["a_01__a_02"] == out["all_test_pairs"]["share_scan"]
    assert [e["pair"] for e, _ in C.calibration_jobs(cfg, tmp_path)] == ["a_01__a_02"]


@pytest.mark.parametrize("listed", [["a_01__a_02"], ["a_01__a_02", "b_00__b_01", "c_00__c_01"],
                                    ["a_00__a_01", "a_01__a_02", "b_00__b_01"]])
def test_check_pairs_stops_on_any_other_list(tmp_path, listed) -> None:
    cfg = _stage1(tmp_path, listed)

    with pytest.raises(SystemExit):
        C.check_pairs(cfg, tmp_path)


def test_stages_and_their_folders_keep_the_order() -> None:
    v1 = _cfg(0.02, 0.2, calibration=False)

    assert S.stages_for(v1) == ("fetch", "noise", "run", "aggregate", "figures")
    assert S.stages_for(_cfg()) == S.STAGES
    assert S.config_for(_cfg(), "calibrate")["name"] == "v2_calibration"
    with pytest.raises(SystemExit):
        S.config_for(_cfg(), "run")                                 # not calibrated yet: nothing else runs
    with pytest.raises(SystemExit):
        S.config_for(v1, "calibrate")
    assert S.config_for(_cfg(0.06, 0.2), "run")["name"] == "v2"


def test_require_calibration_stops_without_a_matching_choice(tmp_path) -> None:
    cfg = _cfg(0.06, 0.2)
    with pytest.raises(SystemExit):
        C.require_calibration(cfg, tmp_path)                        # never ran
    folder = C.calibration_folder(cfg, tmp_path)
    folder.mkdir(parents=True)
    (folder / "calibration.json").write_text(json.dumps({"choice": {"found": True, "tol_abs_m": 0.05,
                                                                    "fraction": 0.2}}))
    with pytest.raises(SystemExit):
        C.require_calibration(cfg, tmp_path)
    (folder / "calibration.json").write_text(json.dumps({"choice": {"found": True, "tol_abs_m": 0.06,
                                                                    "fraction": 0.2}}))
    assert C.require_calibration(cfg, tmp_path)["choice"]["tol_abs_m"] == 0.06


def _summary(unchanged: float, changed: float = 0.7) -> dict:
    return {"ladder": {"attribution": {"generous": {"changed_parts": changed, "recall": {"unchanged": unchanged}}},
                       "deletions": {"parts": 0.1, "parts_deleted": 1, "parts_n": 10, "changed_parts": 0.2,
                                     "unchanged_parts": 0.05},
                       "state_error": {k: {"n": 0} for k in ("revolute_memory", "prismatic_memory",
                                                             "revolute_attributed", "prismatic_attributed",
                                                             "revolute_not_updated", "prismatic_not_updated")}}}


def test_unchanged_line_is_met_at_80_percent_and_not_below() -> None:
    cfg = {"unchanged_line": {"method": "ladder", "reading": "generous", "min_share": 0.8}}

    assert MR.unchanged_verdict(_summary(0.8), cfg)["pass"]
    assert not MR.unchanged_verdict(_summary(0.799), cfg)["pass"]
    assert "NOT MET" in MR.unchanged_text(MR.unchanged_verdict(_summary(0.5), cfg), _summary(0.439))


def test_tables_get_a_v1_column_only_with_a_reference() -> None:
    s = _summary(0.9)
    with_ref = MR.deletion_table(s, ["ladder"], _summary(0.4)).splitlines()
    without = MR.deletion_table(s, ["ladder"]).splitlines()

    assert with_ref[0].count("|") == without[0].count("|") + 1 and "v1" in with_ref[0]
    assert all(line.count("|") == with_ref[0].count("|") for line in with_ref)
    table = state_table(s, ["ladder"], _summary(0.4)).splitlines()
    assert all(line.count("|") == table[0].count("|") for line in table)


def test_trace_annotation_threshold_is_the_changed_threshold() -> None:
    assert T.annotation_disagrees("revolute", 1.0, 1.0 + np.deg2rad(10.5))
    assert not T.annotation_disagrees("revolute", 1.0, 1.0 + np.deg2rad(9.5))
    assert T.annotation_disagrees("prismatic", 0.20, 0.16) and not T.annotation_disagrees("prismatic", 0.20, 0.18)
    assert T.annotation_disagrees("prismatic", 0.20, None)


def test_trace_takes_the_first_cause_that_applies() -> None:
    assert T.classify(True, 0.0, 0.0, AREA, False, False) == ("annotation", None)
    assert T.classify(False, 0.001, 0.001, AREA, True, True) == ("visibility", "not seen")
    assert T.classify(False, 0.001, 0.05, AREA, True, True) == ("visibility", "not told apart")
    assert T.classify(False, 0.01, 0.05, AREA, True, True) == ("search", None)
    assert T.classify(False, 0.01, 0.05, AREA, False, True) == ("tolerance", None)
    assert T.classify(False, 0.01, 0.05, AREA, False, False) == ("true state rejected", None)


def test_deleted_changed_parts_are_taken_from_the_main_version_only() -> None:
    units = [{"uid": 0, "gt": "part_state", "m": "removed"}, {"uid": 1, "gt": "part_state", "m": "part_state"},
             {"uid": 2, "gt": "unchanged", "m": "removed"}, {"uid": 3, "gt": "part_state", "m": "removed"}]
    record = {"scored": [0, 1, 2], "misaligned": False, "methods": {"ladder": {"units": units}}}

    out = T.deleted_changed({"p": record, "q": {**record, "misaligned": True}})

    assert out == {"p": [0]}                                        # uid 3 has no truth; q is misaligned
