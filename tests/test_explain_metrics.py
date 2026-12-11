"""Scoring of the stage-2a experiment (AFFO-30): predicted class per unit, readings, state error, deletions, G1."""

import math

import numpy as np

from affordance3d.explain import metrics as M
from affordance3d.explain.residual import MODIFIED, MOVED, PART_STATE, REMOVED, UNCHANGED, UNOBSERVED

CFG = {"g1": {"method": "ladder", "compared_to": "triad", "reading": "generous", "attribution_margin_points": 15,
              "revolute_median_deg": 10, "prismatic_median_cm": 3},
       "methods": ["ladder", "triad"], "bootstrap": {"resamples": 200, "seed": 1}}


def test_final_prediction_memory_side_first():
    assert M.final_prediction(PART_STATE, "added") == PART_STATE
    assert M.final_prediction(REMOVED, "added") == "removal"          # "gone here, new there" is a deletion
    assert M.final_prediction(MODIFIED, None) == MODIFIED
    assert M.final_prediction(UNCHANGED, "added") == "addition"       # a drawer that came out, seen as new
    assert M.final_prediction(None, "added") == "addition"            # a truly added object
    assert M.final_prediction(UNOBSERVED, None) == UNCHANGED
    assert M.final_prediction(None, MOVED) == MOVED


def test_readings():
    assert M.as_class(MODIFIED, "part", "strict") == MODIFIED
    assert M.as_class(MODIFIED, "part", "generous") == PART_STATE
    assert M.as_class(MODIFIED, "object", "generous") == MOVED
    assert M.as_class(MOVED, "part", "generous") == PART_STATE
    assert M.as_class(MOVED, "part", "strict") == MOVED
    assert M.as_class(PART_STATE, "object", "generous") == PART_STATE  # never rescued


def _unit(gt, pred_generous, kind="part", m=None, delta=None, gt_delta=None, joint="revolute", strict=None):
    return {"uid": 0, "kind": kind, "joint_type": joint, "gt": gt, "gt_delta": gt_delta, "m": m, "delta": delta,
            "generous": pred_generous, "strict": strict or pred_generous}


def test_attribution_counts_and_rates():
    units = [_unit(PART_STATE, PART_STATE), _unit(PART_STATE, "removal"), _unit(UNCHANGED, UNCHANGED),
             _unit(MOVED, MOVED, kind="object"), _unit("addition", UNCHANGED, kind="object")]
    a = M.attribution(units, "generous")
    assert a["changed_parts"] == 0.5
    assert a["changed"] == 0.5
    assert a["all"] == 0.6
    assert a["confusion"][PART_STATE]["removal"] == 1
    assert a["recall"]["addition"] == 0.0 and a["recall"][UNCHANGED] == 1.0


def test_state_error_readings():
    right = _unit(PART_STATE, PART_STATE, m=PART_STATE, delta=0.52, gt_delta=0.50)
    assert math.isclose(M.state_error(right, True), np.rad2deg(0.02))
    left_alone = _unit(PART_STATE, UNCHANGED, m=UNCHANGED, gt_delta=-0.6)
    assert math.isclose(M.state_error(left_alone, True), np.rad2deg(0.6))
    assert M.state_error(left_alone, False) is None
    deleted = _unit(PART_STATE, "removal", m=REMOVED, gt_delta=0.6)
    assert M.state_error(deleted, True) == float("inf")
    drawer = _unit(PART_STATE, PART_STATE, m=PART_STATE, delta=0.21, gt_delta=0.20, joint="prismatic")
    assert math.isclose(M.state_error(drawer, True), 1.0)


def test_deletions_count_only_memory_units():
    units = [_unit(PART_STATE, "removal", m=REMOVED), _unit(UNCHANGED, UNCHANGED, m=UNCHANGED),
             _unit(UNCHANGED, UNCHANGED, m=UNCHANGED), _unit(UNCHANGED, UNCHANGED, m=UNCHANGED),
             _unit(MOVED, "removal", kind="object", m=REMOVED), _unit("addition", "addition", kind="object")]
    d = M.deletions(units)
    assert d["parts"] == 0.25 and d["changed_parts"] == 1.0 and d["unchanged_parts"] == 0.0
    assert d["present_objects"] == 1.0


def _pairs(ladder_right: int, triad_right: int, n: int = 10):
    pairs = []
    for k in range(n):
        def units(right, k=k):
            return [_unit(PART_STATE, PART_STATE if k < right else "removal", m=PART_STATE if k < right else REMOVED,
                          delta=0.5 if k < right else None, gt_delta=0.5)]
        pairs.append({"methods": {"ladder": {"units": units(ladder_right), "added": []},
                                  "triad": {"units": units(triad_right), "added": [{"area": 0.1, "truth": -1}]}}})
    return pairs


def test_g1_passes_and_fails_on_the_written_lines():
    summary = M.summarise(_pairs(9, 2), CFG)
    assert summary["g1"]["pass"] and math.isclose(summary["g1"]["margin_points"], 70.0)
    assert summary["g1"]["bootstrap"]["low"] <= 70.0 <= summary["g1"]["bootstrap"]["high"]
    summary = M.summarise(_pairs(4, 3), CFG)  # margin 10 points, and most changed parts deleted
    assert not summary["g1"]["checks"]["attribution_margin"]
    assert not summary["g1"]["checks"]["revolute_median"]
    assert not summary["g1"]["pass"]


def test_spurious_additions():
    pairs = _pairs(9, 2)
    assert M.spurious(pairs, "triad") == {"reported": 10, "spurious": 10, "per_pair": 1.0}
