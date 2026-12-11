import io
import json
import math
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from affordance3d.multiscan import hub
from affordance3d.multiscan.annotations import Joint
from affordance3d.multiscan.state_audit import agreement, field_checks, measured_delta
from affordance3d.multiscan.stats import histogram

DOOR = Joint(scan="scene_00001_00", part_id=1, index=0, label="door.1", joint_type="rotation", origin=(0.0, 0.0, 0.0),
             axis=(0.0, 0.0, 1.0), state=0.0, range_min=0.0, range_max=1.6, is_closed=True, parent_label=None,
             object_label=None)


def _door_points(angle: float) -> np.ndarray:
    """A door panel 0.6 m wide hinged on the z axis, turned by `angle` (right-hand rule about +z)."""
    x, z = np.meshgrid(np.linspace(0.02, 0.6, 12), np.linspace(0.0, 0.8, 9))
    panel = np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])
    c, s = math.cos(angle), math.sin(angle)
    return panel @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


def test_field_checks_recognise_absolute_states_and_count_violations() -> None:
    opened = replace(DOOR, part_id=2, state=1.2, is_closed=False)
    relative = replace(DOOR, part_id=3, state=1.0, range_min=-1.0, range_max=0.6, is_closed=False)
    wrong_flag = replace(DOOR, part_id=4, state=0.05, is_closed=False)

    checks = field_checks([DOOR, opened, relative, wrong_flag], closed_threshold=0.1)["rotation"]

    assert checks["joints"] == 4 and checks["open"] == 3 and checks["closed"] == 1
    assert checks["range_min_is_zero"]["pass"] == 3
    assert (checks["open_parts_have_range_min_zero"]["of"], checks["open_parts_have_range_min_zero"]["pass"]) == (3, 2)
    assert checks["closed_flag_is_state_below_threshold"]["pass"] == 3
    assert checks["closed_parts_have_state_zero"]["pass"] == 1
    assert checks["range_max_readable"]["p50"] == pytest.approx(math.degrees(1.6))


def test_measured_delta_recovers_the_turn_of_a_door_with_its_sign() -> None:
    measured = measured_delta(DOOR, _door_points(0.0), _door_points(1.1), min_radius_m=0.05)
    back = measured_delta(DOOR, _door_points(1.1), _door_points(0.3), min_radius_m=0.05)

    assert measured["measured"] == pytest.approx(1.1) and back["measured"] == pytest.approx(-0.8)
    assert agreement("rotation", 1.0, measured["measured"], {"rotation_deg": 10.0, "translation_m": 0.03})["within"]
    assert not agreement("rotation", 0.5, measured["measured"], {"rotation_deg": 10.0, "translation_m": 0.03})["within"]


def test_measured_delta_of_a_drawer_and_the_cases_it_cannot_measure() -> None:
    drawer = replace(DOOR, joint_type="translation", axis=(0.0, 1.0, 0.0))
    box = np.random.default_rng(0).uniform(-0.2, 0.2, (200, 3))

    slid = measured_delta(drawer, box, box + [0.0, 0.25, 0.0], min_radius_m=0.05)
    knob = measured_delta(DOOR, box * 0.01, box * 0.01, min_radius_m=0.05)

    assert slid["measured"] == pytest.approx(0.25)
    assert knob["measured"] is None and measured_delta(DOOR, box[:0], box, 0.05)["measured"] is None


def test_histogram_bins_magnitudes_with_an_open_last_bin() -> None:
    bins = histogram([-12.0, 15.0, 31.0, 200.0, 5.0], [10, 20, 30])

    assert [b["count"] for b in bins] == [2, 0, 2] and bins[-1]["to"] is None


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_fetch_scan_extracts_only_the_wanted_files_and_logs_the_bytes(tmp_path: Path) -> None:
    scan = "scene_00003_01"
    data = _zip({f"{scan}/{scan}.annotations.json": b'{"scanId": "x"}', f"{scan}/{scan}.align.json": b"{}",
                 f"{scan}/{scan}.json": b"{}", f"{scan}/{scan}.mp4": np.random.default_rng(0).bytes(1_000_000),
                 f"{scan}/{scan}.jsonl": b"{}\n" * 100})
    calls = []

    def fetch(first: int, last: int) -> bytes:
        calls.append((first, last))
        return data[first:last + 1]

    record = hub.fetch_scan(fetch, len(data), scan, [".json"], tmp_path, small_read=4096)
    added = hub.append_ledger(tmp_path / "ledger.jsonl", "fetch", [record])

    assert sorted(p.name for p in (tmp_path / scan).iterdir()) == [f"{scan}.align.json", f"{scan}.annotations.json",
                                                                   f"{scan}.json"]
    assert record["written"] == 3 and len(record["members"]) == 5 and record["fetched_bytes"] < len(data) // 4
    assert added == record["fetched_bytes"] == hub.ledger_total(tmp_path / "ledger.jsonl")["per_stage_bytes"]["fetch"]
    assert json.loads((tmp_path / scan / f"{scan}.annotations.json").read_text()) == {"scanId": "x"}


def test_scan_ids_in_text_keeps_order_and_drops_repeats() -> None:
    assert hub.scan_ids_in_text("scene_00001_00\nscene_00000_01 scene_00001_00\n") == ["scene_00001_00",
                                                                                       "scene_00000_01"]
