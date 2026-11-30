"""Stage 1a spot-check figure: which frame shows a pair's changes, and which frames a change's close-up uses."""

import numpy as np

from affordance3d.revisits.figure import best_frame, closeup_frames


def pixels(columns_v0, columns_v1):
    """instance_pixels arrays (frames x instances) from per-instance columns; instance 0 is the background."""
    v0, v1 = np.array(columns_v0).T, np.array(columns_v1).T
    return [np.hstack([np.zeros((len(v0), 1), int), v0]), np.hstack([np.zeros((len(v1), 1), int), v1])]


def test_best_frame_prefers_showing_every_change_over_area():
    meta = {"changes": [{"instance": 1}, {"instance": 2}], "visits": [{"frames": 3}, {"frames": 3}]}
    counts = pixels([[0, 300, 9000], [0, 200, 0]], [[0, 300, 9000], [0, 200, 0]])
    assert best_frame(meta, counts, 150) == 1


def test_best_frame_of_an_unchanged_pair_is_the_middle():
    assert best_frame({"changes": [], "visits": [{"frames": 120}, {"frames": 120}]}, [], 150) == 60


def test_closeup_frames_follow_the_category():
    counts = pixels([[5, 50, 0, 0]], [[0, 0, 40, 7]])
    assert closeup_frames({"category": "rigid_move", "instance": 1}, counts) == [1, 2]
    assert closeup_frames({"category": "removal", "instance": 1}, counts) == [1, 1]
    assert closeup_frames({"category": "addition", "instance": 1}, counts) == [2, 2]
    both = pixels([[10, 80, 30, 0]], [[60, 5, 30, 0]])
    assert closeup_frames({"category": "articulation", "instance": 1}, both) == [2, 2]
