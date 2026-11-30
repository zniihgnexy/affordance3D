"""Stage 1a change plan: exact category counts, joint-value units and signs, targets and visit states."""

import numpy as np
import pytest

from affordance3d.revisits import plan as P

WEIGHTS = {"articulation": 0.4, "rigid_move": 0.2, "addition": 0.2, "removal": 0.2}
CHANGES = {"min_delta": {"revolute_rad": 0.35, "prismatic_m": 0.08}, "open_fraction": [0.3, 1.0],
           "p_closed_end": 0.7, "p_static_open_part": 0.0, "min_unchanged_objects": 2}
DOOR_RIGHT = P.Part("cab_rightdoorhinge", P.REVOLUTE, 0.0, 1.57, True)
DOOR_LEFT = P.Part("cab_leftdoorhinge", P.REVOLUTE, -1.57, 0.0, True)
DRAWER = P.Part("stack_1_slidejoint", P.PRISMATIC, -0.6, 0.0, True)
KNOB = P.Part("stove_knob_joint", P.REVOLUTE, 0.0, 3.14, False)


def test_allocation_has_exact_counts_and_is_seeded():
    plans = P.allocate_pairs(200, 0.15, (1, 3), WEIGHTS, seed=3)
    counts = {c: sum(p.categories.count(c) for p in plans) for c in P.CATEGORIES}
    total = sum(counts.values())
    assert len(plans) == 200 and [p.index for p in plans] == list(range(200))
    assert sum(1 for p in plans if not p.categories) == 30
    assert all(1 <= len(p.categories) <= 3 for p in plans if p.categories)
    assert counts == P.largest_remainder(total, WEIGHTS)
    assert plans == P.allocate_pairs(200, 0.15, (1, 3), WEIGHTS, seed=3)
    assert plans != P.allocate_pairs(200, 0.15, (1, 3), WEIGHTS, seed=4)


def test_largest_remainder_sums_and_rejects_bad_weights():
    assert P.largest_remainder(7, {"a": 1, "b": 1}) == {"a": 4, "b": 3}
    assert sum(P.largest_remainder(341, WEIGHTS).values()) == 341
    with pytest.raises(ValueError):
        P.largest_remainder(5, {"a": 0.0})


def test_unknown_category_is_refused():
    with pytest.raises(ValueError):
        P.allocate_pairs(10, 0.1, (1, 2), {"teleport": 1.0}, seed=0)


@pytest.mark.parametrize("part, sign", [(DOOR_RIGHT, 1.0), (DOOR_LEFT, -1.0), (DRAWER, -1.0)])
def test_theta_opens_towards_the_side_with_range(part, sign):
    assert P.closed_theta(part.lo, part.hi) == 0.0
    assert P.open_side(part.lo, part.hi) == (sign, pytest.approx(abs(part.hi - part.lo)))
    theta = P.theta_at(0.5, part.lo, part.hi)
    assert np.sign(theta) == sign and part.lo <= theta <= part.hi
    assert P.open_fraction(theta, part.lo, part.hi) == pytest.approx(0.5)
    assert P.theta_at(1.0, part.lo, part.hi) in (part.lo, part.hi)


def test_closed_value_outside_zero_is_nearest_end():
    assert P.closed_theta(0.2, 1.0) == 0.2
    assert P.closed_theta(-1.0, -0.3) == -0.3
    assert P.open_side(0.2, 1.0) == (1.0, pytest.approx(0.8))


def test_eligible_joints_by_name():
    include, exclude = ["doorhinge", "door_joint", "slidejoint"], ["knob", "rack", "fridge_drawer"]
    assert P.eligible_joint("cab_1_main_group_leftdoorhinge", include, exclude)
    assert P.eligible_joint("stack_1_main_group_1_slidejoint", include, exclude)
    assert not P.eligible_joint("stove_1_main_group_knob_front_left_joint", include, exclude)
    assert not P.eligible_joint("fridge_right_group_fridge_drawer0_joint", include, exclude)


def test_articulation_respects_minimum_change_units_and_both_directions():
    rng = np.random.default_rng(0)
    opened = closed = 0
    for part, minimum in [(DOOR_RIGHT, 0.35), (DOOR_LEFT, 0.35), (DRAWER, 0.08)] * 40:
        before, after = P.draw_articulation(rng, part, minimum, (0.3, 1.0), 0.7)
        assert abs(after - before) >= minimum
        assert part.lo <= before <= part.hi and part.lo <= after <= part.hi
        f0, f1 = P.open_fraction(before, part.lo, part.hi), P.open_fraction(after, part.lo, part.hi)
        opened += f1 > f0
        closed += f1 < f0
    assert opened > 30 and closed > 30


def test_articulation_on_a_tiny_range_is_infeasible():
    with pytest.raises(P.Infeasible):
        P.draw_articulation(np.random.default_rng(0), P.Part("b", P.PRISMATIC, 0.0, 0.002, True), 0.08,
                            (0.3, 1.0), 0.7)


def test_pair_draw_sets_states_from_the_changes():
    objects = [f"obj_{i:02d}" for i in range(6)]
    categories = ("articulation", "rigid_move", "addition", "removal")
    draw = P.draw_pair(np.random.default_rng(1), categories, [DOOR_RIGHT, DRAWER, KNOB], objects, CHANGES)
    by_category = {c.category: c for c in draw.changes}
    art = by_category["articulation"]
    assert art.target in (DOOR_RIGHT.name, DRAWER.name)
    assert (draw.thetas[0][art.target], draw.thetas[1][art.target]) == (art.before, art.after)
    unchanged = [p for p in (DOOR_RIGHT, DRAWER, KNOB) if p.name != art.target]
    assert all(draw.thetas[0][p.name] == draw.thetas[1][p.name] == 0.0 for p in unchanged)
    assert draw.absent[0] == {by_category["addition"].target}
    assert draw.absent[1] == {by_category["removal"].target}
    targets = [c.target for c in draw.changes if c.category != "articulation"]
    assert len(set(targets)) == 3 and set(targets) <= set(objects)


def test_pair_draw_refuses_scenes_that_cannot_carry_the_plan():
    with pytest.raises(P.Infeasible):
        P.draw_pair(np.random.default_rng(0), ("articulation",), [KNOB], ["a", "b", "c"], CHANGES)
    with pytest.raises(P.Infeasible):
        P.draw_pair(np.random.default_rng(0), ("removal", "addition"), [DOOR_RIGHT], ["a", "b", "c"], CHANGES)


def test_static_open_parts_are_equal_in_both_visits():
    cfg = {**CHANGES, "p_static_open_part": 1.0}
    draw = P.draw_pair(np.random.default_rng(2), (), [DOOR_RIGHT, DOOR_LEFT, DRAWER], ["a", "b", "c"], cfg)
    assert not draw.changes and set(draw.static_open) == {DOOR_RIGHT.name, DOOR_LEFT.name, DRAWER.name}
    assert draw.thetas[0] == draw.thetas[1]
    assert all(P.open_fraction(draw.thetas[0][p.name], p.lo, p.hi) >= 0.3 for p in (DOOR_RIGHT, DOOR_LEFT, DRAWER))
