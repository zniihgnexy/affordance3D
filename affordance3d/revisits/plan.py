"""The change plan of every pair, fixed by the seed before any scene is built, and the joint-value helpers.

Counts are exact. round(p_unchanged * pairs) pairs keep everything; every other pair gets k changes (k drawn uniformly
from `per_pair`), and the categories of all those changes follow the configured weights exactly (largest remainder),
shuffled with the seed. When a scene cannot carry a pair's planned changes (too few doors, drawers or objects), the
generator builds another scene for that pair, so the realised counts equal the planned ones.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

CATEGORIES = ("articulation", "rigid_move", "addition", "removal")
REVOLUTE, PRISMATIC = "revolute", "prismatic"
UNITS = {REVOLUTE: "rad", PRISMATIC: "m"}
PLAN_STREAM = 0x51A7  # seeds the pair plan; pair-level streams use [seed, index, attempt]
MAX_DRAWS = 200


class Infeasible(Exception):
    """This scene cannot carry the pair's planned changes; the generator tries another scene."""


@dataclass(frozen=True)
class PairPlan:
    index: int
    categories: tuple[str, ...]  # empty for an unchanged pair


@dataclass(frozen=True)
class Part:
    """A fixture joint as the plan sees it."""

    name: str
    joint_type: str  # REVOLUTE or PRISMATIC
    lo: float
    hi: float
    eligible: bool  # a door or drawer the plan may move; knobs, buttons and racks are recorded but never moved


@dataclass(frozen=True)
class Change:
    category: str
    target: str  # joint name for an articulation, object name otherwise
    before: float | None = None  # theta in the first visit (articulation only)
    after: float | None = None  # theta in the second visit (articulation only)


@dataclass(frozen=True)
class PairDraw:
    """Everything about a pair that does not need the simulator; a rigid move's destination is sampled later."""

    changes: tuple[Change, ...]
    thetas: tuple[dict[str, float], dict[str, float]]  # every part's theta in each visit
    absent: tuple[frozenset[str], frozenset[str]]  # objects missing from each visit
    static_open: tuple[str, ...] = field(default=())  # unchanged parts left ajar in both visits


def pair_rng(seed: int, index: int, attempt: int) -> np.random.Generator:
    """The random stream of one attempt at one pair; independent of how pairs are spread over workers."""
    return np.random.default_rng(np.random.SeedSequence([seed, index, attempt]))


def largest_remainder(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Integer counts summing to `total` in the proportions of `weights`."""
    names = list(weights)
    w = np.array([weights[name] for name in names], dtype=float)
    if total < 0 or (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"bad total {total} or weights {weights}")
    raw = total * w / w.sum()
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts), kind="stable")[: total - counts.sum()]:
        counts[i] += 1
    return dict(zip(names, counts.tolist()))


def allocate_pairs(n_pairs: int, p_unchanged: float, per_pair: tuple[int, int], weights: dict[str, float],
                   seed: int) -> list[PairPlan]:
    """The planned categories of every pair (see the module docstring)."""
    unknown = set(weights) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown change categories {sorted(unknown)}")
    rng = np.random.default_rng(np.random.SeedSequence([seed, PLAN_STREAM]))
    n_unchanged = round(p_unchanged * n_pairs)
    sizes = rng.integers(per_pair[0], per_pair[1] + 1, size=n_pairs - n_unchanged)
    counts = largest_remainder(int(sizes.sum()), weights)
    pool = [name for name in weights for _ in range(counts[name])]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    changed, start = [], 0
    for size in sizes:
        changed.append(tuple(sorted(pool[start:start + size], key=CATEGORIES.index)))
        start += size
    categories = [()] * n_unchanged + changed
    order = rng.permutation(n_pairs)
    return [PairPlan(i, categories[order[i]]) for i in range(n_pairs)]


def closed_theta(lo: float, hi: float) -> float:
    """The closed value of a joint: 0 when inside its range (RoboCasa's doors and drawers), else the nearer end."""
    if lo <= 0.0 <= hi:
        return 0.0
    return lo if abs(lo) <= abs(hi) else hi


def open_side(lo: float, hi: float) -> tuple[float, float]:
    """(sign, span) of the opening direction: the side of the closed value that has more range."""
    closed = closed_theta(lo, hi)
    up, down = hi - closed, closed - lo
    return (1.0, up) if up >= down else (-1.0, down)


def theta_at(fraction: float, lo: float, hi: float) -> float:
    """The joint value that is `fraction` of the way from closed (0) to fully open (1)."""
    sign, span = open_side(lo, hi)
    return closed_theta(lo, hi) + sign * fraction * span


def open_fraction(theta: float, lo: float, hi: float) -> float:
    """0 when closed, 1 when fully open; inverse of `theta_at`."""
    sign, span = open_side(lo, hi)
    return 0.0 if span <= 0 else float(sign * (theta - closed_theta(lo, hi)) / span)


def eligible_joint(name: str, include: list[str], exclude: list[str]) -> bool:
    """Doors and drawers by joint name: one `include` pattern matches and no `exclude` pattern does."""
    low = name.lower()
    return any(re.search(p, low) for p in include) and not any(re.search(p, low) for p in exclude)


def draw_articulation(rng: np.random.Generator, part: Part, min_delta: float, open_range: tuple[float, float],
                      p_closed_end: float) -> tuple[float, float]:
    """(theta before, theta after) with |difference| >= min_delta; one end is closed with probability p_closed_end,
    and opening and closing are equally likely."""
    _, span = open_side(part.lo, part.hi)
    for _ in range(MAX_DRAWS):
        a = 0.0 if rng.random() < p_closed_end else rng.uniform(*open_range)
        b = rng.uniform(*open_range)
        if abs(a - b) * span >= min_delta:
            if rng.random() < 0.5:
                a, b = b, a
            return theta_at(a, part.lo, part.hi), theta_at(b, part.lo, part.hi)
    raise Infeasible(f"{part.name}: range {span:.3f} too small for a change of {min_delta}")


def _movable(part: Part, min_delta: dict[str, float]) -> bool:
    return part.eligible and open_side(part.lo, part.hi)[1] >= 1.5 * min_delta[part.joint_type]


def draw_pair(rng: np.random.Generator, categories: tuple[str, ...], parts: list[Part], objects: list[str],
              cfg: dict) -> PairDraw:
    """Targets and joint values of one pair. `cfg` is the config's `changes` section."""
    min_delta = {REVOLUTE: cfg["min_delta"]["revolute_rad"], PRISMATIC: cfg["min_delta"]["prismatic_m"]}
    open_range = tuple(cfg["open_fraction"])
    movable = [p for p in parts if _movable(p, min_delta)]
    n_art = categories.count("articulation")
    object_categories = [c for c in categories if c != "articulation"]
    if n_art > len(movable):
        raise Infeasible(f"{n_art} articulations planned, {len(movable)} doors and drawers can move")
    if len(objects) - len(object_categories) < cfg["min_unchanged_objects"]:
        raise Infeasible(f"{len(object_categories)} object changes planned, {len(objects)} objects in the scene")
    art_parts = [movable[i] for i in rng.choice(len(movable), size=n_art, replace=False)]
    obj_targets = [objects[i] for i in rng.choice(len(objects), size=len(object_categories), replace=False)]

    thetas = ({p.name: closed_theta(p.lo, p.hi) for p in parts}, {p.name: closed_theta(p.lo, p.hi) for p in parts})
    static_open = []
    targeted = {p.name for p in art_parts}
    for part in movable:
        if part.name not in targeted and rng.random() < cfg["p_static_open_part"]:
            theta = theta_at(rng.uniform(*open_range), part.lo, part.hi)
            thetas[0][part.name] = thetas[1][part.name] = theta
            static_open.append(part.name)
    changes = []
    for part in art_parts:
        before, after = draw_articulation(rng, part, min_delta[part.joint_type], open_range, cfg["p_closed_end"])
        thetas[0][part.name], thetas[1][part.name] = before, after
        changes.append(Change("articulation", part.name, before, after))
    absent0, absent1 = set(), set()
    for category, name in zip(object_categories, obj_targets):
        changes.append(Change(category, name))
        if category == "addition":
            absent0.add(name)
        elif category == "removal":
            absent1.add(name)
    return PairDraw(tuple(changes), thetas, (frozenset(absent0), frozenset(absent1)), tuple(static_open))
