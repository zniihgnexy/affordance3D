"""Static figures (matplotlib) for the Chinese draft of the week-5 notebook, used in the group meeting of 14 Dec 2026.

Every function returns one figure: a single row of small panels (a), (b), (c) ... The caption sits in the notebook's
markdown, under the figure. Labels inside the figures are short English, so translating the draft later only touches
the markdown.

    concept_figure     what is stored: full reconstruction vs the affordance memory, and a revisit (schematic)
    landscape_figure   the three layers of action-level understanding, and where nearby works get their evidence
    pipeline_figure    the pipeline in one row, with the contributions C1 to C3
    example_figure     pair 85 seen from above: memory, revisit, explanation (stage 2a run, RoboCasa)
    robocasa_figure    G1 on RoboCasa (stage 2a, AFFO-30)
    multiscan_figure   G1 on MultiScan rescans (stage 2b, AFFO-74)

The data figures read the run folders (summary.json, pairs/*.json). Only the per-part state errors are recomputed,
with the run's own metric (affordance3d.explain.metrics.state_error), so their medians match summary.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are shown as PNG by the notebook (report.pipeline_flowchart also selects Agg)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Rectangle

from affordance3d.explain.metrics import state_error

INK, GREY, FAINT = "#222222", "#9a9a9a", "#e6e3dc"
OURS, RIVAL, SCENEDIFF, LATEST, UPPER = "#c8553d", "#4f81b0", "#6aa36f", "#8c8c8c", "#d9b44a"
DOOR, DRAWER, OBJECT = "#e8743b", "#2f6db5", "#8d5bb5"
BEFORE, AFTER, TRUTH, WRONG = "#2f6db5", "#f28e2b", "#2ca25f", "#d62728"
SIM, REAL = "#b9b4aa", OURS
PANEL_W, PANEL_H = 3.9, 3.3  # inches per small panel

METHODS = (("ladder", "ladder (ours)", OURS), ("scenediff", "SceneDiff rule", SCENEDIFF),
           ("triad", "three-way (GEMS-style)", RIVAL), ("latest", "latest frame wins", LATEST))
STAGE2A, STAGE2B = "runs/stage2/ladder_gt_v1", "runs/stage2/ladder_gt_multiscan_v1"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "figure.dpi": 100, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def _row(n: int, width: float = PANEL_W, height: float = PANEL_H, ratios: list[float] | None = None):
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), gridspec_kw={"width_ratios": ratios} if ratios else None)
    fig.subplots_adjust(wspace=0.35)
    return fig, np.atleast_1d(axes)


def _blank(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


# ---------------------------------------------------------------- section 1: the research question (schematics)

def _kitchen(ax, alpha: float = 1.0) -> None:
    """Outline of a schematic kitchen seen from above: walls, a counter along the back wall, a table."""
    ax.add_patch(Rectangle((0, 0), 6, 4, fill=False, ec=GREY, lw=1.2, alpha=alpha))
    ax.add_patch(Rectangle((0.2, 3.1), 5.6, 0.7, fc=FAINT, ec=GREY, lw=0.8, alpha=alpha))
    ax.add_patch(Rectangle((2.2, 0.9), 1.8, 1.0, fc=FAINT, ec=GREY, lw=0.8, alpha=alpha))
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(-0.3, 4.3)
    ax.set_aspect("equal")
    _blank(ax)


def _door(ax, x: float, theta_deg: float, colour: str = DOOR) -> None:
    """A cabinet door on the counter front, hinged at x, opened by theta (0 = closed)."""
    t = np.radians(-theta_deg)
    ax.plot([x, x + 0.7 * np.cos(t)], [3.1, 3.1 + 0.7 * np.sin(t)], color=colour, lw=3.5, solid_capstyle="butt")
    ax.add_patch(Arc((x, 3.1), 1.4, 1.4, theta1=-90, theta2=0, color=colour, ls=":", lw=1.2))
    ax.plot([x], [3.1], "o", color=colour, ms=5, mec="white")


def _drawer(ax, x: float, out: float, colour: str = DRAWER) -> None:
    ax.add_patch(Rectangle((x, 3.1 - out), 0.8, 0.12, fc=colour, ec=colour))


def concept_figure() -> plt.Figure:
    fig, (a, b, c) = _row(3, height=3.0)
    rng = np.random.default_rng(0)
    _kitchen(a, alpha=0.6)
    surfaces = [((0, 0), (6, 4), 2600), ((0.2, 3.1), (5.8, 3.8), 900), ((2.2, 0.9), (4.0, 1.9), 500)]
    for (x0, y0), (x1, y1), n in surfaces:
        a.scatter(rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), s=1.2, c=rng.uniform(0.35, 0.8, n), cmap="Greys",
                  vmin=0, vmax=1, lw=0)
    a.set_title("(a) Full reconstruction")
    a.text(3, -0.25, "every surface, at every visit", ha="center", va="top", color=INK, fontsize=8.5)

    _kitchen(b, alpha=0.35)
    _door(b, 0.6, 0)
    _drawer(b, 2.4, 0)
    b.annotate("", xy=(2.8, 2.45), xytext=(2.8, 3.0), arrowprops=dict(arrowstyle="->", color=DRAWER, lw=1.6))
    _door(b, 4.4, 0)
    b.plot([3.1, 4.9], [1.4, 3.5], "D", color=OBJECT, ms=6, mec="white")
    b.text(0.25, 1.95, "hinge axis\nrange, θ", color=DOOR, fontsize=8, ha="left")
    b.text(2.95, 2.55, "slide axis\nrange, θ", color=DRAWER, fontsize=8, ha="left")
    b.text(3.25, 1.25, "object: rigid, 6-DoF", color=OBJECT, fontsize=8)
    b.set_title("(b) Affordance memory")
    b.text(3, -0.25, "only what can move, and how", ha="center", va="top", color=INK, fontsize=8.5)

    _kitchen(c, alpha=0.35)
    _door(c, 0.6, 0)
    _drawer(c, 2.4, 0.45)
    _drawer(c, 2.4, 0, colour="none")
    c.add_patch(Rectangle((2.4, 3.1), 0.8, 0.12, fill=False, ec=DRAWER, ls="--", lw=1))
    _door(c, 4.4, 0)
    c.plot([3.1], [1.4], "D", color=OBJECT, ms=6, mec="white")
    c.plot([4.9], [3.5], "D", mfc="none", mec=OBJECT, ms=6, ls="none")
    c.annotate("", xy=(3.25, 1.55), xytext=(4.8, 3.4), arrowprops=dict(arrowstyle="->", color=OBJECT, lw=1.2, ls="--"))
    c.text(0.15, 0.75, "✗  drawer gone + new box", color=GREY, fontsize=8)
    c.text(0.15, 0.25, "✓  drawer slid on its rail", color=DRAWER, fontsize=8.5, fontweight="bold")
    c.set_title("(c) Revisit: explain by the joint")
    c.text(3, -0.25, "a change = a new θ, not loss + gain", ha="center", va="top", color=INK, fontsize=8.5)
    return fig


LAYERS = (  # (layer, works that already do it, how crowded)
    ("1  Which part to act on", "UniFunc3D 44.0 · AffordMem 41.7 · Fun3DU 33.3\n(SceneFun3D AP25; ours 24.9)", "crowded"),
    ("2  How it moves (joint type, axis)", "PhysGraph: joint type 96%, axis 6.3 cm\nAffordBot · Segment-Snap", "mostly taken"),
    ("3  Its state now; what moved between visits", "GEMS: object level only\nPandora: part level, needs a visible hand",
     "open: our layer"),
)

POSITIONS = (  # (work, x: where the evidence comes from, y: what a change is) -- qualitative, from our reading notes
    ("SceneDiff", 0.10, 0.12), ("GEMS", 0.26, 0.20), ("VSCD", 0.15, 0.30),
    ("Pandora", 0.50, 0.66), ("MoMa-SG", 0.56, 0.82),
    ("MessyMem", 0.86, 0.48), ("Ditto in\nthe House", 0.80, 0.86), ("PhysVLMM", 0.92, 0.95),
)


def landscape_figure() -> plt.Figure:
    fig, (a, b) = _row(2, width=5.6, height=3.4)
    _blank(a)
    a.set_xlim(0, 10)
    a.set_ylim(0, 3.75)
    for k, (layer, works, state) in enumerate(LAYERS):
        y = 0.1 + 1.22 * k
        mine = state.startswith("open")
        a.add_patch(FancyBboxPatch((0.1, y), 9.8, 1.1, boxstyle="round,pad=0.02,rounding_size=0.08",
                                   fc="#fbe3dc" if mine else "#efefef", ec=OURS if mine else GREY,
                                   lw=1.8 if mine else 0.8))
        a.text(0.3, y + 0.92, layer.replace("\n    ", " "), va="center", fontsize=9, fontweight="bold",
               color=OURS if mine else INK)
        a.text(0.55, y + 0.4, works, va="center", fontsize=7.8, color=INK)
        a.text(9.75, y + 0.22, state, va="center", ha="right", fontsize=7.5, color=OURS if mine else GREY,
               style="italic")
    a.set_title("(a) Three layers of action-level understanding")

    b.set_xlim(0, 1.05)
    b.set_ylim(0, 1.08)
    b.add_patch(Rectangle((0, 0.6), 0.33, 0.48, fc="#fbe3dc", ec="none"))
    for name, x, y in POSITIONS:
        b.plot(x, y, "o", color=GREY, ms=6)
        b.text(x + 0.02, y, name, fontsize=7.8, va="center", color=INK)
    b.plot(0.12, 0.93, "*", color=OURS, ms=16, mec="white")
    b.text(0.15, 0.93, "ours", fontsize=9.5, fontweight="bold", color=OURS, va="center")
    b.set_xticks([0.1, 0.5, 0.9], ["passive revisits\n(process unseen)", "watch a\nhuman act", "robot's own\ninteraction"])
    b.set_yticks([0.15, 0.5, 0.9], ["object:\nadd / remove / move", "part open/closed\n(a word)", "part state θ\n(a number)"])
    b.tick_params(length=0, labelsize=7.8)
    b.set_xlabel("where the evidence of a change comes from", fontsize=8.5)
    b.set_title("(b) Nearest works (qualitative)")
    return fig


def _box(ax, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = GREY, bold: bool = False,
         size: float = 8.2) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec,
                                lw=1.6 if ec != GREY else 0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal")


def _arrow(ax, p: tuple, q: tuple) -> None:
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=INK, lw=1.1))


def pipeline_figure() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13.5, 2.5))
    _blank(ax)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 2.5)
    y, h = 1.15, 1.0
    _box(ax, 0.0, y, 1.7, h, "Visit 1 video\nRGB-D + pose", "#f4f4f4")
    _box(ax, 2.1, y, 2.4, h, "Affordance memory\nparts: axis, range, θ\nobjects: 6-DoF", "#fbe3dc", OURS, True)
    _box(ax, 5.0, y, 3.2, h, "Explanation ladder\nL1 part moved on its joint\n→ L2 object moved\n→ L3 added / removed",
         "#fbe3dc", OURS, True, size=7.8)
    _box(ax, 5.75, 0.05, 1.7, 0.75, "Visit 2 video", "#f4f4f4")
    _box(ax, 8.7, y, 1.9, h, "Updated memory\nnew θ per part", "#f4f4f4")
    _box(ax, 11.1, y, 2.35, h, "Action readout\nwhere to touch,\nwhich way, how far", "#fbe3dc", OURS, True)
    for p, q in (((1.7, 1.65), (2.1, 1.65)), ((4.5, 1.65), (5.0, 1.65)), ((6.6, 0.8), (6.6, 1.15)),
                 ((8.2, 1.65), (8.7, 1.65)), ((10.6, 1.65), (11.1, 1.65))):
        _arrow(ax, p, q)
    for x, label in ((3.3, "C1 representation"), (6.6, "C2 inference (main)"), (12.27, "C3 readout + evaluation")):
        ax.text(x, 2.3, label, ha="center", fontsize=8.5, color=OURS, fontweight="bold")
    ax.text(12.27, 0.85, "→ AR guidance / robot", ha="center", fontsize=8, color=GREY)
    ax.text(5.0, 0.42, "simplest first\n(penalty per DoF)", ha="right", fontsize=7.5, color=GREY, va="center")
    return fig


# ---------------------------------------------------------------- section 2: one example (pair 85, from above)

def _top(ax, xyz: np.ndarray, colour, size: float = 1.0, alpha: float = 1.0, **kw) -> None:
    if len(xyz):
        ax.scatter(xyz[:, 0], xyz[:, 1], s=size, c=colour, alpha=alpha, lw=0, **kw)


def _frame(ax, box: tuple) -> None:
    (x0, y0), (x1, y1) = box
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_anchor("N")  # top-aligned with its neighbours whatever its aspect
    _blank(ax)


LABEL_OFFSETS = ((0.25, 0.3), (-0.65, 0.3), (0.3, -0.55), (-0.65, -0.55))  # label k sits here from its anchor (m)


def _unit_clouds(view, W3, unit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(before, truth, after) points of one unit: memory, visit-2 truth, memory moved by the ladder's decision."""
    from affordance3d.explain import scene as S
    from affordance3d.explain.evidence import apply
    from affordance3d.explain.ladder import subtree

    pair, dec = view.pair, view.decisions.get(unit.uid, {})
    uids = subtree(unit, pair.units) if unit.kind == S.PART else {unit.uid}
    before = W3.unit_points(pair.memory, view.mem_uid, uids)
    truth = W3.unit_points(pair.observed, view.obs_uid, uids)
    T = np.asarray(dec["T"], float) if dec.get("T") is not None else None
    after = apply(T, before) if T is not None and len(before) else np.zeros((0, 3))
    return before, truth, after


def _three_colour(ax, before: np.ndarray, truth: np.ndarray, after: np.ndarray, size: float) -> None:
    _top(ax, truth, TRUTH, size=size, alpha=0.7)
    _top(ax, before, BEFORE, size=size)
    _top(ax, after, AFTER, size=size)


def example_figure(view, W3) -> tuple[plt.Figure, list[str]]:
    """(figure, the label of every numbered unit). W3 is report.week5_scene3d (its loader, helpers and wording).
    (a) memory, (b) visit 2, (c) every explanation at room scale, (d) the drawer (the first part-state change) close up."""
    from affordance3d.explain import scene as S

    pair = view.pair
    units, texts = W3.focus(view), W3.explanations(view)
    clouds = [_unit_clouds(view, W3, u) for u in units]
    fig, (a, b, c, d) = _row(4, width=3.5, height=3.8)
    m_xyz, m_rgb = W3.context(pair.memory, 0.04, 35000)
    o_xyz, o_rgb = W3.context(pair.observed, 0.04, 35000)
    lo, hi = np.minimum(m_xyz.min(0), o_xyz.min(0)), np.maximum(m_xyz.max(0), o_xyz.max(0))
    room = ((lo[0] - 0.3, lo[1] - 0.3), (hi[0] + 0.3, hi[1] + 0.3))

    _top(a, m_xyz, m_rgb / 255, size=0.8)
    for u in pair.units:
        p = pair.memory.xyz[view.mem_uid == u.uid]
        if len(p) < 20:
            continue
        if u.kind == S.PART:
            _top(a, p[W3.thin(p, 0.03, 2000)], DOOR if u.joint_type == "revolute" else DRAWER, size=1.6)
        else:
            c0 = p.mean(0)
            a.plot(c0[0], c0[1], "D", color=OBJECT, ms=3.5, mec="white", mew=0.5)
    _top(b, o_xyz, o_rgb / 255, size=0.8)
    _top(c, o_xyz, GREY, size=0.6, alpha=0.2)
    for k, (before, truth, after) in enumerate(clouds, start=1):
        where = truth if len(truth) else before  # where the change shows at visit 2 (or where the unit was)
        if len(where):
            w0 = where.mean(0)
            b.add_patch(plt.Circle((w0[0], w0[1]), 0.4, fill=False, ec=INK, lw=1.3))
            b.text(w0[0] + 0.45, w0[1] + 0.3, str(k), color=INK, fontsize=9, fontweight="bold")
        rec = view.ladder[units[k - 1].uid]
        ok = rec["generous"] == rec["gt"]
        _three_colour(c, before, truth, after, size=2.0)
        if len(before) and len(after):
            p0, p1 = before.mean(0), after.mean(0)
            if np.linalg.norm(p1[:2] - p0[:2]) > 0.05:
                c.annotate("", xy=p1[:2], xytext=p0[:2], arrowprops=dict(arrowstyle="->", lw=1.3,
                                                                       color=INK if ok else WRONG))
        anchor = (after if len(after) else before if len(before) else truth).mean(0)
        dx, dy = LABEL_OFFSETS[(k - 1) % len(LABEL_OFFSETS)]
        c.text(anchor[0] + dx, anchor[1] + dy, f"{k} {'✓' if ok else '✗'}", fontsize=9, fontweight="bold",
               color=INK if ok else WRONG, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
    for ax, title in ((a, "(a) Visit 1: the memory"), (b, "(b) Visit 2: what the camera saw"),
                      (c, "(c) The ladder's explanations")):
        _frame(ax, room)
        ax.set_title(title)

    first = next(k for k, u in enumerate(units) if u.kind == S.PART and view.ladder[u.uid].get("via") == "L1")
    before, truth, after = clouds[first]
    pts = np.concatenate([x for x in (before, truth, after) if len(x)])
    centre, half = (pts[:, :2].min(0) + pts[:, :2].max(0)) / 2, (pts[:, :2].max(0) - pts[:, :2].min(0)).max() / 2 + 0.25
    box = (tuple(centre - half), tuple(centre + half))
    keep = np.all((o_xyz[:, :2] >= box[0]) & (o_xyz[:, :2] <= box[1]), axis=1)
    _top(d, o_xyz[keep], GREY, size=2, alpha=0.25)
    _three_colour(d, before, truth, after, size=5)
    p0, p1 = before.mean(0), after.mean(0)
    d.annotate("", xy=p1[:2], xytext=p0[:2], arrowprops=dict(arrowstyle="->", lw=1.6, color=INK))
    _frame(d, box)
    d.set_title(f"(d) Unit {first + 1} close up")

    handles = [plt.Line2D([], [], ls="none", marker="o", ms=5, color=col, label=lab) for col, lab in
               ((DOOR, "door"), (DRAWER, "drawer"))] + \
              [plt.Line2D([], [], ls="none", marker="D", ms=5, color=OBJECT, label="object")]
    a.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=7.5, frameon=False)
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=5, color=col, label=lab) for col, lab in
               ((BEFORE, "memory (visit 1)"), (AFTER, "memory moved by the explanation"), (TRUTH, "visit 2 (truth)"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.72, -0.06), ncol=3, fontsize=7.5, frameon=False)
    return fig, texts


# ---------------------------------------------------------------- sections 3 and 4: G1 results

@dataclass(frozen=True)
class Result:
    summary: dict   # the reading with the G1 block (stage 2a: the whole file; stage 2b: its "main" version)
    units: list     # (method, unit record) of every scored unit of the pairs in that reading
    g1_rule: dict   # the pre-registered G1 lines


def load_result(root: Path, run: str) -> Result:
    folder = root / run
    summary = json.loads((folder / "summary.json").read_text())
    rule = json.loads((folder / "resolved_config.json").read_text())["config"]["g1"]
    main = summary.get("main", summary)
    units = []
    for f in sorted((folder / "pairs").glob("*.json")):
        rec = json.loads(f.read_text())
        if rec.get("misaligned"):  # stage 2b: left out of the main version by the pre-registered rule
            continue
        scored = set(rec["scored"]) if "scored" in rec else None  # stage 2b: only matched, unambiguous parts
        for method, body in rec["methods"].items():
            units += [(method, u) for u in body["units"] if u.get("kind") == "part"
                      and u["gt"] in ("unchanged", "part_state") and (scored is None or u["uid"] in scored)]
    return Result(main, units, rule)


def state_errors(result: Result, method: str, joint: str) -> np.ndarray:
    """Per changed part of one joint type: the error of the memory after the update (inf when deleted)."""
    return np.array([state_error(u, primary=True) for m, u in result.units
                     if m == method and u["gt"] == "part_state" and u["joint_type"] == joint], float)


def _attribution(ax, results: list[tuple[str, Result, str]], rule: dict) -> None:
    names = [n for _, n, _ in METHODS] + ["upper bound*"]
    keys = [k for k, _, _ in METHODS] + ["oracle"]
    y = np.arange(len(keys))[::-1]
    h = 0.8 / len(results)
    for j, (label, res, colour) in enumerate(results):
        vals = [100 * res.summary[k]["attribution"]["generous"]["changed_parts"] for k in keys]
        cols = [colour] * len(keys) if len(results) > 1 else [c for _, _, c in METHODS] + [UPPER]
        off = (j - (len(results) - 1) / 2) * h
        ax.barh(y - off, vals, height=h * 0.92, color=cols, label=label if len(results) > 1 else None)
        for yy, v in zip(y - off, vals):
            ax.text(v + 1.5, yy, f"{v:.1f}" if v % 1 else f"{v:.0f}", va="center", fontsize=7.5)
    last = results[-1][1]
    line = 100 * last.summary["triad"]["attribution"]["generous"]["changed_parts"] + rule["attribution_margin_points"]
    ax.axvline(line, color=INK, ls="--", lw=0.9)
    ax.text(line + 1.5, -0.62, f"G1 line: three-way + {rule['attribution_margin_points']}", fontsize=7, va="bottom")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 118)
    ax.set_xlabel("changed parts explained correctly (%)")
    if len(results) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=7.5, frameon=False)


def _ecdf(ax, result: Result, joint: str, limit: float, unit: str, upper: float) -> None:
    for method, label, colour, ls in (("ladder", "ladder (ours)", OURS, "-"), ("oracle", "upper bound*", UPPER, ":")):
        err = np.sort(state_errors(result, method, joint))
        shown = np.clip(err, 1e-2, upper)
        ax.step(shown, np.arange(1, len(err) + 1) / len(err) * 100, where="post", color=colour, ls=ls, lw=1.8,
                label=label)
    base = np.sort([abs(u["gt_delta"]) * (180 / np.pi if joint == "revolute" else 100) for m, u in result.units
                    if m == "ladder" and u["gt"] == "part_state" and u["joint_type"] == joint])
    ax.step(np.clip(base, 1e-2, upper), np.arange(1, len(base) + 1) / len(base) * 100, where="post", color=GREY,
            lw=1.2, label="memory not updated")
    ax.axvline(limit, color=INK, ls="--", lw=0.9)
    ax.axhline(50, color=FAINT, lw=0.8, zorder=0)
    ax.text(limit * 1.08, 4, f"G1: median ≤ {limit:g} {unit}", fontsize=7, rotation=90, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.1, upper * 1.05)
    ax.set_ylim(0, 102)
    ax.set_xlabel(f"state error ({unit}, log; right edge = deleted)")
    ax.set_ylabel("% of changed parts")
    ax.legend(loc="upper left", fontsize=7, frameon=False)


def robocasa_figure(result: Result) -> plt.Figure:
    fig, (a, b, c) = _row(3)
    _attribution(a, [("RoboCasa", result, OURS)], result.g1_rule)
    a.set_title("(a) Attribution")
    _ecdf(b, result, "revolute", result.g1_rule["revolute_median_deg"], "°", 200)
    b.set_title(f"(b) Doors ({len(state_errors(result, 'ladder', 'revolute'))})")
    _ecdf(c, result, "prismatic", result.g1_rule["prismatic_median_cm"], "cm", 80)
    c.set_title(f"(c) Drawers ({len(state_errors(result, 'ladder', 'prismatic'))})")
    return fig


UNCHANGED_OUTCOMES = (("unchanged", "left unchanged ✓", "#5b9e6b"), ("part_state", "false joint change", OURS),
                      ("addition", "kept + reported as new", "#e3b448"), ("removal", "deleted", "#7a7a7a"))


def unchanged_counts(result: Result, method: str) -> dict:
    return dict(result.summary[method]["attribution"]["generous"]["confusion"]["unchanged"])


def multiscan_figure(sim: Result, real: Result) -> plt.Figure:
    fig, (a, b, c, d) = _row(4, width=3.7)
    _attribution(a, [("RoboCasa (sim)", sim, SIM), ("MultiScan (real)", real, REAL)], real.g1_rule)
    a.set_title("(a) Attribution: sim vs real")
    _ecdf(b, real, "revolute", real.g1_rule["revolute_median_deg"], "°", 200)
    b.set_title(f"(b) Doors ({len(state_errors(real, 'ladder', 'revolute'))})")
    _ecdf(c, real, "prismatic", real.g1_rule["prismatic_median_cm"], "cm", 80)
    c.set_title(f"(c) Drawers ({len(state_errors(real, 'ladder', 'prismatic'))})")
    rows = (("ladder", "ladder"), ("oracle", "upper bound*"), ("latest", "latest frame"))
    for i, (key, _) in enumerate(rows):
        counts = unchanged_counts(real, key)
        total, left = sum(counts.values()), 0.0
        for cls, label, colour in UNCHANGED_OUTCOMES:
            share = 100 * counts.get(cls, 0) / total
            d.barh(len(rows) - 1 - i, share, left=left, color=colour, height=0.6, label=label if i == 0 else None)
            if share >= 8:
                d.text(left + share / 2, len(rows) - 1 - i, f"{share:.0f}", ha="center", va="center", fontsize=7.5,
                       color="white")
            left += share
    d.set_yticks(range(len(rows)), [n for _, n in rows][::-1])
    d.set_xlim(0, 100)
    d.set_xlabel(f"unchanged parts ({sum(unchanged_counts(real, 'ladder').values())}), %")
    d.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=7, frameon=False)
    d.set_title("(d) Parts that did NOT change")
    return fig
