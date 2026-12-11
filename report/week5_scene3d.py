"""Interactive 3D views for the week-5 notebook (7 to 13 December 2026), drawn from files that already exist.

    memory_figure   visit 1 of a stage-1a pair as the explanation ladder's memory holds it: points for context, and
                    every door and drawer as a state-parameterised part (hinge axis or slide direction, range, theta)
    revisit_figure  visit 2 of the same pair and how the ladder (stage 2a, config ladder_gt_v1) explained each change:
                    the unit's points before, the same points moved by the ladder's motion, and the real visit-2
                    points of that unit (truth, drawn only so the explanation can be checked by eye)

The pair is loaded with the ladder's own loader (affordance3d.explain.scene.load_pair: ground-truth camera poses, 1 cm
voxels); the decisions are read from runs/stage2/ladder_gt_v1/pairs/<pair>.json. Points are thinned for the browser,
so nothing drawn here is a new result.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from affordance3d.experiment import load_config
from affordance3d.explain import scene as S
from affordance3d.explain.evidence import apply, joint_motion
from affordance3d.explain.ladder import subtree

CONFIG = "configs/stage2/ladder_gt_v1.yaml"
RUN = "runs/stage2/ladder_gt_v1"
BG_VOXEL, BG_LIMIT = 0.04, 35000      # context points: one per 4 cm voxel, at most 35k per cloud
GREY_VOXEL, GREY_LIMIT = 0.06, 18000  # faded visit-2 context behind the explanation
UNIT_VOXEL, UNIT_LIMIT = 0.015, 5000  # points of one changed unit
PART_VOXEL = 0.025                    # points of every door and drawer in the memory view
MAX_Z = 2.3                           # drop points above this height (walls) so the room can be seen from above
COLOURS = {"revolute": "#e8743b", "prismatic": "#2f6db5", "revolute-axis": "#9c3a0e", "prismatic-axis": "#123b73", "object": "#8d5bb5", "before": "#2f6db5",
           "after": "#f28e2b", "truth": "#2ca25f", "wrong": "#d62728", "ink": "#222222", "grey": "#9a9a9a"}
SCENE_STYLE = dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="data", bgcolor="#fbfaf7")


@dataclass(frozen=True)
class View:
    pair: S.Pair
    ladder: dict        # uid -> the ladder's unit record (gt, generous, via, delta, ...)
    decisions: dict     # uid -> the ladder's decision (label, via, T)
    mem_uid: np.ndarray  # per memory point: uid of its unit, or -1
    obs_uid: np.ndarray  # per visit-2 point: uid of its unit, or -1 (truth, display only)


def load_view(root: Path, pair_name: str) -> View:
    cfg = load_config(root / CONFIG)
    pair = S.load_pair(root / cfg["data"]["pairs_dir"] / pair_name, cfg)
    rec = json.loads((root / RUN / "pairs" / f"{pair_name}.json").read_text())
    ladder = {u["uid"]: u for u in rec["methods"]["ladder"]["units"]}
    decisions = {int(k): v for k, v in rec["methods"]["ladder"]["decisions"].items()}
    return View(pair, ladder, decisions, S.unit_index(pair.memory.label, pair.unit_of_id),
                S.unit_index(pair.observed.label, pair.unit_of_id))


# ---------------------------------------------------------------- small helpers

def thin(xyz: np.ndarray, voxel: float, limit: int, seed: int = 0) -> np.ndarray:
    """Indices of one point per voxel, then at most `limit` of them (random, fixed seed)."""
    if len(xyz) == 0:
        return np.zeros(0, dtype=int)
    _, first = np.unique(S.voxel_keys(xyz, voxel), return_index=True)
    if len(first) > limit:
        first = np.random.default_rng(seed).choice(first, limit, replace=False)
    return np.sort(first)


def hexes(rgb: np.ndarray) -> list[str]:
    c = np.clip(np.rint(rgb), 0, 255).astype(int)
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in c]


def points(xyz: np.ndarray, colour, name: str, size: float = 2.0, opacity: float = 1.0, legend: bool = True,
           group: str | None = None) -> go.Scatter3d:
    xyz = np.asarray(xyz, np.float32)  # half the bytes in the notebook; millimetres are plenty for a view
    return go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name=name, showlegend=legend,
                        legendgroup=group or name, hoverinfo="skip",
                        marker=dict(size=size, color=colour, opacity=opacity, line=dict(width=0)))


def polyline(paths: list[np.ndarray], colour: str, name: str, width: float = 6, dash: str = "solid",
             hover: list[str] | None = None, legend: bool = True, group: str | None = None) -> go.Scatter3d:
    """Several 3D paths in one trace (separated by gaps); `hover` gives one text per path."""
    xyz, text = [], []
    for k, p in enumerate(paths):
        xyz.extend(p.tolist() + [[None, None, None]])
        text.extend([hover[k] if hover else ""] * len(p) + [""])
    a = np.array(xyz, dtype=object)
    return go.Scatter3d(x=a[:, 0], y=a[:, 1], z=a[:, 2], mode="lines", name=name, showlegend=legend,
                        legendgroup=group or name, line=dict(color=colour, width=width, dash=dash),
                        text=text, hoverinfo="text" if hover else "skip")


def arrowhead(path: np.ndarray, size: float) -> list[np.ndarray]:
    """Two short strokes at the end of a path, in the vertical plane of its last segment (or a horizontal one)."""
    tip, back = path[-1], path[-1] - path[-2]
    d = back / (np.linalg.norm(back) + 1e-12)
    side = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(side) < 1e-6:
        side = np.cross(d, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    return [np.array([tip - size * (d * 0.9 - side * 0.45), tip]), np.array([tip - size * (d * 0.9 + side * 0.45), tip])]


def label(xyz: np.ndarray, text: list[str], colour: list[str] | str, name: str = "labels") -> go.Scatter3d:
    return go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="text", text=text, name=name, showlegend=False,
                        textfont=dict(size=12, color=colour), hoverinfo="skip")


def split_camel(name: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()


def nice_name(view: View, unit: S.Unit) -> str:
    meta = view.pair.meta
    if unit.kind == S.OBJECT:
        cat = next(o.get("category", o["name"]) for o in meta["objects"] if o["name"] == unit.name)
        return cat.replace("_", " ")
    part = next(p for p in meta["parts"] if p["name"] == unit.name)
    word, fixture = ("drawer" if unit.joint_type == "prismatic" else "door"), split_camel(part["fixture_type"])
    return fixture if word in fixture else f"{word} of the {fixture}"


def swing_path(unit: S.Unit, start: np.ndarray, delta: float, steps: int = 24) -> np.ndarray:
    """Where `start` goes as the part's joint coordinate changes by 0 ... delta."""
    return np.array([apply(joint_motion(unit.joint_type, unit.axis, unit.pivot, t), start[None])[0]
                     for t in np.linspace(0.0, delta, steps)])


def far_end(unit: S.Unit) -> float:
    """The change of theta that takes the part from its visit-1 state to the far end of its range."""
    lo, hi = unit.range
    return (hi if abs(hi - unit.theta0) >= abs(lo - unit.theta0) else lo) - unit.theta0


def unit_points(cloud: S.Cloud, uid_of_point: np.ndarray, uids: set) -> np.ndarray:
    keep = np.isin(uid_of_point, list(uids))
    xyz = cloud.xyz[keep]
    return xyz[thin(xyz, UNIT_VOXEL, UNIT_LIMIT)]


def context(cloud: S.Cloud, voxel: float, limit: int, box: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    keep = cloud.xyz[:, 2] <= MAX_Z
    if box is not None:
        lo, hi = box
        keep &= np.all((cloud.xyz[:, :2] >= lo[:2]) & (cloud.xyz[:, :2] <= hi[:2]), axis=1)
    idx = np.flatnonzero(keep)
    idx = idx[thin(cloud.xyz[idx], voxel, limit)]
    return cloud.xyz[idx], cloud.rgb[idx]


def layout(fig: go.Figure, title: str, height: int = 680) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=15)), height=height,
                      margin=dict(l=0, r=0, t=50, b=0), scene=SCENE_STYLE, paper_bgcolor="white",
                      legend=dict(x=0.01, y=0.93, bgcolor="rgba(255,255,255,0.8)", font=dict(size=11),
                                  itemsizing="constant"),
                      scene_camera=dict(eye=dict(x=0.9, y=-1.3, z=1.0)))
    return fig


# ---------------------------------------------------------------- figure 1: the part memory of visit 1

def _theta_text(unit: S.Unit, value: float) -> str:
    return f"{value * 100:.1f} cm" if unit.joint_type == "prismatic" else f"{np.degrees(value):.0f}°"


def _part_layer(view: View, joint: str) -> list[go.Scatter3d]:
    """Points, axes and possible motion of every door (revolute) or drawer (prismatic) seen at visit 1."""
    pair = view.pair
    group = [u for u in pair.units if u.kind == S.PART and u.joint_type == joint]
    seen, cloud, paths, hover, heads = [], [], [], [], []
    for u in group:
        p = pair.memory.xyz[view.mem_uid == u.uid]
        if len(p) < 20:  # not seen at visit 1: nothing to draw
            continue
        p = p[thin(p, PART_VOXEL, 3000)]
        seen.append(u)
        cloud.append(p)
        text = (f"{nice_name(view, u)}<br>{joint}; state now θ = {_theta_text(u, u.theta0)}; "
                f"range {_theta_text(u, u.range[0])} to {_theta_text(u, u.range[1])}")
        if joint == "revolute":
            a = u.axis / np.linalg.norm(u.axis)
            s = (p - u.pivot) @ a
            paths.append(np.array([u.pivot + a * (s.min() - 0.05), u.pivot + a * (s.max() + 0.05)]))
            radial = (p - u.pivot) - np.outer(s, a)
            swing = swing_path(u, p[np.argmax(np.linalg.norm(radial, axis=1))], far_end(u))
        else:
            swing = swing_path(u, p.mean(axis=0), far_end(u), steps=2)
            paths.append(swing)
        hover.append(text)
        heads.append((swing, text))
    if not seen:
        return []
    word = "doors" if joint == "revolute" else "drawers"
    colour = COLOURS[f"{joint}-axis"]
    out = [points(np.concatenate(cloud), COLOURS[joint], f"{len(seen)} {word} seen (their points)", size=2.4,
                  opacity=0.35, group=joint)]
    name = "hinge axis (line) and swing to the end of the range (dotted)" if joint == "revolute" else \
        "slide direction, to the end of the range"
    out.append(polyline(paths, colour, name, width=7, hover=hover, group=f"{joint}-axis"))
    if joint == "revolute":
        out.append(polyline([s for s, _ in heads], colour, "swing", width=3, dash="dot", legend=False,
                            hover=[t for _, t in heads], group=f"{joint}-axis"))
    tips = [h for s, _ in heads for h in arrowhead(s, 0.07)]
    out.append(polyline(tips, colour, "arrowheads", width=5, legend=False, group=f"{joint}-axis"))
    return out


def memory_figure(view: View, title: str) -> go.Figure:
    pair = view.pair
    xyz, rgb = context(pair.memory, BG_VOXEL, BG_LIMIT)
    traces = [points(xyz, hexes(rgb), "scene points (context only, 4 cm)", size=1.8, opacity=0.9)]
    traces += _part_layer(view, "revolute") + _part_layer(view, "prismatic")
    objects = [(u, pair.memory.xyz[view.mem_uid == u.uid]) for u in pair.units if u.kind == S.OBJECT]
    objects = [(u, p.mean(axis=0)) for u, p in objects if len(p) >= 5]
    if objects:
        c = np.array([p for _, p in objects])
        traces.append(go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2] + 0.08, mode="markers",
                                   name=f"{len(objects)} objects: rigid, 6-DoF (hover)", hoverinfo="text",
                                   text=[nice_name(view, u) for u, _ in objects],
                                   marker=dict(size=6, symbol="diamond", color=COLOURS["object"],
                                               line=dict(color="white", width=1))))
    return layout(go.Figure(traces), title)


# ---------------------------------------------------------------- figure 2: what changed and how it was explained

WORDS = {S.UNCHANGED: "unchanged", S.PART_STATE: "moved along its joint", S.MOVED: "moved", S.ADDITION: "added",
         S.REMOVAL: "removed"}


def _said(view: View, unit: S.Unit, rec: dict, before: np.ndarray, T: np.ndarray | None) -> str:
    name, via, pred = nice_name(view, unit), rec.get("via") or "", rec["generous"]
    if pred == S.PART_STATE and rec.get("delta") is not None:
        verb = "slid" if unit.joint_type == "prismatic" else "turned"
        text = f"{name}: {via} {verb} {_theta_text(unit, abs(rec['delta']))}"
        if rec.get("gt_delta") is not None:
            text += f" (truth {_theta_text(unit, abs(rec['gt_delta']))})"
    elif pred in (S.PART_STATE, S.MOVED) and T is not None and len(before):
        c = before.mean(axis=0)
        text = f"{name}: {via} moved {np.linalg.norm(apply(T, c[None])[0] - c):.2f} m (6-DoF)"
    elif pred == S.REMOVAL:
        text = f"{name}: removed ({via or 'L3'})"
    elif pred == S.ADDITION and rec["gt"] != S.ADDITION:
        text = f"{name}: kept here ({via or 'L0'}); its new place was reported as a new object"
    elif pred == S.ADDITION:
        text = f"{name}: new object"
    else:
        text = f"{name}: no change ({via or 'L0'})"
    return text + (" ✓" if pred == rec["gt"] else f" ✗ truth: {WORDS[rec['gt']]}")


def _unit_traces(view: View, unit: S.Unit, seen: set, lift: float) -> tuple[list, list[np.ndarray]]:
    """(trace, states) of one changed unit, and every point drawn for it (for the crop); its label sits `lift`
    metres above it (staggered so that labels of neighbouring units do not overlap)."""
    pair, rec = view.pair, view.ladder[unit.uid]
    dec = view.decisions.get(unit.uid, {})
    uids = subtree(unit, pair.units) if unit.kind == S.PART else {unit.uid}
    before = unit_points(pair.memory, view.mem_uid, uids)
    truth = unit_points(pair.observed, view.obs_uid, uids)
    T = np.asarray(dec["T"], float) if dec.get("T") is not None else None
    ok = rec["generous"] == rec["gt"]
    out, drawn = [], [before, truth]

    def add(trace: go.Scatter3d, states: set, group: str) -> None:
        trace.legendgroup, trace.showlegend = group, trace.showlegend and group not in seen
        seen.add(group)
        out.append((trace, states))

    if len(before):
        add(points(before, COLOURS["before"], "before: the unit in memory (visit 1)", size=2.6), {"v1", "ex"}, "before")
    if len(truth):
        add(points(truth, COLOURS["truth"], "visit 2: the unit's real points (truth, to check by eye)", size=2.2,
                   opacity=0.8), {"ex"}, "truth")
    colour = COLOURS["ink"] if ok else COLOURS["wrong"]
    text = _said(view, unit, rec, before, T)
    if T is not None and len(before):
        after = apply(T, before)
        drawn.append(after)
        add(points(after, COLOURS["after"], "after: memory moved by the ladder's explanation", size=2.6),
            {"ex"}, "after")
        c0 = before.mean(axis=0)
        if unit.kind == S.PART and rec.get("via") == "L1" and rec.get("delta") is not None:
            path = swing_path(unit, c0, rec["delta"])
        else:
            path = np.array([c0, apply(T, c0[None])[0]])
        add(polyline([path] + arrowhead(path, min(0.12, 0.25 * np.linalg.norm(path[-1] - path[0]) + 0.03)),
                     colour, "the explanation's motion", width=6), {"ex"}, "motion")
        anchor = path[len(path) // 2] + [0, 0, lift]
    elif len(before):
        anchor = before.mean(axis=0) + [0, 0, lift]
        if rec["generous"] == S.REMOVAL:
            add(go.Scatter3d(x=[anchor[0]], y=[anchor[1]], z=[anchor[2] - lift], mode="markers", name="removed",
                             marker=dict(symbol="x", size=9, color=colour), hoverinfo="skip"), {"ex"}, "removed")
    else:
        anchor = truth.mean(axis=0) + [0, 0, lift] if len(truth) else None
    if anchor is not None:
        add(label(anchor[None], [text], colour), {"ex"}, f"label-{unit.uid}")
    return out, drawn


def focus(view: View) -> list[S.Unit]:
    """The units that changed, or that the ladder says changed."""
    by_uid = {u.uid: u for u in view.pair.units}
    return [by_uid[uid] for uid, r in sorted(view.ladder.items())
            if r["gt"] != S.UNCHANGED or r["generous"] != S.UNCHANGED]


def explanations(view: View) -> list[str]:
    """The figure's label of every unit in focus(view), as plain text."""
    out = []
    for unit in focus(view):
        dec = view.decisions.get(unit.uid, {})
        uids = subtree(unit, view.pair.units) if unit.kind == S.PART else {unit.uid}
        before = unit_points(view.pair.memory, view.mem_uid, uids)
        T = np.asarray(dec["T"], float) if dec.get("T") is not None else None
        out.append(_said(view, unit, view.ladder[unit.uid], before, T))
    return out


def revisit_figure(view: View, title: str) -> go.Figure:
    pair = view.pair
    seen: set = set()
    entries, drawn = [], []
    for k, unit in enumerate(focus(view)):
        e, d = _unit_traces(view, unit, seen, lift=0.35 + 0.3 * k)
        entries += e
        drawn += [x for x in d if len(x)]
    allp = np.concatenate(drawn) if drawn else pair.memory.xyz
    box = (allp.min(axis=0) - 1.5, allp.max(axis=0) + 1.5)
    m_xyz, m_rgb = context(pair.memory, BG_VOXEL, BG_LIMIT, box)
    o_xyz, o_rgb = context(pair.observed, BG_VOXEL, BG_LIMIT, box)
    g_xyz, _ = context(pair.observed, GREY_VOXEL, GREY_LIMIT, box)
    entries = [(points(m_xyz, hexes(m_rgb), "visit 1: scene points", size=1.8), {"v1"}),
               (points(o_xyz, hexes(o_rgb), "visit 2: scene points", size=1.8), {"v2"}),
               (points(g_xyz, COLOURS["grey"], "visit 2: scene (faded)", size=1.5, opacity=0.25), {"ex"})] + entries
    for trace, s in entries:  # before the figure is made: go.Figure copies its traces
        trace.visible = "ex" in s
    fig = go.Figure([t for t, _ in entries])
    states = (("ex", "The ladder's explanation"), ("v1", "Visit 1: the memory"), ("v2", "Visit 2: what the camera saw"))
    buttons = [dict(label=name, method="update", args=[{"visible": [key in s for _, s in entries]}])
               for key, name in states]
    layout(fig, title, height=720)
    fig.update_layout(updatemenus=[dict(type="buttons", direction="right", x=0.99, xanchor="right", y=1.0,
                                        yanchor="bottom", buttons=buttons, showactive=True, pad=dict(t=2, b=2))])
    return fig
