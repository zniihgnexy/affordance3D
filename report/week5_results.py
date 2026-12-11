"""Charts of the stage-2a kill test G1 (issue AFFO-30, config ladder_gt_v1) and the one-door figure of stage 1b
(AFFO-29, MultiScan) for the week-5 notebook.

Everything is read from runs/stage2/ladder_gt_v1/ (summary.json and the per-pair records in pairs/), which the run
wrote; nothing is recomputed except the per-part state errors, which use the run's own metric
(affordance3d.explain.metrics.state_error) so that the medians match summary.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from affordance3d.explain.metrics import state_error

RUN = "runs/stage2/ladder_gt_v1"
METHODS = {  # key: (name in the charts, colour)
    "ladder": ("Explanation ladder (ours; true parts + axes)", "#c8553d"),
    "triad": ("Appearance three-way (GEMS-style)", "#4f81b0"),
    "scenediff": ("SceneDiff rule (reproduced)", "#6aa36f"),
    "latest": ("Latest frame wins", "#8c8c8c"),
    "oracle": ("Upper bound: + true registration (not a method)", "#d9b44a"),
}
CLASSES = ("unchanged", "part_state", "moved", "addition", "removal")
CLASS_WORDS = {"unchanged": "unchanged", "part_state": "part moved<br>on its joint", "moved": "object moved",
               "addition": "added", "removal": "removed", "modified": "'modified'"}
SHORT = {"unchanged": "un-<br>changed", "part_state": "part on<br>its joint", "moved": "object<br>moved",
         "addition": "added", "removal": "removed", "modified": "'modi-<br>fied'"}
SHORT_METHOD = {"ladder": "ladder", "triad": "three-way", "scenediff": "SceneDiff", "latest": "latest frame",
                "oracle": "upper bound"}
FONT = dict(family="Inter, Helvetica Neue, Arial, sans-serif", size=12, color="#222")


@dataclass(frozen=True)
class Run:
    summary: dict
    pairs: list[dict]
    config: dict
    commit: str  # the commit the run used (the pre-registration commit)


def load_run(root: Path) -> Run:
    folder = root / RUN
    pairs = [json.loads(p.read_text()) for p in sorted((folder / "pairs").glob("pair_*.json"))]
    resolved = json.loads((folder / "resolved_config.json").read_text())  # {"config": ..., "commit": ..., "created": ...}
    return Run(json.loads((folder / "summary.json").read_text()), pairs, resolved["config"], resolved["commit"])


def _style(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=15)), height=height, font=FONT,
                      plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=60, r=20, t=70, b=50),
                      legend=dict(orientation="h", y=-0.18, x=0.0))
    fig.update_xaxes(showline=True, linecolor="#999", ticks="outside", gridcolor="#eee")
    fig.update_yaxes(showline=True, linecolor="#999", ticks="outside", gridcolor="#eee")
    return fig


# ---------------------------------------------------------------- G1

def g1_figure(run: Run, show_strict: bool = True) -> go.Figure:
    """Changed-part attribution of every method (generous = the G1 reading; the strict reading next to it unless
    show_strict is False) and the G1 line."""
    s, g1 = run.summary, run.summary["g1"]
    keys = list(METHODS)
    names = [METHODS[k][0].replace(" (", "<br>(") for k in keys]
    generous = [100 * s[k]["attribution"]["generous"]["changed_parts"] for k in keys]
    strict = [100 * s[k]["attribution"]["strict"]["changed_parts"] for k in keys]
    fig = go.Figure()
    fig.add_bar(x=names, y=generous, name="generous reading (the G1 reading)", marker_color=[METHODS[k][1] for k in keys],
                text=[f"{v:.1f}%" for v in generous], textposition="outside", showlegend=show_strict)
    if show_strict:
        fig.add_bar(x=names, y=strict, name="strict reading", marker=dict(color="white", line=dict(
            color=[METHODS[k][1] for k in keys], width=2), pattern=dict(shape="/", fgcolor="#bbb")),
            text=[f"{v:.1f}%" for v in strict], textposition="outside")
    line = 100 * g1["rival_accuracy"] + run.config["g1"]["attribution_margin_points"]
    fig.add_hline(y=line, line=dict(color="#c0392b", dash="dash", width=2),
                  annotation_text=f"G1 line: three-way + {run.config['g1']['attribution_margin_points']} points "
                                  f"= {line:.1f}%", annotation_position="top right")
    b = g1["bootstrap"]
    fig.add_annotation(x=names[0], y=104, yshift=26, showarrow=False, font=dict(color="#c0392b", size=13),
                       text=f"<b>+{g1['margin_points']:.1f} points</b> (95% interval +{b['low']:.1f} to +{b['high']:.1f})")
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(title="changed parts explained correctly (%)", range=[0, 118])
    verdict = "PASS" if g1["pass"] else "FAIL"
    return _style(fig, f"Kill test G1 on RoboCasa: {verdict}. Of the 135 doors and drawers that changed between "
                       "visits, how many does each method explain as 'this part moved on its joint'?", 520)


# ---------------------------------------------------------------- state error

def state_rows(run: Run) -> list[dict]:
    """One row per changed part: joint, true change, the ladder's error (memory reading) and the error when the
    memory is not updated (what every baseline leaves, since none of them gives a joint value)."""
    rows = []
    for p in run.pairs:
        for u in p["methods"]["ladder"]["units"]:
            if u["gt"] != "part_state":
                continue
            scale = 180 / np.pi if u["joint_type"] == "revolute" else 100.0
            rows.append({"pair": p["pair"], "name": u["name"], "joint": u["joint_type"],
                         "true": abs(u["gt_delta"]) * scale, "error": state_error(u, primary=True),
                         "not_updated": abs(u["gt_delta"]) * scale})
    return rows


def _ecdf(values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    v = np.sort(np.asarray(values, float))
    return v, np.arange(1, len(v) + 1) / len(v) * 100


def state_figure(run: Run) -> go.Figure:
    rows = state_rows(run)
    cfg = run.config["g1"]
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.2, horizontal_spacing=0.1,
                        subplot_titles=("Doors (revolute): error after the update", "Drawers (prismatic)",
                                        "Error vs how far the door turned", "Error vs how far the drawer slid"))
    for col, (joint, unit, line) in enumerate((("revolute", "°", cfg["revolute_median_deg"]),
                                               ("prismatic", "cm", cfg["prismatic_median_cm"])), start=1):
        group = [r for r in rows if r["joint"] == joint]
        for key, name, colour in (("error", METHODS["ladder"][0], METHODS["ladder"][1]),
                                  ("not_updated", "memory not updated (all baselines)", "#8c8c8c")):
            x, y = _ecdf([r[key] for r in group])
            fig.add_scatter(x=np.maximum(x, 0.01), y=y, mode="lines", line=dict(color=colour, width=3, shape="hv"),
                            name=name, legendgroup=key, showlegend=col == 1, row=1, col=col)
        med = float(np.median([r["error"] for r in group]))
        fig.add_vline(x=line, line=dict(color="#c0392b", dash="dash"), row=1, col=col)
        fig.add_annotation(x=np.log10(line), y=8, text=f"G1: median ≤ {line} {unit}", showarrow=False, xanchor="left",
                           font=dict(color="#c0392b"), row=1, col=col)
        fig.add_annotation(x=np.log10(max(med, 0.01)), y=50, text=f"median {med:.1f} {unit} (n={len(group)})",
                           showarrow=True, ax=60, ay=-30, font=dict(color=METHODS["ladder"][1]), row=1, col=col)
        fig.update_xaxes(type="log", title=f"error ({unit}, log scale)", row=1, col=col)
        fig.update_yaxes(title="share of changed parts (%)", range=[0, 102], row=1, col=col)
        fig.add_scatter(x=[r["true"] for r in group], y=[max(r["error"], 0.01) for r in group], mode="markers",
                        marker=dict(color=METHODS["ladder"][1], size=7, opacity=0.65, line=dict(color="white", width=0.5)),
                        text=[f"{r['pair']} · {r['name']}" for r in group], hovertemplate="%{text}<br>true %{x:.1f}, "
                        "error %{y:.2f}<extra></extra>", showlegend=False, row=2, col=col)
        fig.update_xaxes(title=f"true change ({unit})", row=2, col=col)
        fig.update_yaxes(type="log", title=f"ladder error ({unit})", row=2, col=col)
    return _style(fig, "How well the ladder reads the new state θ of each changed part (true axes given)", 760)


# ---------------------------------------------------------------- where each method puts each unit

def confusion_figure(run: Run, reading: str = "generous") -> go.Figure:
    keys = ("ladder", "triad", "scenediff", "latest")
    cols = list(CLASSES) + (["modified"] if reading == "strict" else [])
    fig = make_subplots(rows=1, cols=len(keys), horizontal_spacing=0.03,
                        subplot_titles=[METHODS[k][0].replace(" (", "<br>(") for k in keys])
    for i, k in enumerate(keys, start=1):
        conf = run.summary[k]["attribution"][reading]["confusion"]
        counts = np.array([[conf[g][p] for p in cols] for g in CLASSES], float)
        share = 100 * counts / counts.sum(axis=1, keepdims=True)
        fig.add_heatmap(z=share, x=[SHORT[c] for c in cols], y=[CLASS_WORDS[c] for c in CLASSES],
                        text=counts.astype(int), texttemplate="%{text}", colorscale="OrRd", zmin=0, zmax=100,
                        showscale=i == len(keys), colorbar=dict(title="% of row"),
                        hovertemplate="truth %{y}<br>said %{x}<br>%{z:.0f}% of the row (%{text})<extra></extra>",
                        row=1, col=i)
        fig.update_yaxes(autorange="reversed", showticklabels=i == 1, row=1, col=i)
        fig.update_xaxes(title="what the method said", tickangle=0, row=1, col=i)
    fig.update_yaxes(title="truth", row=1, col=1)
    _style(fig, f"Every unit of the 200 pairs: truth (rows) against what each method said (columns), {reading} "
                f"reading.<br><sup>Colour = share of the row; numbers = counts</sup>", 470)
    fig.update_layout(margin=dict(t=120))
    return fig


def recall_figure(run: Run) -> go.Figure:
    keys = ("ladder", "triad", "scenediff", "latest", "oracle")
    classes = ("part_state", "moved", "addition", "removal")
    fig = make_subplots(rows=1, cols=2, column_widths=[0.68, 0.32], horizontal_spacing=0.1,
                        subplot_titles=("Recall per kind of change (generous)",
                                        "Changed parts the method deleted from memory"))
    for k in keys:
        rec = run.summary[k]["attribution"]["generous"]["recall"]
        fig.add_bar(x=[CLASS_WORDS[c] for c in classes], y=[100 * rec[c] for c in classes], name=METHODS[k][0],
                    marker_color=METHODS[k][1], row=1, col=1)
        fig.add_bar(x=[SHORT_METHOD[k]], y=[100 * run.summary[k]["deletions"]["changed_parts"]],
                    marker_color=METHODS[k][1], showlegend=False,
                    text=[f"{100 * run.summary[k]['deletions']['changed_parts']:.1f}%"], textposition="outside",
                    row=1, col=2)
    fig.update_yaxes(title="%", range=[0, 110], row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=1, col=2)
    fig.update_xaxes(tickangle=0, row=1, col=2)
    fig.update_layout(barmode="group")
    return _style(fig, "Per kind of change, and the error a memory must never make: deleting a part that only opened",
                  520)


# ---------------------------------------------------------------- the ladder's errors

def error_tree(run: Run) -> dict:
    """The ladder's wrong units (generous), split by whether the upper bound (true registration) is wrong too."""
    tree: dict = {}
    for p in run.pairs:
        oracle = {u["uid"]: u for u in p["methods"]["oracle"]["units"]}
        for u in p["methods"]["ladder"]["units"]:
            if u["generous"] == u["gt"]:
                continue
            branch = "also wrong with true registration" if oracle[u["uid"]]["generous"] != u["gt"] else \
                "the ladder's own"
            leaf = f"{CLASS_WORDS[u['gt']]} → said {CLASS_WORDS[u['generous']]}".replace("<br>", " ")
            tree.setdefault(branch, {}).setdefault(leaf, 0)
            tree[branch][leaf] += 1
    return tree


def error_figure(run: Run) -> go.Figure:
    """The ladder's wrong units as horizontal bars, coloured by whether true registration fixes them."""
    tree = error_tree(run)
    total = sum(n for leaves in tree.values() for n in leaves.values())
    units = sum(len(p["methods"]["ladder"]["units"]) for p in run.pairs)
    colours = {"the ladder's own": "#c8553d", "also wrong with true registration": "#d9b44a"}
    fig = go.Figure()
    for branch in ("the ladder's own", "also wrong with true registration"):
        leaves = sorted(tree.get(branch, {}).items(), key=lambda kv: kv[1])
        fig.add_bar(y=[leaf for leaf, _ in leaves], x=[n for _, n in leaves], orientation="h", name=
                    f"{branch} ({sum(n for _, n in leaves)})", marker_color=colours[branch],
                    text=[n for _, n in leaves], textposition="outside")
    fig.update_xaxes(title="units (all 200 pairs)")
    fig.update_yaxes(categoryorder="trace")
    _style(fig, f"Where the ladder is still wrong: {total} of {units} units (generous reading)", 420)
    fig.update_layout(margin=dict(l=260), legend=dict(y=-0.25))
    return fig


# ---------------------------------------------------------------- stage 1b: MultiScan (AFFO-29)

MULTISCAN = "runs/stage1/multiscan_pairs_v1"


def multiscan_numbers(root: Path) -> tuple[dict, dict]:
    """stats.json and state_mesh_check.json of stage 1b (AFFO-29)."""
    folder = root / MULTISCAN
    return json.loads((folder / "stats.json").read_text()), json.loads((folder / "state_mesh_check.json").read_text())


def median_door(mesh: dict) -> dict:
    """The changed rotating part of the hand check whose annotation error is the median one (105 parts: the 53rd).
    The example is picked by this rule, not by eye."""
    doors = sorted((p for p in mesh["parts"] if p["joint_type"] == "rotation" and p["changed"]
                    and p.get("error_readable") is not None), key=lambda p: abs(p["error_readable"]))
    return doors[len(doors) // 2]


def _arc(radius: float, a0: float, a1: float, n: int = 48) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(a0, a1, n)
    return radius * np.cos(t), radius * np.sin(t)


def door_figure(door: dict, tolerance_deg: float) -> go.Figure:
    """One MultiScan door seen along its annotated hinge axis (from above): where the dataset's annotation says it
    turned between the two scans, and where the centre of its mesh points actually turned.

    Angles are the annotation's (0 = closed). The measured door is drawn at the scan-1 annotated state plus the turn
    measured on the meshes (affordance3d.multiscan.state_audit.measured_delta), so the two scan-2 doors differ by
    exactly the error that the hand check reports."""
    a1, a2 = door["state_a"], door["state_a"] + door["delta"]
    am = door["state_a"] + door["measured"]
    r1, r2 = door["radius_m"]
    width = 2 * max(r1, r2)  # the centre of a flat door lies at half its width from the hinge
    tol, deg = np.radians(tolerance_deg), np.degrees
    fig = go.Figure()
    x, y = _arc(width * 1.12, a2 - tol, a2 + tol)
    fig.add_scatter(x=[0, *x, 0], y=[0, *y, 0], fill="toself", fillcolor="rgba(47,109,181,0.13)", line=dict(width=0),
                    name=f"within {tolerance_deg:.0f}° of the annotation (G1's door line)", hoverinfo="skip")

    def leaf(angle: float, colour: str, dash: str, name: str, w: float = 7) -> None:
        fig.add_scatter(x=[0, width * np.cos(angle)], y=[0, width * np.sin(angle)], mode="lines", name=name,
                        line=dict(color=colour, width=w, dash=dash), hoverinfo="name")

    if abs(a1) > 1e-6:
        leaf(0.0, "#bbbbbb", "dot", "closed (the annotation's zero)", 3)
    leaf(a1, "#555555", "solid", f"scan 1: the annotation says {deg(a1):.0f}°" + (" (closed)" if abs(a1) < 1e-6 else ""))
    leaf(a2, "#2f6db5", "dash", f"scan 2, annotation: turned {deg(door['delta']):+.1f}°")
    leaf(am, "#e8743b", "solid", f"scan 2, measured on the mesh: turned {deg(door['measured']):+.1f}°")
    fig.add_scatter(x=[r1 * np.cos(a1), r2 * np.cos(am)], y=[r1 * np.sin(a1), r2 * np.sin(am)], mode="markers",
                    marker=dict(size=13, color=["#555555", "#e8743b"], line=dict(color="white", width=2)),
                    name="centre of the door's mesh points in each scan (what the check measures)", hoverinfo="name")
    x, y = _arc(width * 0.78, am, a2)
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color="#c0392b", width=4), name="the gap", hoverinfo="skip")
    mid = (am + a2) / 2
    fig.add_annotation(x=width * 0.95 * np.cos(mid), y=width * 0.95 * np.sin(mid), showarrow=False,
                       text=f"<b>{abs(door['error_readable']):.1f}°</b>", font=dict(size=20, color="#c0392b"))
    x, y = _arc(width * 0.32, a1, am)
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color="#e8743b", width=2), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(size=16, color="#111", symbol="circle"),
                    name="hinge (the annotated axis, seen end-on)", hoverinfo="name")
    span = width * 1.2
    fig.update_layout(
        height=560, font=FONT, plot_bgcolor="#fbfaf7", paper_bgcolor="white", margin=dict(l=10, r=10, t=70, b=10),
        title=dict(x=0.01, font=dict(size=15), text=(
            f"One real door, told in full: {door['scan_a']} → {door['scan_b']}, {door['label_a']}, seen from above "
            f"the hinge")),
        xaxis=dict(visible=False, range=[-0.25 * span, span]),
        yaxis=dict(visible=False, range=[-0.25 * span, span], scaleanchor="x"),
        legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top", bgcolor="rgba(255,255,255,0.9)"))
    return fig
