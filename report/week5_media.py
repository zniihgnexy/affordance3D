"""Readouts for the week-5 notebook: the AR stills already in report/assets (drawn from simulator truth), and a
synthetic 3D model of how the iPhone demo (AFFO-40, ios/DrawerMemoryCore) reads a drawer's opening.

The iPhone model is a drawing of the method, not a recording: no photo or video of the real office is used (the
repository is public). Its rule is the one in ios/DrawerMemoryCore/Sources/DrawerMemoryCore/SlideAxis.swift:
    axis    = (A_open - A_closed) / |A_open - A_closed|, with marker A on the drawer front, in marker B's frame
    opening = (A_now - A_closed) . axis;  closed below 1 cm;  "changed since last visit" above 2 cm
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from PIL import Image

CLOSED_BELOW, CHANGED_ABOVE = 0.01, 0.02  # metres, DrawerRules in SlideAxis.swift
MAX_WIDTH = 900  # stills are shown at most this wide (JPEG), so the notebook stays small


def jpeg_uri(path: Path, max_width: int = MAX_WIDTH, quality: int = 84) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > max_width:
            image = image.resize((max_width, round(image.height * max_width / image.width)), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def stills_html(items: list[tuple[Path, str]], columns: int = 2) -> str:
    """A grid of stills with captions, as one self-contained HTML block (the images are embedded)."""
    cells = "".join(
        f'<figure style="margin:0"><img src="{jpeg_uri(p)}" style="width:100%;border-radius:6px;'
        f'box-shadow:0 1px 4px rgba(0,0,0,.25)"><figcaption style="font-size:12.5px;color:#333;margin-top:4px;'
        f'line-height:1.35">{caption}</figcaption></figure>' for p, caption in items)
    return (f'<div style="display:grid;grid-template-columns:repeat({columns},1fr);gap:14px;max-width:1100px">'
            f"{cells}</div>")


def guidance_rows(root: Path, run_pairs: dict) -> list[dict]:
    """The three AR guidance stills (12-07, drawn from truth) next to the same amount read from the ladder's output."""
    values = json.loads((root / "report/assets/ar_guidance/values.json").read_text())
    rows = []
    for im in values["images"]:
        units = {u["name"]: u for u in run_pairs[im["pair"]]["methods"]["ladder"]["units"]}
        decisions = run_pairs[im["pair"]]["methods"]["ladder"]["decisions"]
        u = units[im["subject"]]
        drawn = im["drawn"]
        if im["kind"] == "retrieve_object":
            T = np.asarray(decisions[str(u["uid"])]["T"], float)
            before = np.asarray(im["meta_json"]["pos_before"], float)
            ladder = float(np.linalg.norm(T[:3, :3] @ before + T[:3, 3] - before))
        else:
            scale = 100.0 if drawn["unit"] == "cm" else 180 / np.pi
            ladder = abs(u["delta"]) * scale
        rows.append({"still": im["image"], "pair": im["pair"], "label on the still": drawn["label"],
                     "truth": round(drawn["amount"], 2), "ladder": round(ladder, 2), "unit": drawn["unit"],
                     "difference": round(ladder - drawn["amount"], 2), "ladder said": f"{u['via']} {u['generous']}"})
    return rows


# ---------------------------------------------------------------- the iPhone demo, as a model

def _box(lo, hi, colour: str, opacity: float, name: str, legend: bool = True) -> go.Mesh3d:
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    x = [x0, x1, x1, x0, x0, x1, x1, x0]
    y = [y0, y0, y1, y1, y0, y0, y1, y1]
    z = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [0, 0, 4, 4, 0, 0, 3, 3, 0, 0, 1, 1]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 2, 6]
    k = [2, 3, 6, 7, 5, 4, 6, 7, 7, 4, 6, 5]
    return go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color=colour, opacity=opacity, name=name, showlegend=legend,
                     flatshading=True, hoverinfo="name")


def _drawer_traces(opening: float, closed_a: np.ndarray, axis: np.ndarray) -> tuple[list, list[dict]]:
    out = -opening  # the drawer comes out towards -y
    front = _box((-0.20, out - 0.02, 0.50), (0.20, out, 0.62), "#dcdcdc", 1.0, "drawer front (40 × 12 cm)")
    tray = _box((-0.18, out, 0.505), (0.18, out + 0.40, 0.60), "#bfbfbf", 0.35, "drawer box")
    a = np.array([0.0, out - 0.021, 0.56])
    marker_a = _box((-0.05, out - 0.023, 0.51), (0.05, out - 0.021, 0.61), "#111111", 1.0, "marker A (10 cm)")
    reading = float((a - closed_a) @ axis)
    state = "closed" if reading < CLOSED_BELOW else f"opened {reading * 100:.1f} cm"
    changed = "changed since last visit" if abs(reading) > CHANGED_ABOVE else "same as last visit"
    vec = go.Scatter3d(x=[closed_a[0], a[0]], y=[closed_a[1], a[1]], z=[closed_a[2], a[2]], mode="lines+markers",
                       line=dict(color="#e8743b", width=8), marker=dict(size=[3, 6], color="#e8743b"),
                       name="A now − A closed, along the axis", hoverinfo="skip")
    return [front, tray, marker_a, vec], _readout(state, changed, abs(reading) > CHANGED_ABOVE)


def _readout(state: str, changed: str, alert: bool) -> list[dict]:
    """The app's label, as a 2D annotation (3D text is too small to read)."""
    return [dict(x=0.5, y=0.97, xref="paper", yref="paper", showarrow=False, font=dict(size=20, color=(
        "#c0392b" if alert else "#222")), text=f"<b>{state}</b> · {changed}", bgcolor="rgba(255,255,255,0.85)")]


def iphone_figure(steps_cm: tuple = tuple(range(0, 32, 2)), remembered_cm: float = 0.0) -> go.Figure:
    """Slide the drawer with the slider; the label is what the app's rule reads from marker A in marker B's frame.
    Visit 1 remembered the drawer closed (`remembered_cm`)."""
    axis = np.array([0.0, -1.0, 0.0])  # fitted in the app from a closed and an open recording: A_open - A_closed
    closed_a = np.array([0.0, -0.021, 0.56])
    body = _box((-0.23, 0.0, 0.0), (0.23, 0.50, 0.75), "#f2f2ee", 0.25, "cabinet body (white metal)")
    marker_b = _box((-0.075, -0.003, 0.20), (0.075, -0.001, 0.35), "#111111", 1.0, "marker B (15 cm, on the body)")
    axis_line = go.Scatter3d(x=[0, 0], y=[-0.02, -0.40], z=[0.42, 0.42], mode="lines", name="slide axis (fitted)",
                             line=dict(color="#2f6db5", width=6, dash="dash"), hoverinfo="name")
    ghost = go.Scatter3d(x=[closed_a[0]], y=[closed_a[1]], z=[closed_a[2]], mode="markers", name="A when closed "
                         "(remembered)", marker=dict(size=7, color="white", line=dict(color="#111", width=2)))
    static = [body, marker_b, axis_line, ghost]
    moving, readout = _drawer_traces(remembered_cm / 100, closed_a, axis)
    fig = go.Figure(static + moving)
    idx = list(range(len(static), len(static) + len(moving)))
    frames = []
    for s in steps_cm:
        data, note = _drawer_traces(s / 100, closed_a, axis)
        frames.append(go.Frame(name=f"{s}", data=data, traces=idx, layout=dict(annotations=note)))
    fig.frames = frames
    fig.update_layout(annotations=readout)
    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=50, b=0), paper_bgcolor="white",
        title=dict(text="How the iPhone demo reads the drawer (a model of the rule, not a recording)", x=0.01),
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="data", bgcolor="#fbfaf7", camera=dict(eye=dict(x=1.05, y=-1.05, z=0.55))),
        legend=dict(x=0.01, y=0.95, bgcolor="rgba(255,255,255,0.8)"),
        sliders=[dict(active=0, currentvalue=dict(prefix="pull the drawer out: ", suffix=" cm"), pad=dict(t=10),
                      steps=[dict(label=f"{s}", method="animate",
                                  args=[[f"{s}"], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                       transition=dict(duration=0))]) for s in steps_cm])])
    return fig
