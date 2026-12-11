# Cells of build_report_2026_12_07_week5.py, part 1 (title, the five points, setup, point 1): run in order by that
# builder, with md() and code() in scope.

md(r"""
# Week 5 · 7–13 Dec 2026 · Explaining a revisit with affordance

**This week in five points**
1. **The question, narrowed.** Our contribution is a memory of parts and joints, and the reasoning on it. AR and
   robots only read it out.
2. **What the memory stores.** Each door and drawer is kept as a joint (axis, range, how open it is), not as pixels.
3. **How a revisit is explained.** The memory says what happened to each thing: a drawer slid 28.9 cm, a shaker moved
   4 m.
4. **Kill test G1 passes in simulation.** 100% of the changed doors and drawers explained correctly; the
   appearance-based rival gets 18.5%.
5. **Next: real rescans.** 397 changed parts from real scans are ready; their labels are about 7° noisy.

The AR demo is shown separately, live on the iPhone.

*3D figures: drag to turn, scroll to zoom; buttons above a figure switch views.*
""")

code(r"""
# setup, and checks of the numbers quoted above (nothing here is shown)
import io
import json
import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "affordance3d").is_dir())  # run from inside the repository
sys.path.insert(0, str(ROOT))

import numpy as np
import plotly.io as pio
from IPython.display import Image, display

from report import week5_pipeline as WP
from report import week5_results as WR
from report import week5_scene3d as W3

pio.renderers.default = "plotly_mimetype+notebook"  # native in JupyterLab / VS Code; the HTML copy works offline
RUN = WR.load_run(ROOT)
S, G1 = RUN.summary, RUN.summary["g1"]
PAIRS = {p["pair"]: p for p in RUN.pairs}

def pct(x):
    return round(100 * x, 1)

assert len(RUN.pairs) == 200 and S["ladder"]["attribution"]["generous"]["n"]["part_state"] == 135
assert pct(G1["accuracy"]) == 100.0 and pct(G1["rival_accuracy"]) == 18.5 and round(G1["margin_points"], 1) == 81.5
assert RUN.config["g1"]["attribution_margin_points"] == 15 and G1["pass"]
assert round(G1["revolute_median_deg"], 1) == 0.5 and round(G1["prismatic_median_cm"], 1) == 0.6
""")

md(r"""
## 1 · The question, narrowed (10 Dec)

When we come back to a room, can the memory say **what happened** to each thing (a door swung, a drawer slid, an
object moved), instead of only "something looks different"?
- **C1 Memory:** parts stored as joints, each with a state θ.
- **C2 Inference:** explain each change by the simplest motion the part allows.
- **C3 Readout:** AR (and later robots) show the answer.

In the figure, red outlines are the three contributions. Green was computed this week, orange came from the
simulator, grey is not built yet.
""")

code(r"""
buffer = io.BytesIO()
WP.figure().savefig(buffer, format="png", dpi=110)  # report.pipeline_flowchart switches matplotlib to Agg: show the PNG
display(Image(buffer.getvalue()))
""")
