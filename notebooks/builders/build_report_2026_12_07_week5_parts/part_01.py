# Cells of build_report_2026_12_07_week5.py, part 1 (title, summary, setup, the week at a glance, the pipeline): run
# in order by that builder, with md() and code() in scope.

md(r"""
# Week 5 · 7–13 December 2026 · explaining revisits with affordance

One notebook per London week. Built on Friday 11 December: anything that lands on 12–13 December goes into this
notebook when it is rebuilt. Weeks 3 and 4 have no notebook; their decisions are in `docs/HANDOVER.md`.

**How to read the 3D figures:** drag to turn, scroll to zoom, click a legend entry to hide that layer; buttons above a
figure switch views. Figures from the simulator are drawn from its ground truth unless they say "ladder".

**One example, told in full** (your rule of 11 Dec): the notebook follows one kitchen, RoboCasa pair 85, through the
memory (section 3), its second visit (section 5) and its AR readout (section 6). The MultiScan caveat is shown on one
door (section 7). The charts of section 4 are the totals behind the example.

## Summary
- **Kill test G1 passed on RoboCasa (11 Dec, issue AFFO-30).** Between two visits of the same simulated kitchen,
  135 doors and drawers changed state. The explanation ladder explained all 135 as "this part moved along its
  joint". The appearance three-way split, a reproduction of the GEMS paper's rule, managed 18.5%. The margin is
  +81.5 points; G1 needed +15. The new state θ is off by a median of 0.5° for doors and 0.6 cm for drawers; G1
  allowed 10° and 3 cm. 5 of the 6 predictions written before the run held.
- **The test is easy by design.** It used true parts, true axes, true camera poses and noise-free depth. It shows the
  mechanism works, not yet that the paper stands. The real rescans for the second half of G1 are ready: MultiScan
  gave 397 changed parts in 156 scan pairs (AFFO-29, accepted 11 Dec). The ladder runs on them next (AFFO-74).
  Estimated axes come in stage 3.
- **Where it still fails is objects, not parts.** 22 of its 27 errors are objects, and 17 of those 22 stay wrong
  even with true registration. Thin or low objects barely change the depth.
- **Research question narrowed (10 Dec, tentative):** the contribution is the memory and the inference on it; AR and
  robots only read it out (C1 representation, C2 inference, C3 readout and evaluation; section 2).
- **AR readouts.** The guidance stills of 7 Dec were drawn from simulator truth. Drawn from the ladder's output
  instead, their amounts would change by 0.2 cm, 0.3° and 0.00 m (section 6).
- **Waiting for you: AFFO-31,** the approval of stage 2 → 3, with four decisions on AFFO-7 (section 8).
- **iPhone demo v0 accepted (10 Dec).** You measured the opening it reads on a real drawer: within 2 cm of a tape
  measure. Its interface is now in English (AFFO-69, waiting for your check).
""")

code(r"""
# setup: paths, the G1 run, and checks of every number quoted in the summary
import json
import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "affordance3d").is_dir())  # run from inside the repository
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
from IPython.display import HTML, Markdown, display

from report import week5_media as WM
from report import week5_pipeline as WP
from report import week5_results as WR
from report import week5_scene3d as W3

pio.renderers.default = "plotly_mimetype+notebook"  # native in JupyterLab / VS Code; the HTML copy works offline
RUN = WR.load_run(ROOT)
S, G1 = RUN.summary, RUN.summary["g1"]
PAIRS = {p["pair"]: p for p in RUN.pairs}

def pct(x):
    return round(100 * x, 1)

n_changed = S["ladder"]["attribution"]["generous"]["n"]["part_state"]
state = WR.state_rows(RUN)
assert len(RUN.pairs) == 200 and n_changed == 135
assert sum(r["joint"] == "revolute" for r in state) == 98 and sum(r["joint"] == "prismatic" for r in state) == 37
assert pct(G1["accuracy"]) == 100.0 and pct(G1["rival_accuracy"]) == 18.5 and round(G1["margin_points"], 1) == 81.5
assert RUN.config["g1"]["attribution_margin_points"] == 15 and G1["pass"]
assert round(G1["revolute_median_deg"], 1) == 0.5 and round(G1["prismatic_median_cm"], 1) == 0.6
tree = WR.error_tree(RUN)
errors = {b: sum(v.values()) for b, v in tree.items()}
object_errors = sum(n for b in tree for leaf, n in tree[b].items() if not leaf.startswith("unchanged"))
assert sum(errors.values()) == 27 and object_errors == 22 and errors["also wrong with true registration"] == 17
print(f"G1 run: config {RUN.config['name']}, pre-registration commit {RUN.commit}; {len(RUN.pairs)} pairs; summary numbers checked")
""")

md(r"""
## 1. The week at a glance

Your decisions this week, in your words:

| date | decision | your words |
|---|---|---|
| 7 Dec | prefer venues with a high acceptance rate | "主要是成功发表的要求，因此我会优先选择录取率高的会议" |
| 10 Dec | venue on hold until the experiments are mostly done | "投稿暂时可以不考虑，等实验差不多了再说" |
| 10 Dec | position A and the rewritten research question (tentative) | "1 暂定A，有需要我会在找你修改；2 符合，暂定这个，下次组会如果有修改的可以再说" |
| 10 Dec | release the kill test G1 (AFFO-30); generator v3 waits | "1 放行" · "3 暂时稍等" |
| 10 Dec | iPhone demo accepted | "相差不超过 2 cm确认误差不是很大" |
| 11 Dec | release MultiScan (AFFO-29) with the Hugging Face login already on the server; no token copied | "按第一种办法放行 AFFO-29" |
| 11 Dec | how results are shown: one example explained in full, not many small pictures side by side; every week's notebook sits with the others in `report/` | "明确且详细的讲好一个例子的visualization比很多个小图像并列要好得多" |
""")

code(r"""
# timeline of the week (issue dates from the platform and the commit log)
events = pd.DataFrame([
    ("iPhone AR demo v0 (AFFO-40)", "2026-12-04", "2026-12-10 23:59", "demo", "built 4 Dec, installed and accepted 10 Dec"),
    ("AR × affordance note, guidance stills", "2026-12-07", "2026-12-07 23:59", "analysis", "docs/mem/AR融合_..._2026-12-07.md"),
    ("Research question narrowed (tentative)", "2026-12-10", "2026-12-10 23:59", "decision", "position A; C1–C3"),
    ("Kill test G1 on RoboCasa (AFFO-30)", "2026-12-10 12:00", "2026-12-11 23:59", "experiment", "released 10 Dec; ran, delivered and accepted 11 Dec"),
    ("MultiScan scan pairs (AFFO-29)", "2026-12-11", "2026-12-11 23:59", "experiment", "accepted 11 Dec: 156 scan pairs, 397 changed parts"),
    ("G1 on MultiScan (AFFO-74)", "2026-12-11 12:00", "2026-12-13 23:59", "experiment", "released 11 Dec, running (bar to the end of the week)"),
    ("Approve stage 2 → 3 (AFFO-31)", "2026-12-11 12:00", "2026-12-13 23:59", "decision", "with you since 11 Dec"),
    ("DrawerMemory all in English (AFFO-69)", "2026-12-11", "2026-12-11 23:59", "demo", "waiting for your check on the phone"),
], columns=["what", "start", "end", "kind", "note"])
events["start"], events["end"] = pd.to_datetime(events["start"], format="ISO8601"), pd.to_datetime(events["end"], format="ISO8601")
colours = {"experiment": "#c8553d", "demo": "#4f81b0", "decision": "#6aa36f", "analysis": "#d9b44a"}
fig = px.timeline(events, x_start="start", x_end="end", y="what", color="kind", hover_data=["note"],
                  color_discrete_map=colours)
fig.update_yaxes(autorange="reversed", title=None)
fig.update_xaxes(range=["2026-12-04", "2026-12-14"], dtick=86400000, tickformat="%a %d", title=None)
fig.add_vline(x="2026-12-07", line=dict(color="#999", dash="dot"))
fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=30), plot_bgcolor="white",
                  title=dict(text="This week (dotted line: Monday 7 Dec)", x=0.01, font=dict(size=15)))
fig.show()
""")

md(r"""
## 2. The pipeline as it stands after G1

Colours say what this week's test used: green was computed, orange came from the simulator ("oracle"), grey is not
built. Red outlines mark the three contributions you fixed on 10 December. The ladder (C2) is the block G1 tested.
Everything it ran on was oracle, so the next tests change exactly those boxes: real rescans (MultiScan) and
estimated axes (stage 3).
""")

code(r"""
import io
from IPython.display import Image
buffer = io.BytesIO()
WP.figure().savefig(buffer, format="png", dpi=110)  # report.pipeline_flowchart switches matplotlib to Agg: show the PNG
display(Image(buffer.getvalue()))
""")
