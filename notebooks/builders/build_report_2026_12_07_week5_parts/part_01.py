# Cells of build_report_2026_12_07_week5.py, part 1 (title, key points, setup, section 1: research question and
# scope): run in order by that builder, with md() and code() in scope.

md(r"""
# Week 5 · 7–13 Dec 2026 · Explaining a revisit with an affordance memory

*Group meeting of 14 Dec. Each figure is a row of small panels; its caption is underneath.*

**This week**
1. **Research question and scope fixed (§1, the main point this week).** From passive revisit videos alone, remember how each part can move, and explain an unseen change as a change of that part's state.
2. **One example (§2).** On the revisit, a drawer is explained as "slid 28.9 cm along its rail" (truth 29.1 cm), not as "gone, plus something new".
3. **Kill test G1 passes in simulation (§3).** 100% of the changed doors and drawers are explained correctly; the appearance three-way split (GEMS-style) gets 18.5%.
4. **On real rescans G1 misses one check (§4).** Attribution still leads by +52.7 points, but the median drawer error is 5.1 cm, above the 3 cm line.
5. **AR test video (§5).**
""")

code(r"""
# setup, and checks of every number quoted in the text (nothing here is shown)
import io
import json
import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "affordance3d").is_dir())  # run from inside the repository
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

from report import week5_scene3d as W3
from report import week5_static as WS
from report.week5_results import multiscan_numbers


def show(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180)
    plt.close(fig)
    display(Image(buffer.getvalue(), retina=True))


def pct(x):
    return round(100 * x, 1)


SIM = WS.load_result(ROOT, WS.STAGE2A)      # stage 2a, RoboCasa (AFFO-30)
REAL = WS.load_result(ROOT, WS.STAGE2B)     # stage 2b, MultiScan, main version (AFFO-74)
G1_SIM, G1_REAL = SIM.summary["g1"], REAL.summary["g1"]
assert pct(G1_SIM["accuracy"]) == 100.0 and pct(G1_SIM["rival_accuracy"]) == 18.5 and G1_SIM["pass"]
assert round(G1_REAL["margin_points"], 1) == 52.7 and round(G1_REAL["prismatic_median_cm"], 1) == 5.1
assert SIM.g1_rule["prismatic_median_cm"] == REAL.g1_rule["prismatic_median_cm"] == 3 and not G1_REAL["pass"]
""")

md(r"""
## 1 · Research question and project scope

### 1.1 The big picture

- **Video understanding sees semantics:** "this is a drawer". **An action needs 3D and motion:** which way the drawer pulls, and how far it is open now.
- **A full 3D reconstruction** gives this, but it stores every surface and starts over at every visit. Most of it has nothing to do with the action.
- **Our idea: store only what can move, and how it moves.** Each door and drawer is kept as a joint (axis, range, current state θ); each object as a rigid body that can be moved as a whole.
- A change at the next visit then reads directly as "**which part's θ changed, and by how much**". The same θ gives the action (which way to push, and how far).
- Use case: guidance at home and accessibility first; home robots second.
""")

code(r"""
show(WS.concept_figure())
""")

md(r"""
**Figure 1 (schematic).** (a) Full reconstruction: every surface is stored at every visit. (b) Affordance memory: only the axis, range and state θ of each movable part; objects are rigid bodies with 6 degrees of freedom.
(c) Revisit: the drawer has been pulled out. The memory explains it as "slid along its rail" (θ changed), not as "the drawer vanished and a new box appeared".

### 1.2 Why this question

- **Action-level understanding has three layers** (survey of 25 Nov):
  - layer 1, **which part to act on**: crowded;
  - layer 2, **how it moves**: mostly taken since mid-2026 (PhysGraph and others);
  - layer 3, **what state it is in now, and what was moved between visits**: still open.
- **Where the evidence of a change comes from:**
  - robot-side work has to act itself (PhysVLMM, MessyMem, Ditto in the House) or watch a person act (MoMa-SG, Pandora);
  - work on passive viewing (SceneDiff, GEMS, VSCD) only tells added, removed and moved apart.
- **We found no work in the corner "passive viewing + part state"** (about 6 targeted searches, 30 Nov).
""")

code(r"""
show(WS.landscape_figure())
""")

md(r"""
**Figure 2.** (a) The three layers of action-level understanding, and the works already in each. Numbers in layers 1 and 2 are from each paper's main table; "ours 24.9" is our early result on SceneFun3D in November.
(b) Where the nearest works sit. Across: where the evidence of a change comes from; up: what a "change" is represented as. Positions are placed by hand from our reading notes, not measured.

### 1.3 Works that inspired this

| Work | What it does | What we took / where it stops |
|---|---|---|
| **PAM** (2610.21211) | A text state-machine memory of "when to help, and with what" | Inspired the "4D memory of actions": the memory has to update over time |
| **GEMS** (2610.33158) | A Gaussian memory that, on a revisit, updates only the regions that changed | We took "update only what changed"; it stops at objects. Our appearance three-way baseline reproduces it |
| **SceneDiff** (2512.16908) | Compares two videos, no training | Changes are only added, removed, moved; no opening or closing |
| **PhysGraph** (2606.08655) | No training, whole room, stores how parts move | It already covers layer 2; for us "how it moves" is only a front-end module and a side table (compared with it) |
| **PhysVLMM** (2610.40539) | Category priors for parts, joint evidence, propagation within groups | Its evidence comes from the robot pulling; we keep these three as module B, with evidence from passive viewing |
| **MessyMem** (2609.15976) | Compares before and after the robot's own action; records "opened / closed" | The state is a word, and the robot must act; our state is a number θ, from passive viewing |

### 1.4 Research question and contributions (tentative, 10 Dec)

> **Research question:** from passive revisit videos alone, with a memory of how each part can move, can an unseen scene change be explained correctly as a change of a part's state (rather than "gone, plus new"), and can a geometrically correct action be computed from it directly?

- **RQ1 Explanation (core):** is a change attributed to the right part state? Judged by kill test G1.
- **RQ2 Action geometry:** contact point, direction, amount, order.
- **RQ3 More visits:** does the error drop as the number of visits grows?
""")

code(r"""
show(WS.pipeline_figure())
""")

md(r"""
**Figure 3.** The pipeline; red boxes are the three contributions. **C1** a part-level memory parameterised by state.
**C2 (main)** explain a change with this memory, trying "part moved on its joint → object moved → added or removed" in that order, fewest degrees of freedom first.
**C3** read the action out of the updated memory (where to touch, which way, how far) and hand it to AR or a robot.

### 1.5 Project scope

| In scope | Out of scope |
|---|---|
| Doors and drawers at home (revolute and prismatic joints), and objects that can be moved | Robot control and policy training (another repository) |
| Passive revisit RGB-D videos with camera poses | Settings that need to see a hand or a robot doing the change |
| Reading part states, explaining changes, and the actions computed from them | The AR system itself as the subject (AR only reads the memory out) |
| Data: RoboCasa simulation (exact truth), MultiScan real rescans (part-state truth) | Full dense reconstruction; user studies |

**Kill test G1** (fixed in advance on 30 Nov): on parts whose state changed, attribution beats the appearance three-way split by at least 15 points, and the median state error is ≤ 10° for doors and ≤ 3 cm for drawers.
This step is given the true parts and true axes, so it tests only the explanation mechanism itself.
""")

code(r"""
assert SIM.g1_rule == REAL.g1_rule == {"method": "ladder", "compared_to": "triad", "reading": "generous",
                                       "attribution_margin_points": 15, "revolute_median_deg": 10,
                                       "prismatic_median_cm": 3}
""")
