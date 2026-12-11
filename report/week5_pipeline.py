"""The pipeline as it stands after the stage-2a kill test (11 December 2026), drawn with report.pipeline_flowchart.

Box colours describe the G1 run of this week: what was computed, what came from the simulator (ORACLE) and what is
not built yet. The red outlines and lines C1 to C3 are the contributions as the project lead fixed them on
10 December (tentative; docs/HANDOVER.md section 1.1).

    python -m report.week5_pipeline report/assets/week5/pipeline_after_g1.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from report.pipeline_flowchart import Arrow, Box, Contribution, Flowchart, draw

W, R = 4.5, 2.4  # rows: visit 1 (write), visit 2 (explain)
WIDE = 2.4

AFTER_G1 = Flowchart(
    title="Pipeline after the kill test G1 (11 Dec 2026): what the test used, and where the contributions lie",
    boxes=(
        Box("v1", 0.0, W, "Visit 1 video\nRGB + pose + depth\n(RoboCasa render)", "real"),
        Box("parts", 2.1, W, "W2  Part masks\ndoors, drawers,\nobjects", "oracle"),
        Box("mount", 4.2, W, "W4  Mounted on what\n(door panel,\ndrawer front)", "missing"),
        Box("afford", 6.3, W, "W5  Affordance per part\naxis, pivot, range,\nstate θ (world frame)", "oracle", "C1"),
        Box("memory", 8.4, W, "MEMORY\npoint cloud (1 cm) now,\nGaussian map later;\nparts with axis and θ", "real",
            fed_by_oracle=True, width=WIDE),
        Box("action", 11.2, W, "Action primitive\ntouch where, which way,\nhow far, which first", "oracle", "C3"),
        Box("ar", 13.4, W, "AR readout\nsim stills (truth);\niPhone v0 (markers)", "real"),
        Box("v2", 0.0, R, "Visit 2 video\nRGB + pose + depth", "real"),
        Box("locate", 2.1, R, "W7  Locate in the\nold memory\n(true poses now)", "oracle"),
        Box("residual", 4.2, R, "Residual\nwhat vanished,\nwhat appeared\n(see-through test)", "real",
            fed_by_oracle=True),
        Box("ladder", 6.3, R, "Explanation ladder\nL1 along the joint\n→ L2 6-DoF move\n→ L3 add / remove", "real",
            "C2", fed_by_oracle=True),
        Box("write", 8.4, R, "Write the new θ\n(+ state history:\nnot built)", "real", fed_by_oracle=True, width=WIDE),
        Box("bmodule", 11.2, R, "B  Joint evidence\nshared with sibling\nparts", "missing", "C2"),
        Box("robot", 13.4, R, "Robot\n(scripted, optional)", "missing"),
    ),
    arrows=(
        Arrow("v1", "parts"), Arrow("parts", "mount"), Arrow("mount", "afford"), Arrow("afford", "memory"),
        Arrow("memory", "action"), Arrow("action", "ar"), Arrow("action", "robot", dashed=True, via_y=4.1),
        Arrow("v2", "locate"), Arrow("locate", "residual"), Arrow("residual", "ladder"), Arrow("ladder", "write"),
        Arrow("write", "bmodule", dashed=True),
    ),
    contributions=(
        Contribution("C1", "Representation: a part-level, state-parameterised affordance memory (axis, range and "
                     "the state θ as numbers, so any state can be drawn)",
                     "Used as the ladder's memory this week, with axes and θ taken from the simulator (ORACLE).",
                     "built; estimated axes not tested"),
        Contribution("C2", "Inference (main): explain what changed between visits with affordance, simplest first "
                     "(joint, then 6-DoF move, then add/remove)",
                     "G1 on RoboCasa, 200 pairs: 135 of 135 changed parts explained, against 18.5% for the "
                     "appearance three-way split; median θ error 0.5° and 0.6 cm.\nWith true parts, axes, poses "
                     "and noise-free depth the step is saturated: it shows the mechanism, not yet the paper.",
                     "mechanism shown; MultiScan and estimated axes pending"),
        Contribution("C3", "Readout and evaluation: one action primitive for AR and robots, scored geometrically "
                     "without a user study",
                     "AR stills drawn from simulator truth; the iPhone demo reads a drawer's opening within 2 cm of "
                     "a tape measure (printed markers).\nThe guidance scorer is written but has not been run.",
                     "illustration only"),
    ),
    lanes=((W + 1.45, "VISIT 1: write the memory (once per room)"),
           (R + 1.4, "VISIT 2: explain what changed (each revisit)")),
    notes=((6.3, R - 0.12, "tested 11 Dec: G1 passed on RoboCasa\n(true parts, axes and poses)"),),
    hints=((4.2, R - 0.12, "old memory against new depth"),
           (11.2, R - 0.12, "would feed shared axes back to W5")),
    footer="Colours describe this week's G1 run. The question head (free-text answers) is not drawn: not built. "
           "C1 to C3 as fixed on 10 Dec (tentative).",
    contribution_label="red: contribution (10 Dec, tentative)",
    panel_title="Contributions and the state of their evidence on 11 Dec 2026; [brackets] = how far the evidence goes",
)


def figure() -> plt.Figure:
    fig = draw(AFTER_G1)
    axis = fig.axes[0]
    centre = 8.4 + WIDE / 2  # write -> memory: straight up (the flowchart's own arrows only go right or down)
    axis.annotate("", xy=(centre, W - 0.05), xytext=(centre, R + 1.15 + 0.05),
                  arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 1.2})
    return fig


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    figure().savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
