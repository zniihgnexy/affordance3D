"""Generate report/week5_2026-12-07_to_12-13.ipynb: the one notebook of week 5 (Monday 7 to Sunday 13 December,
London time), used by the project lead in the group meeting of 14 December, next to the AR demo.

This version is a Chinese draft (the lead's request of 14 December): figures are rows of small panels with the
caption under them; a section of its own on the research question and the project scope (big picture, why this
question, which works inspired it); a slot at the end for the lead's AR test video; text kept to the core. After the
lead's edits it is translated to English as a whole. Labels inside the figures are short English, so only the
markdown changes then.

It reads only files that already exist (no method is run, CPU only):
  - runs/stage2/ladder_gt_v1/ (summary.json, pairs/*.json, resolved_config.json): G1 on RoboCasa (AFFO-30)
  - runs/stage1/robocasa_revisits_v2/pairs/pair_0085: depth, colour, masks and poses of the example
  - runs/stage1/multiscan_pairs_v1/stats.json: the MultiScan scan pairs of stage 1b (AFFO-29)
  - runs/stage2/ladder_gt_multiscan_v1/ (summary.json, pairs/*.json, resolved_config.json): G1 on MultiScan (AFFO-74)
Every number quoted in a text cell is checked against those files in a hidden code cell (assert). Plot code is in
report/week5_static.py (matplotlib); the example is loaded with report/week5_scene3d.py. The English five-point
version of 11 December is commit 2d1ccf2; the long version with interactive 3D views is commit 3350fee.

    python notebooks/builders/build_report_2026_12_07_week5.py report/week5_2026-12-07_to_12-13.ipynb
    jupyter nbconvert --to notebook --execute --inplace report/week5_2026-12-07_to_12-13.ipynb
"""

import sys
from pathlib import Path

import nbformat as nbf

OUT_PATH = Path(sys.argv[1])
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str, hidden: bool = True) -> None:
    cell = nbf.v4.new_code_cell(text.strip())
    if hidden:
        cell.metadata["jupyter"] = {"source_hidden": True}
    cells.append(cell)


# The cells live in build_report_2026_12_07_week5_parts/part_NN.py (each under 500 lines); they run here in order, in
# this module's namespace, exactly as if they were part of this file.
for _part in sorted((Path(__file__).parent / "build_report_2026_12_07_week5_parts").glob("part_*.py")):
    exec(compile(_part.read_text(encoding="utf-8"), str(_part), "exec"), globals())

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
notebook.metadata["language_info"] = {"name": "python"}
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUT_PATH)
print("wrote", OUT_PATH, "with", len(cells), "cells")
