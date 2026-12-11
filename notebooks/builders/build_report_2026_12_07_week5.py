"""Generate report/week5_2026-12-07_to_12-13.ipynb: the one notebook of week 5 (Monday 7 to Sunday 13 December,
London time), used by the project lead in the group meeting next to the live AR demo. English, at most five core
points, each a plain sentence or two and one figure (the lead's rules of 11 December, docs/HANDOVER.md section 10).

It reads only files that already exist (no method is run, CPU only):
  - runs/stage2/ladder_gt_v1/ (summary.json, pairs/*.json, resolved_config.json): the kill test G1 of AFFO-30
  - runs/stage1/robocasa_revisits_v2/pairs/pair_0085: depth, colour, masks and poses for the two 3D views
  - runs/stage1/multiscan_pairs_v1/ (stats.json, state_mesh_check.json, check_verdict.json): stage 1b of AFFO-29
Every number quoted in a text cell is checked against those files in a hidden code cell (assert). Plot code is in
report/week5_scene3d.py, week5_results.py and week5_pipeline.py. The longer version (all G1 charts, the AR stills,
the iPhone model; report/week5_media.py) is commit 3350fee.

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
