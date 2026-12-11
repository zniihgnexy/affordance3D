# Cells of build_report_2026_12_07_week5.py, part 3 (points 4 and 5, notes, sources): run in order by that builder,
# with md() and code() in scope.

md(r"""
## 4 · Kill test G1 passes in simulation (11 Dec)

**Test:** 200 revisits of simulated kitchens, with 135 doors and drawers changed. **Score:** the share each method
explains as "this part moved on its joint".
- **Ours: 100%.** The rival fixed before the run (appearance-based, GEMS-style): 18.5%. Needed +15 points; got +81.5.
- **How open, after the update:** off by a median 0.5° for doors and 0.6 cm for drawers.
- **Caveat:** easy by design (true parts, true axes, perfect depth). It shows the mechanism works, not yet the paper.
""")

code(r"""
WR.g1_figure(RUN, show_strict=False).show()
""")

md(r"""
## 5 · Next: real rescans (MultiScan)

Real rooms scanned more than once, with doors and drawers labelled.
- **Ready:** 156 scan pairs with 397 parts that changed state (hand check: 30 of 30 right).
- **Catch:** the labels themselves are noisy. On the typical door below, the label says it turned 37° and the scan
  says 29.6°: a 7.4° gap, three quarters of our 10° pass line.
- **Next:** the same test on these pairs (AFFO-74), then estimated axes instead of true ones (stage 3).
""")

code(r"""
ms, mesh = WR.multiscan_numbers(ROOT)
line_deg = json.loads((ROOT / WR.MULTISCAN / "resolved_config.json").read_text())["config"]["state"]["mesh_tolerance"]["rotation_deg"]
door = WR.median_door(mesh)  # the median-error door of the hand check, picked by rule
WR.door_figure(door, line_deg).show()
verdict = json.loads((ROOT / WR.MULTISCAN / "check_verdict.json").read_text())
assert (ms["scan_pairs"], ms["changed"], verdict["rows"], verdict["right"], line_deg) == (156, 397, 30, 30, 10)
assert (door["delta_readable"], round(door["measured_readable"], 1), round(abs(door["error_readable"]), 1)) == (37.0, 29.6, 7.4)
assert abs(door["error_readable"]) == mesh["summary"]["rotation_changed"]["abs_error_readable"]["p50"]
""")

md(r"""
## ✏️ Your notes

(Write here. Before the next rebuild, anything written here is carried into the builder.)
""")

md(r"""
<small>Every number above is checked in the hidden code cells against the run files: `runs/stage2/ladder_gt_v1/` (G1)
and `runs/stage1/multiscan_pairs_v1/` (MultiScan). Full write-up: `docs/mem/stage2a_results_ladder_gt_v1_2026-12-11.md`.
The longer version of this notebook (all charts, AR stills, iPhone model) is commit `3350fee`.</small>
""")
