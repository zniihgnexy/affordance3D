# Cells of build_report_2026_12_07_week5.py, part 3 (section 4: G1 on MultiScan, section 5: the slot for the AR
# test video): run in order by that builder, with md() and code() in scope. The lead removed the next-steps section,
# the notes cell and the sources line from the draft on 14 December.

md(r"""
## 4 · Kill test G1: real rescans (MultiScan)

- **Data (stage 1b):** 156 scan pairs from 101 scenes; 1,655 of 1,860 parts matched across the two scans.
  397 of them changed state: 274 rotations (median 80°) and 123 translations (median 22.1 cm).
- **This test (stage 2b):** 7 misaligned pairs are left out by a rule written in advance, leaving 103 pairs: 376 changed parts and 1,115 unchanged parts.
- **Depth is rendered from each scan's own mesh, not taken from the sensor.** The differences between the two reconstructions and the dataset's alignment error remain; per-frame sensor noise does not.
""")

code(r"""
STATS, _ = multiscan_numbers(ROOT)
rot, tra = STATS["by_type"]["rotation"], STATS["by_type"]["translation"]
assert (STATS["scan_pairs"], STATS["scenes"], STATS["matched"], STATS["joints_in_scan_a"]) == (156, 101, 1655, 1860)
assert STATS["changed"] == 397 and (rot["changed"], tra["changed"]) == (274, 123)
assert rot["abs_change_quantiles"]["p50"] == 80.0 and round(tra["abs_change_quantiles"]["p50"], 1) == 22.1
COUNTS = REAL.summary["counts"]
assert (COUNTS["pairs"], COUNTS["changed_parts"], COUNTS["unchanged_parts"]) == (103, 376, 1115)
assert len(json.loads((ROOT / WS.STAGE2B / "summary.json").read_text())["misaligned_pairs"]) == 7
show(WS.multiscan_figure(SIM, REAL))
""")

md(r"""
**Figure 6.** (a) Attribution in simulation vs on real rescans. (b)(c) Cumulative state error for doors and drawers; the right edge means the part was deleted (infinite error).
(d) What the unchanged parts were called, for the ladder, the upper bound and "latest frame wins".

**Verdict: fail, on the drawer check only.**
- **Attribution:** 71.0% vs 18.4%, a lead of +52.7 points (95% interval +45.7 to +59.3) ✓
- **Doors:** median state error 8.2°, within 10° ✓
- **Drawers:** median state error 5.1 cm, above 3 cm ✗
  - The 71 drawers that are explained have a median error of only 2.4 cm.
  - The line is missed because 37 of the 110 drawers are not explained: 15 are deleted, the rest keep their old state.
- **The bigger problem is the parts that did not change (Figure 6d):** only 44% are called "unchanged".
  - The upper bound, with true registration, is almost the same, so the problem is not the ladder's own registration but the mismatch between two separate reconstructions.
  - The axis lines of unchanged parts are off by a median of 3.4 cm, more than the comparison tolerance (2 cm plus 1% of the distance).
""")

code(r"""
L = REAL.summary["ladder"]
assert pct(G1_REAL["accuracy"]) == 71.0 and pct(G1_REAL["rival_accuracy"]) == 18.4
assert (round(G1_REAL["bootstrap"]["low"], 1), round(G1_REAL["bootstrap"]["high"], 1)) == (45.7, 59.3)
assert round(G1_REAL["revolute_median_deg"], 1) == 8.2 and G1_REAL["checks"] == {
    "attribution_margin": True, "revolute_median": True, "prismatic_median": False}
att = L["state_error"]["prismatic_attributed"]
assert att["n"] == 71 and round(att["median"], 1) == 2.4
drawers = [u for m, u in REAL.units if m == "ladder" and u["gt"] == "part_state" and u["joint_type"] == "prismatic"]
missed = [u for u in drawers if u["generous"] != "part_state"]
assert len(drawers) == 110 and len(missed) == 37 and sum(u["generous"] == "removal" for u in missed) == 15
kept = WS.unchanged_counts(REAL, "ladder")
assert round(100 * kept["unchanged"] / sum(kept.values())) == 44
assert round(100 * STATS["alignment_residual_m"]["p50"], 1) == 3.4
evidence = json.loads((ROOT / WS.STAGE2B / "resolved_config.json").read_text())["config"]["evidence"]
assert (evidence["tol_abs_m"], evidence["tol_rel"]) == (0.02, 0.01)
""")

md(r"""
## 5 · AR test video

> 📹 **(AR test video)**

<!--
How to insert (either way):
1. In JupyterLab, drag the video file into this cell;
2. or replace the placeholder line above with: <video src="path-to-the-video-relative-to-this-notebook.mp4" controls width="720"></video>
Do not commit the video to the public repository (not in report/assets/ either); keep it local.
-->
""")
