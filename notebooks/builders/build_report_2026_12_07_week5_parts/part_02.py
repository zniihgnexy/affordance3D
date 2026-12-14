# Cells of build_report_2026_12_07_week5.py, part 2 (section 2: one example, section 3: G1 on RoboCasa): run in
# order by that builder, with md() and code() in scope.

md(r"""
## 2 · One example: what happened between two visits (RoboCasa, pair 85)

The first visit builds the memory. At the second visit three things have changed; the memory explains each one, fewest degrees of freedom first:
""")

code(r"""
VIEW = W3.load_view(ROOT, "pair_0085")
figure, EXPLAINED = WS.example_figure(VIEW, W3)
assert EXPLAINED == ["drawer: L1 slid 28.9 cm (truth 29.1 cm) ✓", "shaker: L2 moved 4.00 m (6-DoF) ✓",
                     "cucumber: L2 moved 3.92 m (6-DoF) ✗ truth: removed"], EXPLAINED
show(figure)
""")

md(r"""
**Figure 4.** (a) The memory after visit 1: orange = doors, blue = drawers, purple diamonds = objects. (b) What the camera saw at visit 2; circles mark the three changes.
(c) The explanation ladder's answers: blue = where the memory had the unit, orange = the memory moved by the explanation, green = the truth at visit 2; arrows = the explained motion. (d) Change 1 close up.

1. **Drawer:** L1, slid 28.9 cm along its rail (truth 29.1 cm) ✓
2. **Shaker:** L2, moved 4.00 m as a whole ✓
3. **Cucumber:** it was taken away, but the ladder says "moved 3.92 m" ✗ (an object-level error; G1 scores parts only)

## 3 · Kill test G1: simulation (RoboCasa)
""")

code(r"""
N_SIM_PAIRS = len(list((ROOT / WS.STAGE2A / "pairs").glob("pair_*.json")))
assert N_SIM_PAIRS == 200
assert len(WS.state_errors(SIM, "ladder", "revolute")) == 98 and len(WS.state_errors(SIM, "ladder", "prismatic")) == 37
assert pct(SIM.summary["scenediff"]["attribution"]["generous"]["changed_parts"]) == 47.4
assert round(G1_SIM["margin_points"], 1) == 81.5
assert (round(G1_SIM["bootstrap"]["low"], 1), round(G1_SIM["bootstrap"]["high"], 1)) == (75.0, 87.4)
assert round(G1_SIM["revolute_median_deg"], 1) == 0.5 and round(G1_SIM["prismatic_median_cm"], 1) == 0.6
show(WS.robocasa_figure(SIM))
""")

md(r"""
**Figure 5** (200 simulated revisits, 135 parts whose state changed). (a) Share of the changed parts explained correctly. The dashed line is the G1 line (three-way + 15 points).
(b)(c) Cumulative state error for doors and drawers; the vertical line is G1's median line; grey = the error if the memory is not updated.
*Upper bound = the ladder plus true registration; not a method result.

**Verdict: pass.**
- Attribution 100% vs 18.5%, a lead of +81.5 points (95% interval +75.0 to +87.4).
- Median state error: doors 0.5°, drawers 0.6 cm.
- But this is noise-free simulation: it only shows that the mechanism works.
""")
