# Cells of build_report_2026_12_07_week5.py, part 2 (points 2 and 3: the running example, RoboCasa pair 85): run in
# order by that builder, with md() and code() in scope.

md(r"""
## 2 · What the memory stores

The running example: one simulated kitchen (RoboCasa), visited twice. This is the memory after visit 1.
- **Orange:** doors, with hinge axis and swing range.
- **Blue:** drawers, with slide direction and range.
- **Purple:** objects, free to move anywhere.

Hover over an axis to see its state θ (how open it is). θ is a number, so the memory can check it against any later
visit. The coloured points are only background.
""")

code(r"""
VIEW_85 = W3.load_view(ROOT, "pair_0085")
W3.memory_figure(VIEW_85, "The memory after visit 1: parts as joints (axis, range, θ), points only as background").show()
""")

md(r"""
## 3 · How a revisit is explained

The same kitchen at visit 2. For each thing, the memory tries the simplest story first:
**L1** moved along its joint (1 number) → **L2** moved freely (6 numbers) → **L3** added or removed.
- **Blue:** before. **Orange:** moved by our explanation. **Green:** where it really is. Orange on green = correct.
- **Drawer:** L1, slid 28.9 cm (truth 29.1 cm) ✓. **Shaker:** L2, moved 4.0 m ✓.
- **Cucumber:** removed, but read as moved onto a similar-sized new object ✗. Most remaining errors are objects
  like this one, not doors or drawers.
""")

code(r"""
W3.revisit_figure(VIEW_85, "Visit 2: each change, explained by the simplest motion (✓/✗ against the truth)").show()
units = {u["name"]: u for u in PAIRS["pair_0085"]["methods"]["ladder"]["units"]}
drawer, shaker, cucumber = units["stack_1_island_group_1_1_slidejoint"], units["obj_00"], units["obj_03"]
assert (drawer["via"], round(abs(drawer["delta"]) * 100, 1), round(abs(drawer["gt_delta"]) * 100, 1)) == ("L1", 28.9, 29.1)
assert (shaker["via"], shaker["gt"], shaker["generous"]) == ("L2", "moved", "moved")
assert (cucumber["gt"], cucumber["generous"]) == ("removal", "moved")
tree = WR.error_tree(RUN)
object_errors = sum(n for b in tree for leaf, n in tree[b].items() if not leaf.startswith("unchanged"))
assert sum(sum(v.values()) for v in tree.values()) == 27 and object_errors == 22  # most remaining errors are objects
""")
