# Cells of build_report_2026_12_07_week5.py, part 2 (section 2: one example, section 3: G1 on RoboCasa): run in
# order by that builder, with md() and code() in scope.

md(r"""
## 2 · 一个例子：再次来访时发生了什么（RoboCasa，第 85 对）

第一次来访建好记忆。第二次来访时有三处变化，记忆按"自由度最少的解释优先"逐个解释：
""")

code(r"""
VIEW = W3.load_view(ROOT, "pair_0085")
figure, EXPLAINED = WS.example_figure(VIEW, W3)
assert EXPLAINED == ["drawer: L1 slid 28.9 cm (truth 29.1 cm) ✓", "shaker: L2 moved 4.00 m (6-DoF) ✓",
                     "cucumber: L2 moved 3.92 m (6-DoF) ✗ truth: removed"], EXPLAINED
show(figure)
""")

md(r"""
**图 4** (a) 第一次来访后的记忆：橙色是门，蓝色是抽屉，紫色菱形是物体。(b) 第二次来访时相机看到的，圆圈标出三处变化。
(c) 解释阶梯给出的解释：蓝色是记忆里的位置，橙色是按解释移动后的位置，绿色是第二次来访的真值，箭头是解释出的运动。(d) 第 1 处的近景。

1. **抽屉：** L1，沿滑轨拉出 28.9 cm（真值 29.1 cm）✓
2. **调料瓶：** L2，整体搬动 4.00 m ✓
3. **黄瓜：** 其实被拿走了，阶梯却解释成"搬动 3.92 m" ✗（物体那一层的错误，不在 G1 的打分范围里）

## 3 · 关口 G1：仿真（RoboCasa）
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
**图 5**（200 对仿真来访，135 个状态变了的部件）(a) 状态变了的部件里，被正确解释的比例。虚线是 G1 线（外观三分 + 15 个点）。
(b)(c) 门和抽屉的状态误差累积分布，竖线是 G1 的中位数线，灰线是"记忆不更新"时的误差。
*上界 = 解释阶梯 + 真值配准，不是方法结果。

**结论：通过。**
- 归因 100% 对 18.5%，领先 +81.5 个点（95% 区间 +75.0 到 +87.4）。
- 状态误差中位数：门 0.5°，抽屉 0.6 cm。
- 但这是无噪声的仿真，只说明机制本身成立。
""")
