# Cells of build_report_2026_12_07_week5.py, part 3 (section 4: G1 on MultiScan, section 5: next steps, section 6:
# the slot for the AR test video, notes, sources): run in order by that builder, with md() and code() in scope.

md(r"""
## 4 · 关口 G1：真实重扫（MultiScan）

- **数据（阶段 1b）：** 156 对扫描、101 个场景；1,860 个部件里 1,655 个能跨扫描配上。
  其中 397 个状态变了：274 个转动（中位 80°），123 个平移（中位 22.1 cm）。
- **本次（阶段 2b）：** 按事先写的规则去掉 7 对错位的扫描，用 103 对，共 376 个变了的部件、1,115 个没变的部件。
- **深度由每次扫描自己的网格渲染，不是传感器深度。** 两次重建之间的差别、数据集自带的对齐误差都还在，单帧的传感器噪声没有包括。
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
**图 6** (a) 仿真和真实重扫的归因对比。(b)(c) 门和抽屉的状态误差累积分布。右边缘表示部件被删掉了，误差算无穷大。
(d) 没变的部件被判成了什么，比较解释阶梯、上界和"最新一帧说了算"三种方法。

**结论：没通过，只差抽屉这一项。**
- **归因：** 71.0% 对 18.4%，领先 +52.7 个点（95% 区间 +45.7 到 +59.3）✓
- **门：** 状态误差中位数 8.2°，在 10° 以内 ✓
- **抽屉：** 状态误差中位数 5.1 cm，超过 3 cm ✗
  - 解释出来的 71 个抽屉，中位误差只有 2.4 cm。
  - 超线是因为 110 个抽屉里有 37 个没解释出来：15 个被删掉，其余保持旧状态。
- **更大的问题在没变的部件上（图 6d）：** 只有 44% 被判成"没变"。
  - 给了真值配准的上界几乎一样，所以问题不在阶梯自己的配准，而在两次独立重建之间对不齐。
  - 没变部件的轴线错位中位 3.4 cm，大于比较时的容差（2 cm 加距离的 1%）。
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
## 5 · 下一步（组会后定）

- **G1 两半结论不一致：** 仿真通过，真实重扫差抽屉一项；而且问题主要出在"没变的被判成变了"。
- **候选（都只用 CPU）：**
  1. 用 46 对没有变化的扫描对，校准"两次扫描之间"的容差，只针对没变部件的误判；
  2. 每对扫描先在静态背景上做一次精配准，再比较；
  3. 逐个查 63 个被删掉的变了的部件，看新状态为什么解释不了消失的点。
- **建议：** 先做 1 和 3，再重判 G1，然后再决定是否进入阶段 3（换成估计出的部件和轴）。
""")

code(r"""
assert STATS["scan_pairs"] - STATS["pairs_with_a_change"] == 46
part_row = REAL.summary["ladder"]["attribution"]["generous"]["confusion"]["part_state"]
assert part_row["removal"] == 63
""")

md(r"""
## 6 · AR 测试视频

> 📹 **（在这里插入 AR 测试视频）**
>
> 说明：（一句话写演示的场景和看点）

<!--
插入方法（任选一种）：
1. 在 JupyterLab 里把视频文件拖进这个单元格；
2. 或者把上面的占位行换成：<video src="视频文件相对本 notebook 的路径.mp4" controls width="720"></video>
注意：视频不要提交进公开仓库（report/assets/ 也不行），放在本地即可。
-->
""")

md(r"""
## ✏️ 批注

（组会上的问题和修改意见写在这里。）
""")

md(r"""
<sub>数据：阶段 2a `runs/stage2/ladder_gt_v1`（AFFO-30）；阶段 1b `runs/stage1/multiscan_pairs_v1`（AFFO-29）；
阶段 2b `runs/stage2/ladder_gt_multiscan_v1`（AFFO-74，预登记 `dcfec7a`，结果文档 `docs/mem/stage2b_results_ladder_gt_multiscan_v1_2026-12-14.md`）。
文中每个数字都在隐藏的代码单元里对着这些文件核对过。英文的 5 点版本在 `2d1ccf2`，长版本在 `3350fee`。</sub>
""")
