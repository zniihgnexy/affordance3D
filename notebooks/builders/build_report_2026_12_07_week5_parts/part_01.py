# Cells of build_report_2026_12_07_week5.py, part 1 (title, key points, setup, section 1: research question and
# scope): run in order by that builder, with md() and code() in scope.

md(r"""
# 第 5 周周报 · 12 月 7 日至 13 日 · 用 affordance 记忆解释"再次来访时发生了什么"

*中文草稿（12-14 组会）。修改定稿后再统一译成英文。图里的标注是英文短词，说明在每张图下面。*

**本周要点**
1. **研究问题和项目范围定了（§1，本周重点）。** 只看被动的多次来访视频，记住"部件能怎么动"，把没看到过程的变化解释成部件状态的改变。
2. **一个例子（§2）。** 再次来访时，抽屉被解释成"沿滑轨拉出 28.9 cm"（真值 29.1 cm），而不是"消失加出现"。
3. **关口 G1 在仿真上通过（§3）。** 状态变了的门和抽屉 100% 解释对，外观三分（GEMS 式）只有 18.5%。
4. **G1 在真实重扫上差一项（§4）。** 归因仍领先 +52.7 个点，但抽屉状态误差中位数 5.1 cm，超过 3 cm 的线。
5. **AR 测试视频（§6）。**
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
## 1 · 研究问题与项目范围

### 1.1 大图景

- **视频理解看到的是语义：** "这是一个抽屉"。**动作需要的是三维和可动性：** 抽屉往哪拉、现在拉开了多少。
- **完整三维重建**能给出这些，但它存下每一个表面、每次来访都要重来，绝大部分和动作无关。
- **我们的想法：只存"能动的东西，以及它能怎么动"。** 每个门和抽屉存成一个关节（轴、范围、当前状态 θ），物体存成可整体搬动的刚体。
- 这样，再次来访时的变化可以直接读成"**哪个部件的 θ 变了多少**"；这个 θ 也直接给出动作（往哪推、推多远）。
- 使用场景：家里的使用指导和无障碍辅助为主，家用机器人为辅。
""")

code(r"""
show(WS.concept_figure())
""")

md(r"""
**图 1（示意）** (a) 完整重建：每次来访存下所有表面。(b) affordance 记忆：只存可动部件的轴、范围和状态 θ，物体存成 6 自由度刚体。
(c) 再次来访：抽屉被拉开了。记忆把它解释成"沿滑轨滑动"（θ 变了），而不是"抽屉消失，又出现一个新盒子"。

### 1.2 为什么选这个问题

- **动作层面的理解分三层**（11-25 调研）：
  - 第 1 层，**操作哪个部件**：已经很挤；
  - 第 2 层，**它怎么动**：2026 年中起基本被 PhysGraph 等占住；
  - 第 3 层，**它现在是什么状态、两次来访之间什么被动过**：还空着。
- **再看变化的证据从哪来：**
  - 机器人一侧要自己动手（PhysVLMM、MessyMem、Ditto in the House），或者看人操作（MoMa-SG、Pandora）；
  - 被动观看一侧（SceneDiff、GEMS、VSCD）只分"增、删、搬"。
- **"被动观看 + 部件状态"这个角落没找到同样的工作**（11-30 约 6 次针对性检索）。
""")

code(r"""
show(WS.landscape_figure())
""")

md(r"""
**图 2** (a) 动作层面理解的三层，以及每层已有的工作。第 1、2 层的数字取自各自论文的主表；"ours 24.9"是我们 11 月在 SceneFun3D 上的早期结果。
(b) 近邻工作的位置。横轴是变化的证据从哪来，纵轴是"变化"被表示成什么。位置按阅读笔记定性摆放，不是测出来的。

### 1.3 哪些工作启发了我们

| 工作 | 它做了什么 | 我们从它拿了什么 / 它停在哪里 |
|---|---|---|
| **PAM**（2610.21211） | 文字状态机记忆，记"什么时候帮、帮什么" | 启发了"action 的 4D 记忆"：记忆要随时间更新 |
| **GEMS**（2610.33158） | 高斯记忆，再次来访时只更新变了的区域 | 借鉴"只更新变化"；它只到物体一层，我们的外观三分基线就是复现它 |
| **SceneDiff**（2512.16908） | 两段视频对比，不训练 | 变化只有增、删、搬，没有"开合" |
| **PhysGraph**（2606.08655） | 不训练、整屋、存部件怎么动 | 第 2 层它已经做了；"怎么动"在我们这里只是前置模块和一张副表（和它对比） |
| **PhysVLMM**（2610.40539） | 部件的类别先验、关节证据、按组传播 | 证据来自机器人自己拉；我们把这三点降为模块 B，证据换成被动观测 |
| **MessyMem**（2609.15976） | 机器人动手前后对比，记"开了 / 关了" | 状态是词，而且要自己动手；我们的状态是数值 θ，来自被动观测 |

### 1.4 研究问题与贡献（12-10 暂定）

> **研究问题：** 只看被动的多次来访视频，存下"部件能怎么动"的记忆，能否把没看到过程的场景变化正确解释为部件状态的改变（而不是"消失加出现"），并由此直接算出几何上正确的动作？

- **RQ1 解释（核心）：** 变化能不能正确归到部件状态上？由关口 G1 判。
- **RQ2 动作的几何：** 接触点、方向、幅度、先后顺序。
- **RQ3 多次来访：** 来访次数增加时，误差会不会下降。
""")

code(r"""
show(WS.pipeline_figure())
""")

md(r"""
**图 3** pipeline，红框是三条贡献。**C1** 部件级、以状态为参数的记忆。
**C2（主贡献）** 用这份记忆解释变化，按"部件沿关节动 → 物体被搬动 → 增加或移除"的顺序尝试，自由度越少越优先。
**C3** 从更新后的记忆读出动作（碰哪里、往哪个方向、动多少），交给 AR 或机器人。

### 1.5 项目范围

| 做 | 不做 |
|---|---|
| 家庭室内的门、抽屉（转动和平移关节），以及可搬动的物体 | 机器人控制和策略训练（属于另一个仓库） |
| 被动的多次来访 RGB-D 视频（带位姿） | 需要看到人手或机器人操作过程的设定 |
| 部件状态的读出、变化的解释，以及由此算出的动作 | 把 AR 系统本身当研究对象（AR 只是读出端） |
| 数据：RoboCasa 仿真（精确真值），MultiScan 真实重扫（部件状态真值） | 完整的稠密重建；用户研究 |

**关口 G1**（11-30 事先写死）：在状态变了的部件上，归因准确率比外观三分至少高 15 个点，状态误差中位数门 ≤ 10°、抽屉 ≤ 3 cm。
这一步先给真值部件和真值轴，只检验"解释"这个机制本身。
""")

code(r"""
assert SIM.g1_rule == REAL.g1_rule == {"method": "ladder", "compared_to": "triad", "reading": "generous",
                                       "attribution_margin_points": 15, "revolute_median_deg": 10,
                                       "prismatic_median_cm": 3}
""")
