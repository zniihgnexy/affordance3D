# 本机可交互的模拟 AR 演示（Mac，issue AFFO-38）

**效果示意，不是方法结果。** 画面上的每个框、箭头、数值都直接取自仿真真值（阶段 1a 的 `meta.json`），窗口和录屏的右上角一直写着 "Illustration: simulator ground truth, not method output"（`docs/HANDOVER.md` 9.4 节）。

在 Mac 上打开一个窗口，走进阶段 1a 的一个 RoboCasa 厨房（`pair_0085`，另有 `pair_0092`），按 V 在"上次来访"和"现在"之间切换，看哪里变了。

## 启动

在仓库根目录：

```bash
bash scripts/local/ar_sim.sh --pair pair_0085
```

启动时重建厨房，约 5 到 15 秒，然后出现 1280×720 的窗口。另一个场景：`--pair pair_0092`。

| 键 | 作用 |
| --- | --- |
| W / A / S / D | 前 / 左 / 后 / 右走 |
| Q / E | 下降 / 上升 |
| 按住 Shift | 走得快（3 倍） |
| 按住鼠标左键拖动 | 转视角 |
| V | 在"上次来访（visit 1）"和"现在（visit 2）"之间切换 |
| H | 显示 / 隐藏叠加层（右上角的"效果示意"字样不隐藏） |
| R | 回到起始视角 |
| Esc | 退出 |

屏幕左下角一直有键位提示，左上角写着现在显示的是哪一次来访。

## 画面上有什么

| 颜色 | 含义 |
| --- | --- |
| 橙色 | 门或抽屉被动过：框住它，箭头从上次的位置指到现在的位置，标签如 "Drawer: closed -> opened 29 cm" |
| 蓝色 | 东西挪了位置：框住现在的位置，弧形箭头从旧位置指过来；"现在"里旧位置有淡框和 "was here" |
| 粉色 | 东西不见了：上次所在的位置 |
| 绿色 | 新出现的东西 |
| 灰色 | 两次都开着、没有变的门或抽屉："open, unchanged" |

`pair_0085` 上：岛台最下层抽屉拉开 29 cm（真值 29.09 cm），调料瓶从后排台面挪到岛台上（4.0 m，真值 4.0005 m），黄瓜不见了，洗碗机门和一个抽屉两次都开着、没变。`pair_0092` 上：右侧一个矮柜门打开 68 度（真值 67.5 度），台面上多了一块冰，一个柜门和烤箱门两次都开着、没变。左上角按同样颜色列出全部变化，标签离开画面时以这份列表为准。MuJoCo 的字体只有 ASCII，所以箭头写成 "->"。

## 第一次使用前：建环境、下载素材（一次性）

```bash
AFFORDANCE3D_SSH_HOST=<服务器在本机 ssh 配置里的别名> bash envs/local/setup_ar_sim_env.sh
```

依次做五步（env、sources、assets、pairs、objects），每步可以单独重跑（`... setup_ar_sim_env.sh assets` 等），做完的部分会跳过，下载中断会续传：

1. `env`：新建 conda 环境 `affordance3d-arsim`（Python 3.11，`envs/local/requirements-arsim.txt`）。不碰别的环境。
2. `sources`：robosuite 和 RoboCasa 的源码，固定在服务器生成阶段 1a 数据时用的提交（robosuite 1.5.2 `5ce6643`，RoboCasa 1.0.1 `7bfc60c`），MuJoCo 3.3.1。
3. `assets`：从 RoboCasa 官方链接下载纹理、厨房固定件、objaverse 和 lightwheel 两个物体库，约 3.9 GB 压缩包，解压后约 9.4 GB。物体库要完整：RoboCasa 从库里抽物体，抽取会推进随机数，而随机数决定烤面包机、咖啡机等摆在哪里；只放几个物体时这两台机器会偏 0.2 到 0.5 m。
4. `pairs`：从服务器只拷小文件：`meta.json`、两次来访的 `cameras.json`，和重建核对用的 8 帧原图（两个 pair 共约 4.3 MB）。
5. `objects`：厨房风格用到的几张 AI 生成纹理，按 HTTP 区间只读需要的文件（两种风格共 20 张，约 30 MB，不下 1.2 GB 的整包），并核对 pair 和风格用到的物体模型都在。

全部放在仓库外面的 `~/affordance3d_arsim/`（可用 `AFFORDANCE3D_ARSIM_HOME` 改），共约 10 GB。2026-12-04 在这台 Mac 上实际用时约 50 分钟，几乎都是下载（Box 合计约 2 MB/s）。

## 其他模式

```bash
bash scripts/local/ar_sim.sh --pair pair_0085 --mode check    # 重建核对
bash scripts/local/ar_sim.sh --pair pair_0085 --mode record   # 按固定路线离屏录 MP4
bash scripts/local/ar_sim.sh --pair pair_0085 --mode fps      # 在窗口里按同一路线跑，测帧率
```

结果写在 `runs/report_media/ar_sim_v1/pair_0085/`（不进 git），连同解析后的配置和提交号。路线、分辨率、阴影和反射等设置都在 `configs/report/ar_sim.yaml`，改了设置要换配置名。

## 动作指引静帧（效果示意）

在"现在"（visit 2）的视图上画三种动作指引：
- 把岛台抽屉推回去，推 29 cm，虚线框是关上时的位置。
- 调料瓶现在在哪，它被挪了 4.0 m。
- 把柜门关上，绕合页转 68°。

所有点和数值取自仿真真值，每张图右上角写着 "Illustration: simulator ground truth, not method output"。

```bash
/opt/anaconda3/envs/affordance3d-arsim/bin/python scripts/make_ar_guidance.py --config configs/report/ar_guidance.yaml --publish
```

- 约 24 秒。
- `--stage` 选要做的事：`stills` 只出图，`check` 只做投影核对，`all` 两者都做（默认）。
- 结果在 `runs/report_media/ar_guidance_v1/`，不进 git。`--publish` 把 6 张 PNG 和 `values.json` 拷到 `report/assets/ar_guidance/`。`values.json` 里有每个画出的数值和 meta.json 的对照、每张图的相机、投影核对的结果。
- 视角、颜色、文字、核对容差都在 `configs/report/ar_guidance.yaml`。
- 代码分三个文件：`report/ar_guidance.py`（几何）、`report/ar_guidance_draw.py`（绘制）、`report/ar_guidance_check.py`（和 MuJoCo 核对）。
- 这个环境里没装 pytest。测试 `tests/test_ar_guidance.py` 用 `affordance3d` 环境跑，其中要 MuJoCo 的两项会跳过。

## 实测（2026-12-04，M1，16 GB）

- **帧率：** 窗口 1280×720（Retina 不加倍），阴影和反射都开，不开垂直同步，按录屏路线跑：`pair_0085` 平均 114 fps（每帧中位 8.5 ms，95% 分位 11.3 ms），`pair_0092` 平均 107 fps。目标 20 fps，没有降任何设置。离屏录制（4 倍多重采样）约 75 fps。
- **重建核对：** 按服务器保存的相机位姿重渲染，两次来访各 4 帧，和服务器原图比：`pair_0085` PSNR 平均 46.0 dB（最低 44.4），`pair_0092` 平均 51.0 dB（最低 46.1）。每个部件（73 个和 67 个）的包围盒在两次来访里和 `meta.json` 的差都是 0.0 m，物体模型和 `meta.json` 一一对上。剩下的差别来自渲染器：服务器用 Mesa 的 CPU OpenGL，Mac 用 Apple 的 OpenGL。
- **录屏：** `pair_0085` 26 秒、`pair_0092` 24 秒，1280×720、30 fps、H.264，各含 4 次 V 切换。
- **字体：** MuJoCo 1.5 倍字号的文字在这台 Mac 上每个标签要 2.5 ms，所以用 1 倍字号；大字体同样慢，也不用。

## 限制

- 自由飞行，没有碰撞，可以穿墙。
- MuJoCo 在 Mac 上建渲染上下文时，会在仓库根目录的 `MUJOCO_LOG.TXT`（已忽略，不进 git）里记一条 "OpenGL error 0x501" 警告。画面和上面的 PSNR 都正常，可以不管。
- 只能打开配置 `pairs` 里列出的 pair（它们的小文件要先拷到本机）。加一个 pair：把它加进 `pairs` 和 `record.route`，再跑 `setup_ar_sim_env.sh pairs objects`。
- 删除：`rm -rf ~/affordance3d_arsim`，`conda env remove -n affordance3d-arsim`。

代码：`scripts/ar_sim.py`（入口）、`affordance3d/arsim/`（重建、叠加层、窗口、录屏）、`scripts/local/`（启动脚本和两个拷贝脚本）、`envs/local/`（环境）。
