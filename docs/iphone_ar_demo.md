# iPhone AR 演示 v0：抽屉状态记忆（打印标记版）

issue AFFO-40，父 issue AFFO-7。手机是 iPhone 14（没有 LiDAR），对象是办公室白色金属柜的一个抽屉。

**它演示什么：**
- 第 1 次来访，App 记下三样东西：
  - 抽屉"能怎么动"，也就是滑动轴和开合范围；
  - 抽屉当时的状态；
  - 抽屉里面的样子。
- 第 2 次来访，App 量出抽屉现在开了多少，用记下的轴解释这个变化，例如 "Drawer: closed → opened 23 cm"。
- 点一下抽屉，弹出状态历史；再点一下，在抽屉所在位置半透明显示上次看到的内部。

**v0 的做法：**
- 抽屉靠两张打印标记来测量：A 贴在抽屉正面，B 贴在柜体上。
- 所有量都存在 B 的坐标系里，看到 B 就等于认出了柜子。所以不需要房间地图，也不依赖跨次重新定位。
- 画面角上一直写着 "v0: drawer measured with printed markers"。

## 准备

准备工作见 AFFO-39：
- Xcode 登录了 Apple ID，免费账号就够；
- 手机已经和 Mac 配对，开发者模式已打开；
- 两张标记已贴好，用的就是 `ios/markers/` 里的两张图。

装 App 之前，在 Mac 仓库副本根目录运行一次：

```bash
bash ios/set_team.sh
```

这个脚本从钥匙串里的 Apple Development 证书读出 Team ID（证书主题里的 OU 字段），写进 `ios/Local.xcconfig`。这个文件不进 git，所以签名不会改动任何被 git 跟踪的文件。
- 如果脚本说钥匙串里没有证书：打开 Xcode → Settings → Accounts，选你的 Apple ID，点 Manage Certificates，用左下角的 + 加一个 Apple Development 证书，然后重跑脚本。
- 也可以直接给出 Team ID：`bash ios/set_team.sh ABCDE12345`。

## 安装方式一：一条命令

在 Mac 仓库副本根目录：

```bash
bash ios/install_to_iphone.sh
```

脚本依次做这些事：
- 找到 Xcode；
- 没有 `ios/Local.xcconfig` 时，先运行 `set_team.sh`；
- 找到连着的 iPhone；
- 编译、签名（`xcodebuild -allowProvisioningUpdates`）；
- 安装并启动（`xcrun devicectl`）。

## 安装方式二：用 Xcode 手动安装

1. 在终端里，到 Mac 仓库副本根目录，运行 `git pull --ff-only`。然后运行 `bash ios/set_team.sh`，只需第一次运行。
2. 在 Finder 里双击 `ios/DrawerMemory.xcodeproj`。也可以在终端运行 `open ios/DrawerMemory.xcodeproj`。
3. Xcode 窗口顶部中间有运行目标：左边是 "DrawerMemory"，右边是设备名。点设备名，在列表里选你的 iPhone。手机要用数据线连着，或者已经勾了 "Connect via network"。
4. 菜单 Product → Run，或者按 ⌘R。第一次编译要一两分钟。
5. 第一次装完，手机上会提示"未受信任的开发者"。到手机的"设置 → 通用 → VPN 与设备管理"，选你的 Apple ID，点"信任"。然后回到 Xcode 再按一次 ⌘R，或者直接点手机上的 App 图标。

**注意：**
- **不要在 Xcode 的 Signing & Capabilities 里改 Team 或 Bundle Identifier。** 在那里改了，会写进 `ios/DrawerMemory.xcodeproj`，下次 `git pull` 会冲突。
  - 要换 Team，就运行 `bash ios/set_team.sh <Team ID>`，然后关掉工程再打开。
  - 万一已经改了，用 `git checkout -- ios/DrawerMemory.xcodeproj` 恢复。
- Xcode 如果提示 "Update to recommended settings"，点 "Don't Update" 或直接忽略，理由同上。
- 免费账号装的 App 7 天后失效。到时按 ⌘R 重新装一次，或者重跑 `bash ios/install_to_iphone.sh`。手机上的记忆不会丢。

## 三幕演示

站在离柜子约 1 到 1.5 m 的地方，要能同时拍到 A 和 B。屏幕右上角的 `A ✓ B ✓` 表示两张标记都认到了，旁边是实时帧率。

屏幕底部那一行字会告诉你下一步做什么。界面上只有一个主按钮，它的名字跟着步骤变。

**第一幕：记住（第 1 次来访）**
1. 首页点「第 1 次来访：记住」。
2. 关好抽屉，按「记录：关」，拿稳半秒。
3. 拉开抽屉，按「记录：开」。提示里会显示录到的开合量和转角。转角大于约 3° 会提示"看起来不是直线滑动"。
4. 抽屉开着，从稍高处往下对准抽屉里面，按「拍下内部」。
5. 关上抽屉，按「保存」。

想重来，就按「返回」，再进一次「第 1 次来访」。

**第二幕：别人动了抽屉**

另一个人拉开抽屉，拿走一件东西，抽屉就开着放在那里。这一幕不用 App。

**第三幕：回来（第 2 次来访）**
1. 首页点「第 2 次来访：回来」，对准柜子。认出标记后，自动出现橙色框、沿滑动方向的箭头和标签 "Drawer: closed → opened 20 cm"。
2. **点抽屉：** 弹出 "Drawer history" 卡片，其中一行是 "14:30 opened 20 cm — changed while away"（橙色）。
3. **把抽屉推回去：** 标签和卡片跟着抽屉滑，数字实时变小。停稳约 1 秒后，卡片多一行 "closed"。
4. **再点抽屉：** 透视画面出现，显示第一幕拍到的内部，被拿走的那件东西还在画面里，标签写 "Inside (seen 09:02)"。透视只在抽屉关着时画出来；抽屉开着时，卡片底部写 "See-through: on (shows when closed)"。
5. **再点抽屉：** 卡片和透视都收起。

几点说明：
- 点抽屉以外的地方没有反应。点中时手机轻震一下，橙框闪一下。
- 第 2 次来访看到的变化只在这一次显示，不写回记忆。所以「回来」可以反复演练，每次都会出现 "changed while away"。

**录屏：** 按「隐藏」后，底部提示和按钮都会隐藏，卡片、标签和透视照常显示。然后用 iOS 自带的录屏录制。录完点屏幕右上角（那里什么都不显示）恢复按钮。

## 设置（齿轮）

- **第 1 次来访：**
  - 抽屉正面的宽和高，默认 40 × 12 cm，以标记 A 为中心。这个框也是第 2 次来访时点击的区域。
  - 「在画面上点抽屉正面的两个角」：标记不在抽屉正面中间时用这个，点左上角和右下角，框就以点的为准。
  - 保存时，框和记忆一起存下。
- **第 2 次来访：** 透视画面的位置。
  - "顶面"是默认，画在内部真实所在的位置，也就是柜子里面；
  - "正面"直接贴在抽屉正面。

## 常见问题

- **第一次装完打不开，提示"未受信任的开发者"：** 在手机上打开"设置 → 通用 → VPN 与设备管理"，选你的 Apple ID，点"信任"。
- **过了 7 天 App 打不开了：** 免费账号签的 App 只有 7 天有效。重新装一次即可，记忆文件还在。
- **标记认不到（右上角一直是 `A –` 或 `B –`）：**
  - 光线要够，标记要贴平、不反光；
  - 离近一点，0.5 到 1 m；A 是 10 cm 的小标记，离得远会跟丢；
  - 打印时要选"实际大小"，A 量出来应该是 10.0 cm。尺寸不对，量出的距离会按比例偏。
- **数值和卷尺差得多：** 先检查标记有没有贴平；再重做第一幕，录的时候拿稳手机。
- **点抽屉没反应：** 要点在橙色框里面或框外 5 cm 以内。框不准的话，在设置里改尺寸，或者点两个角重新标定，然后重做第一幕。
- **想清空：** 首页的「清除记忆」会删掉手机上的记忆和照片。

## 文件

- `ios/DrawerMemoryCore/`：纯 Swift 的几何包，没有 ARKit。它负责：
  - 从两个状态求滑动轴、投影出开合量、判断有没有变化、生成标签文字；
  - 状态历史和点击循环；
  - 快照的投影和记忆 JSON。

  测试用合成位姿，运行 `bash ios/test_core.sh`；装了 Xcode 后，这个脚本就是 `swift test`。
- `ios/DrawerMemory/`：App 本身，用 SwiftUI、ARKit 和 RealityKit，竖屏。它在工程里是同步文件夹，在这里加 Swift 文件不用重新生成工程。
- `ios/DrawerMemory.xcodeproj` 由 `ios/project.yml` 用 XcodeGen 2.46.0 生成。只有改了 `project.yml` 才需要在 `ios/` 里运行 `xcodegen generate`。
- `ios/set_team.sh` 和 `ios/install_to_iphone.sh`：签名和安装。个人信息只写进被忽略的 `ios/Local.xcconfig`，仓库里只有模板 `ios/Local.xcconfig.example`。
- `ios/markers/`：两张标记和生成它们的脚本。参考图的边长就是打印边长，A 为 0.10 m，B 为 0.15 m。
- 手机上的文件都在 App 的 Documents 里：`memory.json`（轴、关闭位置、状态、历史事件、快照位姿）、`snapshot.jpg`、`interior.png`。这些文件不进仓库，办公室的照片和录像也不进仓库。
