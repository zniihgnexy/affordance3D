#!/usr/bin/env bash
# Build, sign (free Apple ID is enough), install and launch DrawerMemory on the iPhone connected to this Mac.
# Usage, from the repository root:  bash ios/install_to_iphone.sh [--no-launch]
#
# Needs: Xcode, signed in to your Apple ID (Xcode > Settings > Accounts); the iPhone paired with this Mac (cable,
# or "Connect via network") and Developer Mode on. Guide: docs/iphone_ar_demo.md.
# A free account's install expires after 7 days: run this command again.
set -euo pipefail

ios_dir="$(cd "$(dirname "$0")" && pwd)"
build_dir="$ios_dir/build"
launch=1
[[ "${1:-}" == "--no-launch" ]] && launch=0

die() { echo "错误：$*" >&2; exit 1; }

# 1. Xcode, even if xcode-select still points at the Command Line Tools.
if ! xcodebuild -version >/dev/null 2>&1; then
  [[ -d /Applications/Xcode.app ]] || die "没找到 Xcode。先在 App Store 装 Xcode 并打开一次（见 docs/iphone_ar_demo.md）。"
  export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
  xcodebuild -version >/dev/null 2>&1 || die "Xcode 还不能用：打开 Xcode 一次，同意许可协议。"
fi
echo "== $(xcodebuild -version | head -1)"

# 2. Personal signing values, in the git-ignored ios/Local.xcconfig.
local_config="$ios_dir/Local.xcconfig"
if [[ ! -f "$local_config" ]]; then
  team="$(python3 - <<'PY'
import plistlib, subprocess
raw = subprocess.run(["defaults", "export", "com.apple.dt.Xcode", "-"], capture_output=True).stdout
prefs = plistlib.loads(raw) if raw else {}
teams = []
for key in ("IDEProvisioningTeamByIdentifier", "IDEProvisioningTeams"):
    for entries in (prefs.get(key) or {}).values():
        teams.extend(e for e in entries if isinstance(e, dict) and e.get("teamID"))
teams.sort(key=lambda e: not e.get("isFreeProvisioningTeam", False))
print(teams[0]["teamID"] if teams else "")
PY
)"
  [[ -n "$team" ]] || die "Xcode 里还没有登录 Apple ID（Xcode > Settings > Accounts）。也可以照 ios/Local.xcconfig.example 手写 ios/Local.xcconfig。"
  prefix="org.affordance3d.u$(openssl rand -hex 3)"
  printf '// Written by ios/install_to_iphone.sh; git-ignored.\nDEVELOPMENT_TEAM = %s\nBUNDLE_ID_PREFIX = %s\n' \
    "$team" "$prefix" > "$local_config"
  echo "== 已写 ios/Local.xcconfig（签名用的 Team 和 App ID 前缀，不进 git）"
fi

# 3. The connected iPhone.
devices_json="$build_dir/devices.json"
mkdir -p "$build_dir"
xcrun devicectl list devices --json-output "$devices_json" >/dev/null 2>&1 || die "devicectl 列不出设备。"
read -r udid name devmode < <(python3 - "$devices_json" <<'PY'
import json, sys
devices = json.load(open(sys.argv[1])).get("result", {}).get("devices", [])
def usable(d):
    hw, conn = d.get("hardwareProperties", {}), d.get("connectionProperties", {})
    return hw.get("platform") == "iOS" and hw.get("deviceType") == "iPhone" and conn.get("pairingState") == "paired"
phones = sorted(filter(usable, devices),
                key=lambda d: (d.get("connectionProperties", {}).get("tunnelState") != "connected",
                               d.get("connectionProperties", {}).get("transportType") != "wired"))
if phones:
    d = phones[0]
    name = d.get("deviceProperties", {}).get("name", "iPhone").replace(" ", "_")
    print(d["hardwareProperties"]["udid"], name, d.get("deviceProperties", {}).get("developerModeStatus", "unknown"))
else:
    print("- - -")
PY
)
[[ "$udid" != "-" ]] || die "没找到已配对的 iPhone：用数据线连上、解锁、点「信任此电脑」，再在 Xcode 的 Window > Devices and Simulators 里等它准备好。"
[[ "$devmode" != "disabled" ]] || die "$name 的开发者模式没开：设置 > 隐私与安全性 > 开发者模式。"
echo "== iPhone: $name ($udid)"

# 4. Build and sign for that iPhone (registers it with the free team if needed).
echo "== 编译和签名（第一次要几分钟）"
xcodebuild -project "$ios_dir/DrawerMemory.xcodeproj" -scheme DrawerMemory -configuration Debug \
  -destination "id=$udid" -derivedDataPath "$build_dir" \
  -allowProvisioningUpdates -allowProvisioningDeviceRegistration build -quiet
app="$build_dir/Build/Products/Debug-iphoneos/DrawerMemory.app"
[[ -d "$app" ]] || die "编译完成但没找到 $app"
bundle_id="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Info.plist")"

# 5. Install and launch.
echo "== 安装 $bundle_id"
xcrun devicectl device install app --device "$udid" "$app"
if [[ "$launch" == 1 ]]; then
  echo "== 启动"
  if ! xcrun devicectl device process launch --device "$udid" "$bundle_id"; then
    echo "启动没成功。第一次装要在手机上信任开发者：设置 > 通用 > VPN 与设备管理 > 选你的 Apple ID > 信任，然后点 App 图标打开。" >&2
    exit 2
  fi
fi
echo "== 好了。免费账号装的 App 7 天后失效，到时重跑：bash ios/install_to_iphone.sh"
