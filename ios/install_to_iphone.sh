#!/usr/bin/env bash
# Build, sign (free Apple ID is enough), install and launch DrawerMemory on the iPhone connected to this Mac.
# Usage, from the repository root:  bash ios/install_to_iphone.sh [--no-launch]
#
# Needs: Xcode, signed in to your Apple ID (Xcode > Settings > Accounts) with an Apple Development certificate; the
# iPhone paired with this Mac (cable, or "Connect via network") and Developer Mode on. Guide: docs/iphone_ar_demo.md.
# The same app can be installed by hand from Xcode (⌘R); see the guide.
# A free account's install expires after 7 days: run this command again.
set -euo pipefail

ios_dir="$(cd "$(dirname "$0")" && pwd)"
build_dir="$ios_dir/build"
launch=1
[[ "${1:-}" == "--no-launch" ]] && launch=0

die() { echo "Error: $*" >&2; exit 1; }

# 1. Xcode, even if xcode-select still points at the Command Line Tools.
if ! xcodebuild -version >/dev/null 2>&1; then
  [[ -d /Applications/Xcode.app ]] || die "Xcode not found. Install Xcode from the App Store and open it once (see docs/iphone_ar_demo.md)."
  export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
  xcodebuild -version >/dev/null 2>&1 || die "Xcode is not ready: open Xcode once and accept the licence agreement."
fi
echo "== $(xcodebuild -version | head -1)"

# 2. Personal signing values, in the git-ignored ios/Local.xcconfig (Team ID from the keychain's certificate).
local_config="$ios_dir/Local.xcconfig"
if ! grep -qE '^DEVELOPMENT_TEAM *= *[A-Z0-9]{10}' "$local_config" 2>/dev/null; then
  bash "$ios_dir/set_team.sh"
fi

# 3. The connected iPhone.
devices_json="$build_dir/devices.json"
mkdir -p "$build_dir"
xcrun devicectl list devices --json-output "$devices_json" >/dev/null 2>&1 || die "devicectl could not list the devices."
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
[[ "$udid" != "-" ]] || die "no paired iPhone found: connect it with a cable, unlock it, tap \"Trust This Computer\", then wait until it is ready in Xcode's Window > Devices and Simulators."
[[ "$devmode" != "disabled" ]] || die "Developer Mode is off on ${name}: Settings > Privacy & Security > Developer Mode."
echo "== iPhone: $name ($udid)"

# 4. Build and sign for that iPhone (registers it with the free team if needed).
echo "== Build and sign (a few minutes the first time)"
xcodebuild -project "$ios_dir/DrawerMemory.xcodeproj" -scheme DrawerMemory -configuration Debug \
  -destination "id=$udid" -derivedDataPath "$build_dir" \
  -allowProvisioningUpdates -allowProvisioningDeviceRegistration build -quiet
app="$build_dir/Build/Products/Debug-iphoneos/DrawerMemory.app"
[[ -d "$app" ]] || die "the build finished but ${app} was not found"
bundle_id="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Info.plist")"

# 5. Install and launch.
echo "== Install ${bundle_id}"
xcrun devicectl device install app --device "$udid" "$app"
if [[ "$launch" == 1 ]]; then
  echo "== Launch"
  if ! xcrun devicectl device process launch --device "$udid" "$bundle_id"; then
    echo "Launch failed. After the first install, trust the developer on the phone: Settings > General > VPN & Device Management > your Apple ID > Trust; then tap the app icon." >&2
    exit 2
  fi
fi
echo "== Done. With a free account the app stops opening after 7 days; then run again: bash ios/install_to_iphone.sh"
