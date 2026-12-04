#!/usr/bin/env bash
# Runs the geometry tests of the iPhone drawer demo (issue AFFO-40) on the Mac: `swift test` in DrawerMemoryCore.
# Usage, from the repository root: bash ios/test_core.sh [extra swift test arguments]
#
# With only the Command Line Tools selected (no Xcode), the toolchain finds the Swift Testing library but not its
# macro plugin, so the plugin folder is passed explicitly. With Xcode selected, plain `swift test` is run.
set -euo pipefail
cd "$(dirname "$0")/DrawerMemoryCore"

developer_dir="$(xcode-select -p 2>/dev/null || true)"
plugin_dir="/Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing"
extra=()
if [[ "$developer_dir" == "/Library/Developer/CommandLineTools" && -d "$plugin_dir" ]]; then
  extra=(-Xswiftc -plugin-path -Xswiftc "$plugin_dir")
fi
swift test ${extra[@]+"${extra[@]}"} "$@"
