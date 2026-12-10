#!/usr/bin/env bash
# Writes your signing Team ID into ios/Local.xcconfig (git-ignored), so that Xcode and ios/install_to_iphone.sh
# sign DrawerMemory without any change to tracked files. Run from the repository root:
#   bash ios/set_team.sh            # Team ID from the Apple Development certificate in your keychain
#   bash ios/set_team.sh ABCDE12345 # or give it yourself
# The Team ID is the OU field of the certificate's subject. The certificate appears in the keychain after you sign
# in to Xcode (Settings > Accounts) and run any app on the phone once, or create it under Manage Certificates.
set -euo pipefail

ios_dir="$(cd "$(dirname "$0")" && pwd)"
config="$ios_dir/Local.xcconfig"

die() { echo "错误：$*" >&2; exit 1; }

# Team IDs (OU) of the valid Apple Development signing identities, one per line, without repeats.
keychain_teams() {
  security find-identity -v -p codesigning 2>/dev/null \
    | sed -n 's/.*"\(Apple Development: .*\)"$/\1/p' \
    | while IFS= read -r name; do
        security find-certificate -c "$name" -p 2>/dev/null \
          | openssl x509 -noout -subject -nameopt RFC2253 2>/dev/null \
          | sed -n 's/.*OU=\([A-Z0-9]\{10\}\).*/\1/p'
      done \
    | awk '!seen[$0]++'
}

team="${1:-}"
if [[ -z "$team" ]]; then
  teams="$(keychain_teams)"
  [[ -n "$teams" ]] || die "钥匙串里没有 Apple Development 证书。先在 Xcode > Settings > Accounts 登录 Apple ID，选你的账号，点 Manage Certificates，用 + 加一个 Apple Development 证书；然后重跑。也可以直接写：bash ios/set_team.sh <Team ID>"
  team="$(head -1 <<<"$teams")"
  if [[ "$(wc -l <<<"$teams" | tr -d ' ')" -gt 1 ]]; then
    echo "钥匙串里有几个 Team："; echo "$teams"
    echo "先用第一个（${team}）。要换就运行：bash ios/set_team.sh <Team ID>"
  fi
fi
[[ "$team" =~ ^[A-Z0-9]{10}$ ]] || die "Team ID 应该是 10 位大写字母和数字：$team"

prefix=""
if [[ -f "$config" ]]; then
  prefix="$(sed -n 's/^BUNDLE_ID_PREFIX *= *\([^ ]*\).*/\1/p' "$config" | head -1)"
fi
[[ -n "$prefix" ]] || prefix="org.affordance3d.u$(openssl rand -hex 3)"

printf '// Written by ios/set_team.sh; git-ignored. Personal signing values for DrawerMemory.\nDEVELOPMENT_TEAM = %s\nBUNDLE_ID_PREFIX = %s\n' \
  "$team" "$prefix" > "$config"
echo "已写 ios/Local.xcconfig：Team ${team}，App ID ${prefix}.drawermemory"
echo "如果 Xcode 开着这个工程，关掉再打开一次，签名设置才会刷新。"
