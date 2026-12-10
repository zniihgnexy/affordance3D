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

die() { echo "Error: $*" >&2; exit 1; }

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
  [[ -n "$teams" ]] || die "no valid Apple Development certificate in the keychain. In Xcode > Settings > Accounts, sign in with your Apple ID, select the account, click Manage Certificates and add an Apple Development certificate with +; then run this again. Or give the Team ID yourself: bash ios/set_team.sh <Team ID>"
  team="$(head -1 <<<"$teams")"
  if [[ "$(wc -l <<<"$teams" | tr -d ' ')" -gt 1 ]]; then
    echo "The keychain has several teams:"; echo "$teams"
    echo "Using the first one (${team}). To use another: bash ios/set_team.sh <Team ID>"
  fi
fi
[[ "$team" =~ ^[A-Z0-9]{10}$ ]] || die "a Team ID is 10 upper-case letters and digits: ${team}"

prefix=""
if [[ -f "$config" ]]; then
  prefix="$(sed -n 's/^BUNDLE_ID_PREFIX *= *\([^ ]*\).*/\1/p' "$config" | head -1)"
fi
[[ -n "$prefix" ]] || prefix="org.affordance3d.u$(openssl rand -hex 3)"

printf '// Written by ios/set_team.sh; git-ignored. Personal signing values for DrawerMemory.\nDEVELOPMENT_TEAM = %s\nBUNDLE_ID_PREFIX = %s\n' \
  "$team" "$prefix" > "$config"
echo "Wrote ios/Local.xcconfig: team ${team}, App ID ${prefix}.drawermemory"
echo "If Xcode has this project open, close and reopen it so that the signing settings refresh."
