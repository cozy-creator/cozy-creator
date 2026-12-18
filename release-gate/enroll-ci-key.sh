#!/bin/bash
# enroll-ci-key.sh <email> [cozy binary]: the owner's one step for CI sign-in. Enrolls a new device key for the
# account (the Hub emails a code: type it here), stores it as COZY_CI_DEVICE_KEY in cozy-creator/cozy-creator's
# release-gate environment, and erases the local copy. Run it again to rotate the key.
set -euo pipefail
. "$(dirname "$0")/../e2e/test-hub.sh"
require_ci_test_hub || exit 2
email=$1 cozy=${2:-cozy}
f=$(mktemp); trap 'shred -u "$f" 2>/dev/null || rm -f "$f"' EXIT
"$cozy" login "$email" --export "$f"
r=cozy-creator/cozy-creator
gh api -X PUT "repos/$r/environments/release-gate" --input - >/dev/null <<'JSON'
{"deployment_branch_policy": {"protected_branches": false, "custom_branch_policies": true}}
JSON
# Only the trusted branches the release agent dispatches the gate and promotions from (master, rc/*, release/*).
for policy in master:branch rc/*:branch release/*:branch; do
  gh api -X POST "repos/$r/environments/release-gate/deployment-branch-policies" -f name="${policy%:*}" -f type="${policy#*:}" >/dev/null 2>&1 || true
done
gh secret set COZY_CI_DEVICE_KEY -R "$r" -e release-gate < "$f"
echo "$r: release-gate holds the CI key"
