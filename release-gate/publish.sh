#!/bin/bash
# publish.sh <gate dir> <SKU> [baseline-key]: a passed gate's baseline (gate-<key>.json and ref-<SKU>.* references it
# hands the next gate) becomes the SKU's baseline: assets of the release-gate-baselines release, which every later gate
# on the SKU reads. Defaults baseline-key to SKU when omitted.
# Uploads new assets BEFORE deleting stale refs so a failed upload never leaves baselines deleted (xs-249).
set -euo pipefail
OUT=$1 SKU=$2 KEY=${3:-$2} REPO=cozy-creator/cozy-creator TAG=release-gate-baselines
B=$OUT/baseline
grep -qE '^VERDICT (PASS|FAIL .*accepted by the lead)' "$OUT/verdict.txt" && [ -f "$B/gate-$KEY.json" ] \
  || { echo "$OUT holds no passed gate on $KEY" >&2; exit 1; }
gh release view "$TAG" -R "$REPO" >/dev/null 2>&1 \
  || gh release create "$TAG" -R "$REPO" --target master --prerelease --latest=false --title "Release gate baselines" \
       --notes "Each SKU's last passed release gate (release-gate/gate.sh): gate-<key>.json and its reference inputs."
existing_refs=$(gh release view "$TAG" -R "$REPO" --json assets -q '.assets[].name' | grep -E "^ref-$SKU(\.[a-z]+|-clip\.mp4)$" || true)
shopt -s nullglob
upload_files=("$B/gate-$KEY.json" "$B/ref-$SKU".* "$B/ref-$SKU-clip.mp4")
shopt -u nullglob
# Deduplicate in case ref-$SKU-clip.mp4 matched both globs.
mapfile -t unique_files < <(printf '%s\n' "${upload_files[@]}" | awk '!seen[$0]++')
# Upload new baseline and reference assets FIRST; only delete stale refs once the upload succeeds.
gh release upload "$TAG" -R "$REPO" --clobber -- "${unique_files[@]}"
for a in $existing_refs; do
  [ -f "$B/$a" ] || gh release delete-asset "$TAG" "$a" -R "$REPO" -y
done
echo "published the $KEY baseline (refs: $SKU) from $OUT"
