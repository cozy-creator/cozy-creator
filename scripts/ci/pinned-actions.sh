#!/usr/bin/env bash
# scripts/ci/pinned-actions.sh (xs-196, xs-248): every third-party GitHub Action across ALL
# workflows and composite actions in the repository must be pinned to a 40-hex commit SHA
# (`uses: owner/repo@<40-hex> # <tag>`), never a mutable tag or branch ref.
set -euo pipefail

cd "$(dirname "$0")/../.."

mapfile -t files < <(
  git ls-files --cached --others --exclude-standard \
    '.github/workflows/*.yml' \
    '.github/workflows/*.yaml' \
    '.github/actions/*.yml' \
    '.github/actions/*.yaml' \
    ':(glob)**/action.yml' \
    ':(glob)**/action.yaml' \
    | sort -u
)

if [ "${#files[@]}" -eq 0 ]; then
  echo "::error::pinned-actions.sh found no workflow or action files to scan" >&2
  exit 1
fi

violations=()
scanned=0
for f in "${files[@]}"; do
  [ -f "$f" ] || continue
  scanned=$((scanned + 1))
  while IFS= read -r hit; do
    [ -n "$hit" ] || continue
    violations+=("$f:$hit")
  done < <(
    grep -nE '^[[:space:]]*(-[[:space:]]+)?uses:[[:space:]]*[^.#[:space:]]' "$f" \
      | grep -vE 'uses:[[:space:]]*["'"'"']?\./' \
      | grep -vE '@[0-9a-f]{40}[[:space:]]+#[[:space:]]+' || true
  )
done

if [ "${#violations[@]}" -gt 0 ]; then
  echo "::error::unpinned GitHub Actions found (pin every external action to a 40-hex commit SHA with '# <tag>' comment):" >&2
  printf '  %s\n' "${violations[@]}" >&2
  exit 1
fi

echo "pinned-actions: all third-party actions pinned to 40-hex commit SHAs across $scanned workflow/action files"
