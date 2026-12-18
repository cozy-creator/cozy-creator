#!/usr/bin/env bash
# scripts/ci/pinned-actions.sh (xs-196, xs-248, CI-8): every third-party GitHub Action across ALL
# workflows and composite actions in the repository must be pinned to a 40-hex commit SHA
# (`uses: owner/repo@<40-hex> # <tag>`), never a mutable tag or branch ref; and every static
# container image across workflows/actions and dist-workspace.toml must be pinned by `@sha256:<64-hex>`.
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
image_violations=()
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
  while IFS= read -r hit; do
    [ -n "$hit" ] || continue
    image_violations+=("$f:$hit")
  done < <(
    grep -nE '^[[:space:]]*(image|container):[[:space:]]*[^#[:space:]]' "$f" \
      | grep -vE '(image|container):[[:space:]]*\$\{\{' \
      | grep -vE '@sha256:[0-9a-f]{64}([[:space:]]|["'"'"']|$)' || true
  )
done

if [ -f dist-workspace.toml ]; then
  while IFS= read -r hit; do
    [ -n "$hit" ] || continue
    image_violations+=("dist-workspace.toml:$hit")
  done < <(
    grep -nE 'container[[:space:]]*=[[:space:]]*\{[^}]*image[[:space:]]*=[[:space:]]*"[^"]+"' dist-workspace.toml \
      | grep -vE '@sha256:[0-9a-f]{64}"' || true
  )
fi

if [ "${#violations[@]}" -gt 0 ]; then
  echo "::error::unpinned GitHub Actions found (pin every external action to a 40-hex commit SHA with '# <tag>' comment):" >&2
  printf '  %s\n' "${violations[@]}" >&2
  exit 1
fi

if [ "${#image_violations[@]}" -gt 0 ]; then
  echo "::error::unpinned container images found (pin every image to '@sha256:<64-hex>'):" >&2
  printf '  %s\n' "${image_violations[@]}" >&2
  exit 1
fi

echo "pinned-actions: all third-party actions (40-hex SHA) and container images (@sha256) pinned across $scanned workflow/action files + dist-workspace.toml"
