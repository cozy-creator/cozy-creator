#!/usr/bin/env bash
# The local memory-safety guard (xs-067, cl-722): unsafe only in unsafe-boundaries.txt's files.
# Cargo.lock advisory auditing lives in scripts/advisories.sh (.github/workflows/advisories.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

git grep -nE '\bunsafe ?(\{|fn |impl |extern |\()' -- '*.rs' ':!vendor/' | grep -vE '^[^:]+:[0-9]+:\s*//' | cut -d: -f1 | sort -u \
  | diff -u <(grep -v '^#' unsafe-boundaries.txt | sort) -

# Owner decision (2026-12-17): Structural VRAM reclamation lockdown.
# Model crates (`crates/models/`) and model apps (`crates/cozy-runtime/src/*_app.rs`) must NEVER
# invoke `reclaim_idle` or `reclaim_driver_room`; all VRAM reclamation in `cozy-runtime` routes
# exclusively through `crates/cozy-runtime/src/vram_authority.rs`.
vram_reclaim_violations="$(
  git grep -nE '\b(reclaim_idle|reclaim_driver_room)\b' -- \
    'crates/models/*.rs' \
    'crates/cozy-runtime/src/*_app.rs' \
    | grep -vE '^[^:]+:[0-9]+:\s*//' || true
)"
if [[ -n "$vram_reclaim_violations" ]]; then
  echo "ERROR: Forbidden reclaim_idle / reclaim_driver_room in crates/models/ or *_app.rs (Owner decision 2026-12-17):" >&2
  echo "$vram_reclaim_violations" >&2
  exit 1
fi

direct_vram_reclaim_violations="$(
  git grep -nE 'varena::reclaim_idle|\binternal::alloc\b|\breclaim_driver_room\b' -- \
    'crates/models/*.rs' \
    'crates/cozy-runtime/src/*.rs' \
    ':!crates/cozy-runtime/src/vram_authority.rs' \
    | grep -vE '^[^:]+:[0-9]+:\s*//' || true
)"
if [[ -n "$direct_vram_reclaim_violations" ]]; then
  echo "ERROR: Direct varena::reclaim_idle / internal::alloc / reclaim_driver_room outside vram_authority.rs (Owner decision 2026-12-17):" >&2
  echo "$direct_vram_reclaim_violations" >&2
  exit 1
fi
