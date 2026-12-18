#!/usr/bin/env bash
# The local memory-safety guard (xs-067, cl-722): unsafe only in unsafe-boundaries.txt's files.
# Cargo.lock advisory auditing lives in scripts/advisories.sh (.github/workflows/advisories.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

git grep -nE '\bunsafe ?(\{|fn |impl |extern |\()' -- '*.rs' ':!vendor/' | grep -vE '^[^:]+:[0-9]+:\s*//' | cut -d: -f1 | sort -u \
  | diff -u <(grep -v '^#' unsafe-boundaries.txt | sort) -

# Owner decision (2026-12-17, cr-368): Structural VRAM reclamation lockdown.
# - Model crates (`crates/models/`) and model apps (`crates/cozy-runtime/src/*_app.rs`) must NEVER
#   invoke `reclaim_idle`, `reclaim_gpu_idle`, `reclaim_device_vram*`, or `reclaim_driver_room`;
#   all VRAM reclamation in `cozy-runtime` routes exclusively through
#   `crates/cozy-runtime/src/vram_authority.rs`.
# - No crate outside `crates/cozy-runtime/src/vram_authority.rs`, `crates/varena/`, and
#   `crates/llm/src/allocator.rs` (standalone `cozy-llama` daemon) may call `varena::reclaim_idle`.
# - `reclaim_driver_room` and `strassen::internal::alloc` must remain absent workspace-wide.
vram_reclaim_violations="$(
  git grep -nE '\b(reclaim_idle|reclaim_gpu_idle|reclaim_device_vram|reclaim_device_vram_with_cudnn|reclaim_driver_room)\b' -- \
    'crates/models/*.rs' \
    'crates/cozy-runtime/src/*_app.rs' \
    | grep -vE '^[^:]+:[0-9]+:\s*//' || true
)"
if [[ -n "$vram_reclaim_violations" ]]; then
  echo "ERROR: Forbidden reclaim_idle / reclaim_gpu_idle / reclaim_device_vram / reclaim_driver_room in crates/models/ or *_app.rs (Owner decision 2026-12-17):" >&2
  echo "$vram_reclaim_violations" >&2
  exit 1
fi

workspace_reclaim_violations="$(
  git grep -nE 'varena::reclaim_idle|\binternal::alloc\b|\breclaim_driver_room\b' -- \
    'crates/*.rs' \
    ':!crates/cozy-runtime/src/vram_authority.rs' \
    ':!crates/varena/*' \
    ':!crates/llm/src/allocator.rs' \
    | grep -vE '^[^:]+:[0-9]+:\s*//' || true
)"
if [[ -n "$workspace_reclaim_violations" ]]; then
  echo "ERROR: Forbidden varena::reclaim_idle / internal::alloc / reclaim_driver_room outside vram_authority.rs / varena / llm allocator (Owner decision 2026-12-17):" >&2
  echo "$workspace_reclaim_violations" >&2
  exit 1
fi

strassen_alloc_reexport="$(
  git grep -nE 'pub\s+(mod|use)\s+.*\balloc\b' -- \
    'crates/strassen/src/lib.rs' \
    | grep -vE '^[^:]+:[0-9]+:\s*//' || true
)"
if [[ -n "$strassen_alloc_reexport" ]]; then
  echo "ERROR: Forbidden strassen::internal::alloc re-export in crates/strassen/src/lib.rs (Owner decision 2026-12-17):" >&2
  echo "$strassen_alloc_reexport" >&2
  exit 1
fi
