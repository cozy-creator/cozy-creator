#!/usr/bin/env bash
# Blocking CI guard (#4654 Phase 2): forbid raw CUDA GPU memory allocation escape hatches
# (`cudaMalloc`, `cudaMallocAsync`, `cuMemAlloc`, `cuMemAlloc_v2`, `cuMemCreate`) and the deleted
# `with_vmm_streaming` non-VMM weight toggle anywhere under `crates/` outside `varena`.
#
# Sole permitted exclusions:
# - `crates/varena/src/backend.rs` (centralized CUDA VMM memory authority)
# - `crates/platform/src/gpu/cuda.rs` (one-shot 1 MiB hardware discovery probe; no `varena` dep)
# - `crates/llm/patches/` (upstream ggml patch files until Phase 3)
# - `crates/strassen/tests/` (standalone CUDA unit-test harnesses; production kernels live in `csrc/` and `src/`)
set -euo pipefail
cd "$(dirname "$0")/../.."
export LC_ALL=C

scopes=(
  'crates/*.rs'
  'crates/*.cu'
  'crates/*.cuh'
  'crates/*.c'
  'crates/*.cpp'
  'crates/*.h'
  'crates/*.hpp'
  ':!crates/varena/src/backend.rs'
  ':!crates/platform/src/gpu/cuda.rs'
  ':!crates/llm/patches/'
  ':!crates/strassen/tests/'
)

violations=""

check_pattern() {
  local label="$1"
  local pattern="$2"
  local hits
  hits=$(git grep -nE "$pattern" -- "${scopes[@]}" \
    | grep -vE '^[^:]+:[0-9]+:\s*(//|/\*|\*)' || true)
  if [ -n "$hits" ]; then
    violations+=$'\n'"--- ${label} ---"$'\n'"${hits}"$'\n'
  fi
}

RAW_CUDA_ALLOC_NAMES='cudaMalloc|cudaMallocAsync|cudaMallocPitch|cudaMalloc3D|cudaMallocManaged|cudaMallocFromPoolAsync|cuMemAlloc|cuMemAlloc_v2|cuMemAllocPitch|cuMemAllocManaged|cuMemAllocAsync|cuMemAllocFromPoolAsync|cuMemCreate'

# 1. Direct C/CUDA/Rust calls to raw CUDA allocation APIs (ignoring quoted test strings).
check_pattern \
  "raw CUDA allocation call outside crates/varena/src/backend.rs" \
  "(^|[^\"'A-Za-z0-9_])(${RAW_CUDA_ALLOC_NAMES})\\s*\\("

# 2. Dynamic symbol resolution (`libloading` byte literals, `dlsym`, `sym!`, `symbol!`, `GetProcAddress`)
#    for raw CUDA allocation entrypoints.
check_pattern \
  "dynamic symbol load of raw CUDA allocator outside crates/varena/src/backend.rs" \
  "b\"(${RAW_CUDA_ALLOC_NAMES})(\\\\0)?\"|(\\.get\\b|dlsym|sym!|symbol!|GetProcAddress)[^;]*(${RAW_CUDA_ALLOC_NAMES})"

# 3. Deleted `with_vmm_streaming` non-VMM engine escape hatch.
check_pattern \
  "deleted with_vmm_streaming escape hatch" \
  '\bwith_vmm_streaming\b'

if [ -n "$violations" ]; then
  echo "::error::Raw CUDA allocation escape hatch detected outside crates/varena/src/backend.rs:" >&2
  printf '%s\n' "$violations" >&2
  echo "Route all GPU allocations through crates/varena (WorkingScope, StableScratch, OwnerHandle::weight_region)." >&2
  exit 1
fi

echo "check-no-raw-cuda-alloc: OK (zero raw CUDA allocation escape hatches outside varena)"
