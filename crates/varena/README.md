# Varena: one authority for a process's GPU memory

Varena is Cozy's pure-Rust GPU memory manager targeting the CUDA Driver API (2 MiB VMM slabs) and
Apple Silicon Metal unified memory (`MTLResourceStorageModeShared`), statically linked by `strassen`
and `cozy-runtime` (with pure-CPU `varena::ledger`, `host_cache`, `regime`, and `hooks` available
under `default-features = false`). See [ARCHITECTURE.md](ARCHITECTURE.md) for crate boundaries and
[`docs/DESIGN.md` §4](../../docs/DESIGN.md#4-unified-vram-management-varenagpumemorymanager) for the
full design specification.

## Single authority (`GpuMemoryManager`)

Every GPU worker process owns **one `GpuMemoryManager` per physical GPU**, anchored to the device's
immutable 16-byte `CUuuid` (`format_cuda_uuid` in `src/backend.rs`). One device table accounts for
every byte held on the card:

- **`PersistentPool` (`src/persistent.rs`):** All that lies on the card (weights, arenas, KV caches,
  LoRA deltas, cached embeddings), in size classes of 2 MiB VMM slabs or, above 1 MiB, in a range of
  its own that can grow in place, with stream-fenced `free_persistent`. Any driver
  event failure permanently quarantines the affected backing (`quarantined_bytes`) rather than
  recycling or unmapping memory the GPU may still read.
- **`ExternalVramKind` (`src/manager.rs`):** Accounts for driver/library memory outside `varena`'s
  own slabs (`LibraryBaseline`, `ModuleCode`, `GraphExec`, `NcclComm`, `ForeignProcess`) against the
  same per-device budget cap (`min(physical_vram, --gpu-memory-limit)`).

## Rules that never bend

- Never unmap or recycle memory a submitted kernel may still read.
- No driver allocation or unmap calls during CUDA graph capture, and no capture while the stream
  replays a graph (`CaptureGuard`, `ReplayGuard`).
- No lock is held across a GPU wait, and recursive `varena` allocations inside a `ReclaimHook` are
  rejected to prevent re-entrant deadlocks.
- `ReclaimProtectGuard` keeps an owner's own hooks out of a reclaim it triggers.

## Three-rung cost-ordered `reclaim()` ladder

Only `GpuMemoryManager::reclaim()` gives bytes up, walking three strictly cost-ordered rungs without
ever calling `cuCtxSynchronize()`:

1. Zero-sync poll of already-completed retirements plus `HookPriority::ZeroCost` hooks.
2. `HookPriority::WarmCache` hooks, one owner after the other: what sessions keep between runs
   (scratch, captured graphs, cached weights), cuDNN scratch, cuBLAS workspace, LoRA caches, shared
   VAE.
3. Waits on individual in-flight retirement fences (quarantining on any driver event error), then
   `HookPriority::LastResort` hooks.

Every pass returns a structured `ReclaimReport` (`requested_bytes`, `reclaimed_bytes`,
`rung1_bytes..rung3_bytes`, `rung_reached`) surfaced into worker telemetry.

## Deterministic regime selection & host memory budget

- **`select_regime()` (`src/regime.rs`):** Pure deterministic 4-regime selector (`FullResident`,
  `DoubleBuffered`, `SingleBlock`, `TiledFallback`) with physical-fit verification
  (`check_physical_fit_against`).
- **`PinnedHostBudget` (`src/host_cache.rs`):** Bounds pinned host-RAM reservations by
  `min(70% RAM, RAM - os_floor)` and live OS/cgroup availability (`live_host_admission_allows`).

## Sharing a GPU (`varena::ledger`)

Each process takes an advisory row in the GPU's shared-memory ledger (`src/ledger/`, Linux): an
asker publishes its shortfall, peer processes trim idle memory cooperatively, and Engine terminates
idle executors only when peer donations cannot satisfy a request.

## One process

Varena state and its CUDA objects belong to one host process (multi-threaded use is supported).
Forked children are refused before touching inherited locks through a read-only `MADV_WIPEONFORK`
guard armed before CUDA initialization (`kernel-fork-guard`). The optional `strict-pid-guard` Cargo
feature verifies the real PID on every call (also used on non-Linux targets or if page setup fails).

## Verification

- Pure-Rust unit & mock-VMM invariant tests: `cargo test --locked -p varena --lib` (run in `ci.yaml`
  D5 `core` shard).
- Real-GPU 6 GiB VRAM cap and telemetry audits: `J6a` in `crates/cozy-journeys`.
