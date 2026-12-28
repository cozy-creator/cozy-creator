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

- **`ChunkSlabPool` (`src/chunk_slab.rs`):** 2 MiB VMM physical slabs with content-addressed
  `ChunkSha256` deduplication and fence-gated async H2D fills.
- **`WeightRegion` (`src/weights.rs`):** 3-state weight regions (`Unmapped | Mapped | Pinned`) filled
  through `Source` / `FillDestination` with Belady lookahead (`LoopPlan`) and async `FillSession`s.
- **`ScratchArena` (`src/scratch.rs`):** Fixed-VA virtual address windows backed by 2 MiB VMM pages.
  `ScratchFreezeGuard` / `ScratchUseGuard` keep `base_va` invariant during CUDA graph capture
  and replay while permitting idle tail pages to be unmapped between invocations.
- **`PersistentPool` (`src/persistent.rs`):** Size-classed and dedicated persistent allocations (KV
  caches, persistent LoRA deltas, cached embeddings) with stream-fenced `drop_on_stream`. Any driver
  event failure permanently quarantines the affected backing (`quarantined_bytes`) rather than
  recycling or unmapping memory the GPU may still read.
- **`ExternalVramKind` (`src/manager.rs`):** Accounts for driver/library memory outside `varena`'s
  own slabs (`LibraryBaseline`, `ModuleCode`, `GraphExec`, `NcclComm`, `ForeignProcess`) against the
  same per-device budget cap (`min(physical_vram, --gpu-memory-limit)`).

## Rules that never bend

- Never unmap or recycle memory a submitted kernel may still read.
- No driver allocation or unmap calls during CUDA graph capture; graph replay pins its required
  backing and scratch windows upfront (`CaptureGuard`, `ReplayGuard`).
- No lock is held across a GPU wait, and recursive `varena` allocations inside a `ReclaimHook` are
  rejected to prevent re-entrant deadlocks.
- `ReclaimProtectGuard` and `ProtectedRegionsGuard` prevent an active allocation or warm-session
  preparation from evicting its own live scratch arena, owner caches, or incoming weight regions.

## Four-rung cost-ordered `reclaim()` ladder

Only `GpuMemoryManager::reclaim()` gives bytes up, walking four strictly cost-ordered rungs without
ever calling `cuCtxSynchronize()`:

1. **`Rung1ZeroCost`:** Zero-sync poll of already-completed slab and persistent retirements plus
   `HookPriority::ZeroCost` hooks.
2. **`Rung2ColdWeights`:** Evict unpinned idle `WeightRegion`s ordered furthest-ahead in the upcoming
   plan first (Belady `LoopPlan`, fallback LRU), with active-loop fence pacing before disturbing
   caches.
3. **`Rung3IdleScratchAndEphemera`:** Trim idle unprotected `ScratchArena` tails and invoke
   `HookPriority::WarmCache` hooks registered by `cozy-runtime` (captured graphs, cuDNN scratch, cuBLAS
   workspace, LoRA caches, shared VAE).
4. **`Rung4FenceWaitAndRetry`:** Wait on individual in-flight retirement fences (quarantining on any
   driver event error) and invoke `HookPriority::LastResort` hooks.

Every pass returns a structured `ReclaimReport` (`requested_bytes`, `reclaimed_bytes`,
`rung1_bytes..rung4_bytes`, `evicted_regions`, `rung_reached`) surfaced into worker telemetry.

## Deterministic regime selection & host memory budget

- **`select_regime()` (`src/regime.rs`):** Pure deterministic 4-regime selector (`FullResident`,
  `DoubleBuffered`, `SingleBlock`, `TiledFallback`) with physical-fit verification
  (`check_physical_fit_against`) and lookahead residency classes (`PinClass`).
- **`PinnedHostBudget` (`src/host_cache.rs`):** Bounds pinned host-RAM reservations by
  `min(70% RAM, RAM - os_floor)` and live OS/cgroup availability (`live_host_admission_allows`). That's for page-locked RAM; tensors that leave the GPU, such as a saved chat's, are ordinary RAM and counted beside it (`try_reserve_unlocked`).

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
