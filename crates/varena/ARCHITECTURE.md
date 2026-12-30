# Varena Architecture & Crate Boundary

> For the complete Strassen v1 memory architecture (pool topology, 4-rung `reclaim()` ladder,
> `ChunkSlabPool` dedup state machine, and 6 GiB VRAM cap), see
> [`docs/DESIGN.md` §4](../../docs/DESIGN.md#4-unified-vram-management-varenagpumemorymanager).

## Crate Separation Inside One Monorepo

`crates/varena` (GPU memory manager and pure-CPU ledger) and `crates/tensorfs` / `crates/cozytensors`
(checkpoint format, CAS store, and network fetch) live as **separate Rust library crates** inside the
single `cozy-creator` Cargo workspace:

- **Zero reverse dependency:** `crates/varena` has **0 code dependencies on `tensorfs`** (and `crates/tensorfs`
  has **0 code dependencies on `varena`**).
- **Control-plane binaries stay CUDA-free:** `cozy`, `calcifer`, `cli`, `runtime`, and `tensorfs` link
  zero CUDA or NVML driver bindings (`varena` is depended on with `default-features = false` in `runtime`
  and `strassen-model` for pure-CPU `varena::ledger`, `host_cache`, `regime`, and `hooks`).
- **Single-PR atomic iteration:** Keeping `runtime`, `cozytensors`, `tensorfs`, `varena`, `strassen-kernels`,
  `strassen`, `strassen-model`, `crates/models/*`, and `gpu-worker` in one Cargo workspace lets any
  `varena` API change and its native GPU callers land and verify in a single PR.

## Feature & Consumer Map (`rc/0.30.0`)

`Cargo.toml` sets `varena = { path = "crates/varena", default-features = false }` as the workspace
default; GPU crates opt into `cuda` or `metal` explicitly:

| Crate / Surface | `varena` Features | Role |
|---|---|---|
| `crates/cozy-runtime` | `default-features = false` (pure CPU) | Reads cross-process `varena::ledger` & host budget without loading CUDA/NVML |
| `crates/strassen-model` | `default-features = false` (pure CPU, `#![forbid(unsafe_code)]`) | Acyclic model trait surface (`regime`, `host_cache`, `hooks`, `error`) |
| `crates/strassen` | `cuda` (`varena/cuda`) or `metal` (`varena/metal`) | `GpuMemoryManager`, `ScratchArena`, `PersistentPool`, `WeightRegion`, `ChunkSlabPool` |
| `crates/gpu-worker` | `cuda` (`varena/cuda`) or `metal` (`varena/metal`) | Single per-GPU `GpuMemoryManager` host + `gpu_residency.rs` `ReclaimHook`s |
| `crates/tensorfs` / `crates/cozytensors` | None | Pure-CPU CAS storage, `.cozytensors` format, durable read-only worker leases, and `HostMemoryBudget` |

## Current Layered Architecture

```text
Control Plane & Storage (CPU-only, zero CUDA / zero libcuda / zero NVML)
┌────────────────────────────────────────────────────────────────────────────┐
│  calcifer  │  cozy  │  cli  │  runtime │  cozytensors  │  tensorfs         │
└───────────────────────────────┬────────┴───────────────┴───────────────────┘
                                │ default-features = false
                                ▼
             ┌──────────────────────────────────────────────┐
             │  varena pure-CPU core                        │
             │  ledger · host_cache · chunk_slab · regime   │
             │  hooks · error                               │
             └──────────────────────┬───────────────────────┘
                                    │ features = ["cuda"] | ["metal"]
                                    ▼
GPU Execution (native Rust inside the same cozy-creator Cargo workspace)
┌────────────────────────────────────────────────────────────────────────────┐
│  varena GPU core                                                           │
│  GpuMemoryManager (4-rung reclaim) · ScratchArena · PersistentPool         │
│  WeightRegion (+ FillDestination) · backend (CUDA VMM) · metal             │
│   ▲                                                                        │
│   ├─ strassen + strassen-kernels (digest-pinned C++20/CUDA/Metal sidecars) │
│   ├─ strassen-model + crates/models/* (100% #![forbid(unsafe_code)])       │
│   └─ gpu-worker (PluginHost + gpu_residency.rs + cozy-wasm-host)           │
└────────────────────────────────────────────────────────────────────────────┘
```

## Completed Decoupling & Modernization Milestones

The legacy Python-era split-brain allocator layers have all been retired:

- **Folded `varena-ledger` into `crates/varena/src/ledger/`:** Control-plane crates depend on
  `varena` with `default-features = false`; `libloading`, `nvml-wrapper`, and CUDA VMM are strictly
  gated behind `features = ["cuda"]` (and Metal behind `features = ["metal"]`).
- **Decoupled `tensorfs` from CUDA and `varena`:** `crates/tensorfs` dropped its `cuda` feature and
  `dep:varena`; device fills flow through `varena::weights::FillDestination` on the GPU side.
- **Retired Python-era bindings and heuristics:** Deleted `crates/tensorfs-py` (PyO3 bindings),
  legacy `working.rs` / `working/split.rs` / `working/escape.rs`, `cooperative.rs` (`/var/tmp` learned
  driver files), and `cache_owner.rs`, replacing them with the single-authority per-GPU
  `GpuMemoryManager`, deterministic 4-regime `select_regime()`, fixed-VA `ScratchArena`,
  error-quarantining `PersistentPool`, and `ChunkSlabPool` SHA-256 deduplication (`var-043`–`var-051`).
