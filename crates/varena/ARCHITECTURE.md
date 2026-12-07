# Varena Decoupling & Slimming Architecture (`xs-231`)

> **Owner decisions (2026-12-06):**
> 1. Keep `tensorfs` (CPU storage/CAS/fetch, zero CUDA) and `varena` (CUDA VMM paging) as **separate Rust library crates** inside the **single `cozy-creator` Cargo workspace monorepo** alongside `calcifer`, `cozy-kernels`, `cozy-runtime`, `models/cozy-model-*`, `cozy`, and `web/` — do **not** split `varena` into a separate execution repo (the monorepo kills the 3-repo `.devXXXX` lockstep pin dance directly).
> 2. Fold `crates/varena-ledger` (~767 LOC) into `crates/varena` as a pure-CPU module (`varena::ledger`) with CUDA VMM behind an optional Cargo feature (`default-features = false` in `calcifer` and CPU-only `tensorfs`; `features = ["cuda"]` in `cozy-runtime` and GPU executors) — keeping control-plane binaries 100% CUDA-free with one fewer crate.
> 3. Slim `crates/varena/src` from 14,826 LOC toward ~5,000 LOC pure VMM core; keep Python `cozy-runtime` intact until native Rust executors (`xs-230`, `xs-232`) take over.

## Why Keep `tensorfs` and `varena` Separate Inside One Monorepo

- **Zero reverse dependency:** `crates/varena/src` (14,826 LOC) has **0 code dependencies on `tensorfs`** (only 3 doc/error strings referencing `tensorfs`).
- **Control-plane binaries stay CUDA-free:** `cozy`, `calcifer`, `cli`, and macOS/Windows builds link `tensorfs` with **zero CUDA** and **zero VMM driver bindings**. Merging `tensorfs` and `varena` would drag CPU binaries into a CUDA feature-flag maze.
- **Single-PR iteration in one Cargo workspace:** Keeping `calcifer`, `tensorfs`, `varena`, `cozy-kernels`, `cozy-runtime`, and `models/cozy-model-*` in the `cozy-creator` workspace lets any `varena` API change and its GPU executor callers land and test in **one atomic PR** without cross-repo `.devXXXX` wheel bumps.

## Verified Crate Boundary Audit (`rc/0.28.0` base `afd0292351`)

### Footprint Snapshot

| Crate / Surface | Current LOC | Role | CUDA Dependency |
|---|---:|---|---|
| `crates/tensorfs/src` | 42,495 | CPU CAS, format codecs, Hub fetch/push, I/O | Optional `cuda` feature only (`dep:varena`) |
| `crates/varena/src` | 14,826 | Process-local CUDA VMM stable-VA paging + working allocator | Yes (Linux `libcuda` + NVML; target: `features = ["cuda"]`) |
| `crates/varena-ledger/src` | 767 | Cross-process shared-memory GPU/host VRAM ledger | **None** (pure CPU; `platform` + Linux `libc`) |
| `crates/executor-api/src` | 1,364 | Versioned daemon ↔ executor IPC wire protocol | **None** |
| `crates/tensorfs-py` | 17,567 → 16,653 (Slice 1) | PyO3 bindings & Python adapter for legacy `cozy-runtime` | Links `varena` + `varena-ledger` |

### Exact `crates/tensorfs/src` ↔ `varena` Touchpoints (16 Mentions Across 5 Files)

`cargo check --locked -j 1 -p tensorfs --no-default-features` already compiles cleanly with **zero `varena` crate dependency** (only `platform` and `varena-ledger`). Every `varena` call inside `crates/tensorfs/src` is isolated to the optional `cuda` feature:

| File | Lines | Count | Kind | What It Calls |
|---|---:|---:|---|---|
| `crates/tensorfs/src/failure.rs` | 158–159 | 2 | `#[cfg(feature = "cuda")]` | Maps `varena::Error::{OutOfMemory, Unsupported}` to `Failure::kind` |
| `crates/tensorfs/src/io/cuda.rs` | 13, 208–209 | 3 | `#[cfg(feature = "cuda")]` | `cuda::Error::Allocation(#[from] varena::Error)`, `varena::enter_producer`, `varena::working::alloc` |
| `crates/tensorfs/src/io/device.rs` | 54–55, 274, 314, 328 | 5 | `#[cfg(feature = "cuda")]` | Maps `varena::Error` to `io::ErrorKind`; `DeviceBuffer` calls `enter_producer`, `working::free_completed`, `working::free_untracked` |
| `crates/tensorfs/src/io/metrics/gpu.rs` | 67, 108, 124 | 3 | `#[cfg(feature = "cuda")]` | H2D bandwidth probe holds `varena::ProducerGuard`, calls `enter_producer`, `working::free_completed` |
| `crates/tensorfs/src/io/mod.rs` | 2, 520, 556 | 3 | 2 doc comments + 1 ledger call | Line 556 calls `varena_ledger::host::admission` (CPU-only host-RAM admission, **not** `varena` CUDA) |

- **13 actual `varena` (CUDA) call/match sites** across 4 `#[cfg(feature = "cuda")]` files (`failure.rs`, `io/cuda.rs`, `io/device.rs`, `io/metrics/gpu.rs`).
- **1 CPU-only ledger call** (`io/mod.rs:556` → `varena_ledger::host::admission`, moving to `varena::ledger::host::admission` in Slice 2).
- **2 doc comments** (`io/mod.rs:2, 520`).

### Current Workspace Consumers

- **`varena` (CUDA VMM `dylib`):** `crates/tensorfs` (optional `cuda` feature only), `crates/tensorfs-py`.
- **`varena-ledger` (pure-CPU shm ledger):** `crates/tensord`, `crates/tensorfs`, `crates/tensorfs-py`, `crates/varena`.
- **`varena-client`:** thin Rust wrapper over `crates/varena/include/varena.h` (`vr_v1_*` C ABI).

## Target Narrow Boundary (`cozy-creator` Monorepo)

```text
Control Plane & Storage (CPU-only, zero CUDA / zero libcuda / zero NVML)
┌──────────────────────────────────────────────────────────────────────────┐
│  calcifer (xs-229)  │  cozy  │  cli  │  tensorfs (CPU CAS/codecs/fetch) │
│                     │        │       │  └─ trait FillDestination        │
└─────────────────────┴────────┴───────┴──────────────────┬───────────────┘
                                                          │ default-features = false
                                                          ▼
                                       ┌──────────────────────────────────┐
                                       │  varena::ledger (pure CPU shm)   │
                                       │  (folded from varena-ledger)     │
                                       └──────────────────┬───────────────┘
                                                          │ features = ["cuda"]
                                                          ▼
GPU Execution (same cozy-creator Cargo workspace — 1 atomic PR, zero .devXXXX pins)
┌──────────────────────────────────────────────────────────────────────────┐
│  varena (VMM core ~5k LOC + impl FillDestination)                        │
│   ▲                                                                      │
│   ├─ cozy-runtime (native Rust executors: cozy-llm xs-230, cozy-dit xs-232)
│   ├─ cozy-kernels + models/cozy-model-*                                  │
│   └─ tensorfs-py (thin legacy Python escape hatch until Python retires)  │
└──────────────────────────────────────────────────────────────────────────┘
```

### Narrow `FillDestination` Inversion

Instead of `tensorfs` importing `varena` to allocate `DeviceBuffer`s and run `varena::enter_producer` / `varena::working::{alloc, free_*}`:
1. `tensorfs` exposes a pure-CPU **`FillDestination`** trait (receiving decoded/read host slices or staging buffers and reporting completion/memory errors via a generic `tensorfs` error kind — zero `varena` types).
2. `varena` (under `features = ["cuda"]`) or the GPU executor implements `FillDestination`, owning device-buffer allocation, producer guards, and stream synchronization on the GPU side.
3. `crates/tensorfs/Cargo.toml` drops `dep:varena` completely and depends only on `varena = { workspace = true, default-features = false }` for `varena::ledger::host::admission`.

## Phased Monorepo Decoupling & Slimming Checklist

### Slice 1 (Staged for `rc/0.29.0` — This PR)
- [x] Verify all 16 `varena` call sites in `crates/tensorfs/src/` and confirm `cargo check --locked -j 1 -p tensorfs --no-default-features` builds cleanly with zero `varena` crate dependency.
- [x] Delete 100%-unreferenced duplicate offload wrappers (`_offload.py` 508 LOC, `_offload_graphs.py` 323 LOC, `TORCH-OFFLOAD.md` 50 LOC) and dead `torch.py` / `working.rs` PyO3 exports (`offload`, `unit_bytes`/`_varena_unit_bytes`/`UNIT_BYTES`, `_varena_fail_create_after`, `external_callback`/`_VarenaCallbackScope`, `replay_scope`) while keeping **100% of `cozy-runtime` (`rc/0.28.0`) and `release-gate/` callers intact**.
- [x] Land this boundary & monorepo decoupling manifest (`crates/varena/ARCHITECTURE.md`).

### Slice 2 (Post-`0.28.0` — Ledger Fold, `FillDestination`, and `varena` Core Slimming)
- [ ] **Fold `crates/varena-ledger` (767 LOC) into `crates/varena/src/ledger/`** as a pure-CPU module, gating CUDA VMM, `libloading`, and `nvml-wrapper*` behind an optional Cargo feature `cuda`:
  - `calcifer` (`tensord`) and `tensorfs` depend on `varena = { workspace = true, default-features = false }`.
  - `cozy-runtime`, `tensorfs-py`, and GPU executors depend on `varena = { workspace = true, features = ["cuda"] }`.
  - Delete `crates/varena-ledger/` from workspace members.
  - Gate: `cargo tree -p calcifer` and `cargo tree -p tensorfs --no-default-features` contain **zero** `cuda` / `nvml-wrapper` / VMM crates.
- [ ] **Invert `tensorfs` ↔ `varena` via `FillDestination`:**
  - Move the 13 `#[cfg(feature = "cuda")]` `varena` call sites out of `crates/tensorfs/src/{failure.rs, io/cuda.rs, io/device.rs, io/metrics/gpu.rs}` behind `FillDestination` implemented on the GPU side.
  - Remove the `cuda = ["dep:varena"]` feature from `crates/tensorfs/Cargo.toml`.
- [ ] **Slim `crates/varena/src` (14,826 LOC → ~5,000 LOC pure VMM core):**
  - Remove Python-runtime policy modules once Python callers migrate (`working/split.rs` 1,114 LOC cut learner, `working/escape.rs` 350 LOC leak detector).
  - Replace reactive per-path driver-growth guessing (`var-040`) with explicit static per-GPU-class driver headroom + eager `cuBLASLt` / `cuFFT` handle initialization at device open in native Rust executors.
  - Shrink `tensorfs-py` working-allocator surface from 47 `#[pyfunction]`s down to ≤12 coarse lifecycle primitives once `@graph_region` replaces transparent Python interception.

### Slice 3 (Single-Monorepo Execution Convergence)
- [ ] Co-locate `cozy-kernels`, native Rust `cozy-runtime` (`cozy-llm` `xs-230`, `cozy-dit` `xs-232`), and `models/cozy-model-*` directly inside the `cozy-creator` Cargo workspace.
- [ ] Keep the thin Python escape hatch intact behind `executor-api` until flagship models run natively; then retire transparent `graphs/__init__.py` and `cuts.py`.
- [ ] Gate: `cargo check --locked -j 1` across CPU-only control-plane targets compiles on Linux, macOS, and Windows with zero CUDA dependencies; modifying a `varena` API and its executor caller passes in a single monorepo PR.
