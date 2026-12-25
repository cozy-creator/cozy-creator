# Cozy Creator — Strassen v1 Architecture & Engineering Design

> **Living Architectural Authority (`rc/0.30.0` @ `5117f2f95e`, `kernel-blobs-d6d00c633387`)**
>
> **Owner Decisions (2026-12-18):**
> - **Strassen v1 Greenfield Hardcut (`xs-273`, `cr-402`–`cr-410`):** Zero legacy `ModelApp`/`AppRegistry`/`ModelFamily`/`dispatch.rs`, zero hand-maintained `crates/api/builtins/*.json`, digest-pinned `KERNEL_PINS` on immutable Sigstore-attested `kernel-blobs-<hash12>` (zero separate `strassen-*` channels), and zero Python inference or CI harnesses.
> - **D1 (3-Stage Memory Planning — `cr-415`):** `DryRunTape` (`DynamicBound`) -> `DevicePrepPlan` -> `StepVerifier`. Every built-in model now plans from its recorded graph instead (§2.4).
> - **D2 (Option B Multi-GPU & Single Host Budget — `cl-1443`–`1445`, `var-047`, `tfs-316`):** One zero-CUDA `Engine::NodeScheduler` + permanent per-GPU workers, on-first-use per-gang NCCL with `NCCL_GRAPH_REGISTER=0`/`NCCL_LOCAL_REGISTER=0`, and one node `HostMemoryBudget`.
> - **D3 (Native LLM — `cr-401`, `cr-445`):** Pure-Rust `qwen-lm` through the Strassen Developer API over unmodified MIT `ggml-cuda` serving both LLMs and diffusion TEs, measured against stock `llama.cpp` + MTP as an external benchmark baseline (**5–10% parity band** per `model × GPU class × platform`). `cozy-llama` was deleted on 2026-12-22 (below).
> - **D4 (Shippable Hardcut Order — `cr-419`, `cr-420`):** Land hardcut waves in compile-green order (`rc/0.30.0` compiles green on every commit) with targeted parity proofs before deleting replaced layers.
> - **D5 (Verification & CI Retirement — `xs-274`, `xs-278`, `xs-279`):** Replace legacy `e2e/` and `release-gate/` workflows with 12 real user journeys (`J1`–`J7b`, `UI-1`–`UI-5`), the 13-row executable mutation gate, deterministic Rust invariant `#[cfg(test)]` suites (`3,368` tests across 4 shards on `push: rc/*`), `cozy-eval`, and the append-only benchmark ledger.
>
> **Owner decision (2026-12-22): "you can just delete cozy-llama outright; that's the old llama.cpp linking behavior right? yeah you can just remove that. But we do still want to run llama.cpp as a benchmark to compare ourselves against, just like we do with comfyui"** — `crates/llm` (`cozy-llama`), its patched `llama.cpp` build pipeline, and every route to it are deleted. The native path answers for Qwen3, Qwen3.5, and Qwen4 (`qwen-lm`); any other LLM family, and an LLM text encoder with no native adapter, fails loudly before any GPU work with `llm_unavailable`; nothing silently skips a text encoder, substitutes zeros, or drops a judge score. Runtime-internal and Engine package discovery now flow through `engine::registry::Builtins` + `GET /v1/packages` (`cr-426` Step A+B, `#5526`); Calcifer still checks `api::builtins::servable` pending Step C. Stock `llama.cpp` remains only as an external benchmark baseline, like ComfyUI.
>
> **Owner Decisions (2026-12-23 — Binding Across `rc/0.30.0`):**
> - **Strassen LLM Developer API & Single `qwen-lm` Crate (`cr-470`, `#5520`):** Generic LLM orchestration (turns, chat history, media interleaving, video frame sampling, streaming deltas, MTP policy, stop/usage envelopes, and model-agnostic checkpoint mounting) lives behind the Strassen Developer API (`strassen` / `strassen-model`). `crates/strassen-llm` is deleted; Qwen3, Qwen3-VL, Qwen3.5, and Qwen4 live in one `crates/models/qwen-lm` crate exporting 3 independent `TypedEntrypointPackage`s (`_/qwen3`, `_/qwen3.5`, `_/qwen4`).
> - **RGBA-by-Default Image Pipeline (`xs-288`, `#5519` & `#5524`):** Support alpha channels everywhere in all pipelines. `Rgba8` (4-channel) is the default image representation across `strassen-media`, `strassen::author::media`, staging (`fit_resize_rgba8_lanczos` premultiplied Lanczos-3), and PNG (`color_type=6`) / WebP output encoding; narrow white-composited 3-channel RGB adaptation lives strictly at 3-channel VAE / vision-encoder input boundaries.
>
> **Owner Decisions (2026-12-20 & 2026-12-21 — Binding Across `rc/0.30.0`):**
> - **Off-Critical-Path Runtime Compilation Allowed (`cr-413`, `cr-414`):** `"we can allow for compilation. There's nothing wrong with compilation at all; remove any rule / constraint that says 'no runtime compilation'. The only problem with compilation is if it blocks the crtiical path of inference, i.e., we're waiting on something to compile while the job is ready to run"` — cuDNN 9 runtime-compiled SDPA engines + bundled NVRTC are shipped, pre-warmed off the hot step path, and persisted on disk (`--kernel-cache`) with zero global lock across compiles, while preserving caller-owned workspace, 256 MiB cap, denied numerical notes, and clean native FlashAttention fallback when NVRTC is absent. Live Triton codegen remains prohibited.
> - **Multi-GPU Is a Release Gate (2026-12-21, `cr-422`, `cl-1444`):** `"no I want multi-GPU parallelism to work, otherwise it doesn't count as working or finished"` — zero single-GPU fallback for `0.30.0`; Option B cross-process Ulysses must qualify end-to-end on 2 and 4 GPUs (matching 1-GPU output, faster wall-clock than 1 GPU, clean cancel & rank-kill recovery, and `cr-422` 4× 24 GB H3 15 s completion).
> - **An urgent job may take GPUs from a running one (2026-12-23, `cr-497`; replaces "single GPU only" of 2026-12-20, `cl-1443`):** `High` shrinks or pauses `Regular` and `Flex` at a step boundary. A run on several GPUs goes on with 2 or 1 of those it has left. GPUs left over are free for other jobs ([6.3](#63-unified-priority-scheduling-gang-resizing--step-checkpoints-cr-497)).
> - **6 GiB VRAM Target & Hybrid OOM Architecture (`cr-415`, `var-043`, `cr-422`):** Realistic upfront planning refuses upfront when the minimum viable floor genuinely exceeds the VRAM cap, paired with `varena` on-the-fly weight auto-eviction and a bounded step-level OOM fallback ladder that gives back what was lacking first (idle tensors, then weights the step doesn't read), then steps down with the weights already on the card, and empties it only if that fails too (`StepVerifier` fatal in production only past the reserved total; strict under `--verify-plan`).
> - **Unified `prompt` & Single H3 Text Field (`cr-408`, `cr-410`):** Unified primary text field `prompt` across all models (hard-cut `instructions`, loud `option_retired` refusal); MiniMax-H3 single text field using `[summary]` template (multi-beat retired).
> - **Release Flow & `rc/0.30.0` (`xs-280`):** Active RC is `rc/0.30.0` (`v0.29.0` already tagged); RCs merge into `master` before cutting releases; `strassen-dev` D17 execution pilot & W-series (`#5126`–`#5137`) remain **PAUSED** pending owner pilot-entry approval.
> - **PR Review Gate (2026-12-21):** PRs touching runtime, engine/scheduler, kernels, memory planning, storage, or eval gates wait for an independent agent review (`Review (<agent>): approve`) before merge; docs-, test-, tracker-, and CI-only PRs are exempt.

This document is the single authoritative architectural reference for Cozy Creator. It consolidates and supersedes the former `KERNEL-ARCHITECTURE.md`, `remote-development.md`, `VERSIONING.md`, `canvas-migration.md`, and `external-agent-trial.md`.

---

## Table of Contents

1. [Executive Architecture & Invariants (The 7 Single-Authority Pillars)](#1-executive-architecture--invariants-the-7-single-authority-pillars)
2. [Strassen v1 model authoring and the current plugin stack](#2-strassen-v1-model-authoring-and-the-current-plugin-stack)
3. [Two-Tier Kernel ABI, Precision Isolation & Digest-Pinned Delivery](#3-two-tier-kernel-abi-precision-isolation--digest-pinned-delivery)
4. [Unified VRAM Management (`varena::GpuMemoryManager`)](#4-unified-vram-management-varenagpumemorymanager)
5. [Single-Writer TensorFS & `.cozytensors` Storage](#5-single-writer-tensorfs--cozytensors-storage)
6. [Option B Multi-GPU Scheduling, Preemption & NCCL](#6-option-b-multi-gpu-scheduling-preemption--nccl)
7. [Unified Native Strassen LLM & Text-Encoder Architecture](#7-unified-native-strassen-llm--text-encoder-architecture)
8. [Real End-to-End Verification, User Journeys, Mutation Gates & Measured Benchmarks](#8-real-end-to-end-verification-user-journeys-mutation-gates--measured-benchmarks)
9. [Developer Workflow, Pre-`v1.0` Versioning Policy & Release Operations](#9-developer-workflow-pre-v10-versioning-policy--release-operations)

---

## 1. Executive Architecture & Invariants (The 7 Single-Authority Pillars)

Cozy Creator ships as a **single native Rust binary (`cozy`)** combining:
- **CLI & Studio Frontend (`crates/cli`, `crates/calcifer`, `web/app`):** Command-line interface, local HTTP/SSE studio server, embedded React + PixiJS canvas UI, and encrypted local project storage (`crates/project-vault`, `crates/project-mount`).
- **Zero-CUDA Machine Control Plane (`crates/engine`, `crates/tensorfs`):** Deterministic multi-GPU scheduler, single-writer checkpoint store, remote control-plane API, and peer/rental lifecycle manager.
  - **A paired peer is not the machine's owner:** a run is given Hugging Face and Civitai tokens only on the account's own machines, and only a machine's owner may write its `local/` models or upload them. A peer uploads an import only if its source serves it to that peer.
- **Strassen v1 Native Inference Stack (`crates/strassen`, `crates/strassen-kernels`, `crates/strassen-model`, `crates/models/*`, `crates/cozy-runtime`):** Zero-Python, zero-PyTorch, zero-Triton GPU execution stack targeting NVIDIA CUDA (`sm_80`–`sm_121`) and Apple Silicon Metal (`apple7`–`apple9+`).

```text
┌────────────────────────────────────────────────────────────────────────────────┐
│                 Human Studio (React + PixiJS Canvas) / Agent CLI               │
│          crates/cli (`cozy`)  <─── HTTP / SSE ───>  crates/calcifer            │
│                 └── Project Vault (`project.db` / Automerge / securefs|APFS)   │
└───────────────────────────────────────┬────────────────────────────────────────┘
                                        │ Authenticated Engine OpenAPI / SSE
                                        ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│         ONE Zero-CUDA Control Plane: Engine::NodeScheduler (`crates/engine`)   │
│   • Pure Core::apply(Tick, Event) -> Vec<Command> + SQLite WAL EventLog        │
│   • Single-Writer TensorFS StoreWriter (`crates/tensorfs`) + HostMemoryBudget  │
│   • Single-Declaration Model Catalog (`crates/cozy-model-catalog` ALL_SPECS)   │
└──────────────────┬─────────────────────────────────────────────────────────────┘
                   │ executor-api IPC (N permanent procs)
                   ▼
┌──────────────────────────────────────────────┐
│ Permanent Per-GPU Worker (Option B, 1/GPU)   │
│  • cozy-runtime PluginHost (model packages)  │
│  • Pure-Rust qwen-lm LLM & Native TE Service │
│  • cozy-wasm-host (`cozy:package@0.3.0`)     │
│  • ONE varena::GpuMemoryManager per GPU      │
│  • Digest-pinned libstrassen_kernels_sm*.so  │
└──────────────────────────────────────────────┘
```

### 1.1 The Seven Single-Authority Pillars

| # | Subsystem | Single Authority | Non-Negotiable Invariant & CI Guard |
|---|---|---|---|
| **1** | **Model Schemas & Catalog** | [`crates/cozy-plugin-spec`](../crates/cozy-plugin-spec/) + [`crates/cozy-model-catalog`](../crates/cozy-model-catalog/) (`ALL_SPECS`) | Each package declares typed Rust inputs once. The generated catalog exports static `ModelSpec` values without GPU dependencies. |
| **2** | **Model Execution** | [`crates/strassen-model`](../crates/strassen-model/) (`TypedEntrypointPackage`) + [`PluginHost`](../crates/cozy-runtime/src/plugin_host.rs) | Acyclic `#![forbid(unsafe_code)]` package contract with zero `cozy-runtime` dependency (§2.2); every servable model is a registered package (§2.5) and runs on `strassen`'s one engine. |
| **3** | **GPU Kernel ABI & Delivery** | [`crates/strassen-kernels`](../crates/strassen-kernels/) (`csrc/include/strassen_kernels_abi.h` -> `abi.rs`/`kernel_table.hpp` + `KERNEL_PINS`) | 252 typed ops codegen-locked by 64-bit `SIDECAR_SCHEMA_HASH` + `(built_sm, built_os)` + embedded `StrassenKernelManifest` via sole `kernel_table` export (ABI v4); 6 precision-isolated CMake/Ninja OBJECT targets; isolated `csrc/ptx/`; Sigstore-attested `kernel-blobs-<hash12>`. |
| **4** | **Per-GPU VRAM Management** | [`crates/varena`](../crates/varena/) (`GpuMemoryManager`) + [`gpu_residency.rs`](../crates/cozy-runtime/src/gpu_residency.rs) | One VMM allocator per physical GPU UUID; zero `cudaMalloc`/`cuMemAlloc` outside `varena` (`check-no-raw-cuda-alloc.sh`); 4-rung cost-ordered `reclaim()`; never OOM under a 6 GiB VRAM cap. |
| **5** | **Checkpoint Storage** | [`crates/cozytensors`](../crates/cozytensors/) + [`crates/tensorfs`](../crates/tensorfs/) (`StoreWriter`) | Pure-Rust zero-`faer`/zero-`pulp` format with closed canonical `ExecLayout` at ingest; single-writer daemon store with crash-safe read-only worker leases and one machine `HostMemoryBudget`. |
| **6** | **Multi-GPU Scheduling & Collectives** | [`Engine::NodeScheduler`](../crates/engine/src/scheduler/) + permanent per-GPU workers | Zero-CUDA deterministic `Core::apply` + SQLite WAL (`cozy machine replay`); on-first-use per-gang NCCL with `NCCL_GRAPH_REGISTER=0`/`NCCL_LOCAL_REGISTER=0`; runs shrink, pause and grow at step boundaries. |
| **7** | **Verification & Quality Gates** | [`crates/cozy-journeys`](../crates/cozy-journeys/) + [`web/journeys`](../web/journeys/) + [`crates/cozy-eval`](../crates/cozy-eval/) | 12 real CLI/Playwright user journeys, 13-row executable mutation gate, deterministic Rust invariant `#[cfg(test)]` suites in `ci.yaml`, and append-only tracker benchmark ledger (`bench-judge`). |

### 1.2 Acyclic Crate Layering & Safety Boundaries

The Rust workspace (`Cargo.toml`, Rust `1.99.1`, edition `2024`, `mimalloc` with `no_thp` on the `cozy` binary) enforces strict directional layering so control-plane crates remain GPU-free and model crates remain host-free:

```text
Layer 0 (Pure Metadata, Zero GPU/Net):  cozy-plugin-spec ── cozy-inputs-derive ── cozy-model-catalog ── cozy-codegen
Layer 1 (Pure Storage & OS Seams):      cozytensors ── platform ── project-vault / project-mount ── api ── executor-api
Layer 2 (GPU Core & Kernel ABI):        varena ── strassen-kernels (unsafe ABI) ── strassen ── strassen-media ── strassen-components
Layer 3 (Acyclic Model Authoring):      strassen-model  ──▶  crates/models/* (100% #![forbid(unsafe_code)])
Layer 4 (Execution Hosts & Daemons):    cozy-wasm-host ── tensorfs ── cozy-runtime (PluginHost)
Layer 5 (Control Plane & Product):      engine (zero CUDA) ── calcifer (+ web/app dist) ── cli ── cozy (unified binary)
Layer 6 (Verification & Tooling):       cozy-journeys ── cozy-eval ── tensorfs-tools ── cozy-sdk
```

Every safety invariant is mechanically gated in [`.github/workflows/ci.yaml`](../.github/workflows/ci.yaml):
- **`#![forbid(unsafe_code)]` Safe Core:** Enforced by [`scripts/ci/check-strassen-invariants.sh`](../scripts/ci/check-strassen-invariants.sh) in every model crate's `lib.rs` and `plugin*.rs`, `crates/cozytensors`, `crates/strassen-model`, `crates/cozy-plugin-spec`, `crates/cozy-model-catalog`, `crates/cozy-wasm-host`, `crates/cozy-eval`, and `crates/cozy-journeys`.
- **A Call Writes in Its Own Folder:** The engine gives each call a folder that goes with it (`resolve_work_dir`, `RequestHost::work_dir`); a call without one keeps it in memory. What a stopped engine's runs and their calls left goes as the next one settles them (`Engine::drop_left`), and a purge takes a run's folders where its project keeps them. Only a run's own folders are removed: links in a project's `.vault-machine` are refused. An input video is unpacked there when it's asked for, and a batch's questions have only their own there. `check-strassen-invariants.sh` forbids a shared temporary folder in model, media and runtime code outside tests.
- **Audited FFI Boundaries ([`unsafe-boundaries.txt`](../unsafe-boundaries.txt)):** [`scripts/memory-safety.sh`](../scripts/memory-safety.sh) diffs every Rust file containing `unsafe` against the exact allowlist (`strassen-kernels/src/abi.rs`, `strassen/src/{cuda,metal,nccl}_ffi.rs`, `varena/src/{backend,metal,weights,ledger/table}.rs`, `tensorfs/src/{fetch,store}/mod.rs`, and `platform/src/*` OS seams). Any new `unsafe` file fails CI until explicitly reviewed and registered.
- **Zero-Python Shipping & CI Policy:** Neither `cozy`, nor GPU inference, nor `ci.yaml`, `cozy-publish.yaml`, `dev-build.yaml`, `journeys.yaml`, `rc-dev.yaml`, `scripts/dev-local.sh`, nor `scripts/dev-remote.sh` executes Python. `scripts/ci/check-strassen-invariants.sh` enforces a shrink-only allowlist of 1 ad-hoc external fal.ai benchmark script (`scripts/oracle-parity.py`) outside `sdk/python/`.
- **Allocator, PTX, Process & Supply-Chain Guards:** `scripts/ci/check-no-raw-cuda-alloc.sh` blocks raw CUDA allocations outside `varena`; `scripts/memory-safety.sh` forbids model crates and runtime code from calling raw `varena::reclaim_idle` or `reclaim_driver_room` directly; `scripts/check-ptx-isolation.sh` blocks inline `asm` outside `csrc/ptx/`; `scripts/ci/pinned-actions.sh` requires 40-hex SHAs on all GitHub Actions and `@sha256:` digests on all container images; `ci.yaml` enforces `PR_SET_PDEATHSIG` isolation to `crates/platform/src/process/linux.rs`; and `scripts/ci/errexit-lint.sh` prevents silent `set -e` bugs across repository shell scripts.
- **Post-Quantum TLS:** `rustls` compiles with `aws_lc_rs` and `prefer-post-quantum` across Hub and peer transport.

### 1.3 Audited `unsafe` Boundary Map (`unsafe-boundaries.txt`)

Every Rust file allowed to write `unsafe` across the entire workspace falls into one of five narrow, auditable boundaries verified by `scripts/memory-safety.sh`:

| Boundary Group | Files in `unsafe-boundaries.txt` | Purpose & Safety Invariant |
|---|---|---|
| **Kernel Sidecar ABI** | `crates/strassen-kernels/src/abi.rs` | Dynamic `libloading` load + 32-byte header verification (`abi_version`, `struct_size`, `SIDECAR_SCHEMA_HASH`, `built_sm`, `built_os`, `manifest: *const StrassenKernelManifest`) before dispatching any kernel slot. |
| **GPU Driver FFI** | `crates/strassen/src/{cuda,metal,nccl}_ffi.rs` | Thin `libcuda`, Metal Objective-C, and `libnccl.so.2` FFI wrappers; validates tensor handles and bounds before dereferencing any `CUdeviceptr`/`MTLBuffer`. |
| **VMM & Metal Allocator** | `crates/varena/src/{backend,metal,weights,ledger/table}.rs` (`+ tests.rs`) | Sole owner of CUDA VMM (`cuMemAddressReserve`/`cuMemCreate`/`cuMemMap`), Metal heaps, shared-memory ledger tables, and physical `CUuuid` probing. |
| **TensorFS `mmap`** | `crates/tensorfs/src/{fetch,store}/mod.rs` | Read-only memory mapping of sealed, lease-protected `.cozytensors` weight files. |
| **OS Seams (`platform`)** | `crates/platform/src/{alarm,contain,durable,gpu,handles,heap,ipc,lock,mounts,net,paths,private_exec,process,service,signal,trash,watch}` | OS-specific locks, `mimalloc` heap return (`heap::give_back`), `PR_SET_PDEATHSIG` (`process/linux.rs` only), file handles, mounts, and GPU discovery. |

---

## 2. Strassen v1 model authoring and the current plugin stack

> *Implemented across `cr-402`, `cr-405`–`cr-410`, `cr-415`, `cr-416`, `cr-419`, `cr-420`.*

### Target interface for new model authors · design only

Use the [model authoring contract](https://github.com/cozy-creator/tracker/blob/master/design/strassen-model-authoring.md) for the next migration. Sections 2.1 onward describe existing machinery and evidence at their cited revisions. The two-function interface and generated bindings are planned. Design approval does not start the deferred execution pilot (D17 static planning; §2.4 describes the recorded planning every built-in model uses) or change release gates.

The smallest model crate contains `Cargo.toml` and `src/lib.rs`. Its ordinary author writes a typed entrypoint for the public operation and a forward function for the network. A simple operation can inline the math into its entrypoint. Helpers, configuration types, explicit state, additional public operations and tests can grow with the actual model. No separate schema file, tensor inventory, author-written plugin, dry-run implementation, kernel list or training strategy is required.

| Who owns it | One place to change the behavior |
|---|---|
| Model author | Named weight uses, tensor operations, true mathematical constraints, sampling, conditioning and typed input/output behavior |
| Package tooling | Derive static input and output schemas and registration from those declarations. Project the lightweight catalog, CLI, Canvas and SDKs without linking model execution into metadata readers. Preserve public IDs, aliases and slots. A built-in has Cozy's version; a published `.wasm` package keeps its own. |
| TensorFS and conversion tools | Normalize external names once. Preserve logical tensor identity through packing and quantization. The caller supplies conversion policy independently. A saved adapter names the targets to apply. |
| Strassen | Bind weights and validate dimensions and semantics. Record each concrete tensor stage from the same forward definition used for execution. Resolve kernels, workspace, layout and dependencies before launch. |
| Engine and varena | Choose a feasible placement, own grants and device memory, drain on cancellation and confirm release before crediting reuse. |

During CUDA teardown the executor releases its buffers while the engine still owns the compute and copy streams. Persistent releases record final events on those streams. Opening a fresh engine on the same device must work after the last host is dropped.

The synchronous worker call binds its existing request flag for the duration of the operation (`strassen::exec::with_request_cancellation`). Strassen checks it during planning, around each host weight read and between dispatches. Nested calls restore the previous flag even on unwind. A separate thread needs its own binding. The active graph can stop only at a safe boundary, and the scheduler keeps the GPU occupied until the worker settles.

An entrypoint can run a host loop and call shared stages. Planning must never re-execute media reads, sample randomness, mutate a shared state cache or emit a result. Plan each reachable execution regime or enforce a checked bound with re-admission at a safe transition. Execute the selected list eagerly or by capture and replay of that list. Changing a layout, precision, adapter, state capacity or device must invalidate any incompatible binding.

Binary `Net::add`, `Net::subtract` and `Net::mul` require identical shapes and dtypes. Use `Net::expand` or `Net::concat` to expand operands explicitly, `Net::cast` to change the dtype and `Net::scale` / `Net::scale_by` for scalar multiplication. Schedule verification checks the original logical operands before row tiling. Direct CPU dispatch also checks the supplied operand views and CUDA checks geometry at binding.

For the first Qwen Image slice, prove a change in one weight name or projection shape affects both planning and execution. Keep failure diagnostics, block residency sizes, timing limits and copy fences when [retiring the second block description](https://github.com/cozy-creator/tracker/blob/master/tracker/cozy-runtime/cr-424-retire-shadow-block-graphs.md). Run an edit and a prefix-reuse control. Preserve existing paths for unmigrated models. Migrate a multi-GPU model only with 2- and 4-GPU parity against its current path. See [cr-402](https://github.com/cozy-creator/tracker/blob/master/tracker/cozy-runtime/cr-402-strassen-v2-core-and-model-plugin-api.md) and [cr-423](https://github.com/cozy-creator/tracker/blob/master/tracker/cozy-runtime/cr-423-model-owned-catalog.md).

### Adapter staging

The checkpoint store names the adapters of each weight, for one base revision, slot, adapter epoch, subset and encoding. Setting adapters only checks that they fit. Each layer's size is checked again whenever a weight's adapters are looked up, since the weight can be mounted later. On a GPU, the upload of an adapted weight is its checkpoint bytes followed by a merge in place, on the copy stream, in the buffer where the weight is used. Weights that a plan streams every step are merged once before the run and read back to the RAM cache; those that don't fit there are merged in their streaming slot each time, with memory reserved before the run. A CPU engine merges as it loads. After a merge in place the checkpoint's bytes are gone from the card, so a plan sees a weight only once its merge has been launched without an error. A merge that fails or is canceled drops the weight, which is then uploaded again, and fails the run with the LoRA's name and what to do. Invalidating the binding revokes lookup immediately, while host accounting keeps charging retired payloads until the last reader releases them.

### External text conditioning

The native text service checks eligible memo entries before planning a GPU pass. On a miss, Strassen uses the selected encoder plan, live tensors, surviving outputs and the parent grant to decide whether the parent needs to make room. A scoped host borrow handles nested encodes without trying to reacquire the caller’s lock. The model still calls `encode_text`. A hit can require device space to import the result.

### Dense image attention

Use `req.dense_attention()` once and pass the selection to blocks. Each block records `attention.apply(ops, layer, q, &[(k, v)])?` with its local layer index. Automatic selection uses the shared profile, hardware and weight-lane table with the actual sequence length and protected layers. The dense image path currently implements explicit Flash Attention and INT8 MMA. Reject other explicit pins during preparation, including a lossy selection with the exact profile. Confirm the served kernels in `cozy run show --full --json` before claiming a backend comparison.

### Resolving a native package and its checkpoint

Keep public package identity, the chosen callable, stored weights and binary identity separate. The typed public schema is normalized once for binding and description. An explicit native selection names a permitted implementation. Use the current catalog and its slot declarations for unambiguous native transformer bindings. A mismatched primary weight set must refuse before execution. Preserve special handling for shared trunks and separately supplied companion models until each role has its own binding test. Raw checkpoint inspection and unidentified imports still need recognition logic. Never use a foreign class string or an arbitrary repository URL as authority to load executable code.

For a composed adapter view, resolve the exact canonical tensor first. Use a base-layer alias only where the composition declares that convention. Read shape, encoding, payload and planning data from the same physical key. Record incomplete or ambiguous target coverage. Two explicitly different adapter identities cannot supply opposite factors of a single update. External format names and configuration are useful for import and faithful export. Keep model semantics such as RoPE, normalization and tokenizer choices even when the original framework is absent.

When a weightless native entrypoint delegates work to public functions in other packages, Engine schedules each call separately. Only the calling entrypoint's compiled declarations authorize external calls. An installed manifest cannot add targets or substitute an installation for that built-in. Children open their own weights and inherit only model choices addressed to their own package and function. Typed media IDs can name original inputs and granted results. A digest alone grants no access.

When a native wrapper runs segment functions inside the parent process, Engine binds those functions' slots on the parent. It binds only those whose `needs` rule holds for the request: H3 `generate` gets one of its two trunks, never both. A model choice may name a slot, its path, the child's path, or that path behind the child's package, and Engine resolves each to one bound slot. It refuses two different choices for one slot, an unknown slot name, and a model or LoRA for a child's slot the request doesn't run, unless a bound slot takes the same one. It does not refuse or report a choice for one of the function's own slots that the request doesn't need: `_/fibo-2/image` with `turbo` on runs without a LoRA chosen for `full` (cr-485). A caller's LoRAs are appended to the package's own adapters on the mounted trunk.

The output lane identifies a representation. A named recipe identifies the caller's conversion choice within that lane. A release can provide conversion data via the existing manifest, and a model remains usable without it. Preserve exact pins, defaults, declared conversion outputs, supported kinds and runtime refusals. Test changes against the actual published interface and resolved canonical names.

### Prompt attachments in Canvas

Canvas offers `<FirstFrame:Opening>` and `<LastFrame:Closing>` for tools with those frame slots. For an Edit tool with a required single video source, choose `<Edit:Video1>` in the prompt. The source appears once in the references column. Saved hyphenated, underscored and plate spellings remain readable. A conflicting second source shows a warning, and Calcifer validates the final request.

### Ordinary video authoring in Canvas

Player is the entry view for a video. Timeline expands its existing frame controls into Source and Generate rows with a shared per-span prompt. The selected take is only an implicit source until the first authored edit. When a rendered take differs from the pinned source, Timeline defaults to playing that selected take with an explicit View source toggle (switching automatically when trimming or editing source settings) while keeping the source pin immutable. Dragging either edge scrubs the affected interval in frames and commits one history step on release. Clearing an edit exposes its source without shifting later ranges. A gap or a pending edit is labeled while previewing. Only Render interval requests generation. The editor does not auto-join drafts or convert a box to the legacy Edit tool.

### Character preparation

The vision child uses constrained JSON for selecting source photos and locating the head. The package checks subject count, bounds and dimensions before cropping. Malformed replies report a failed analysis separately from an ambiguous photo.

The Character workflow accepts original stills of one subject. It crops the head without upscaling, generates a neutral full-body 3:4 (~4 MP) front view from the wide original and cropped head on a plain pure white seamless studio background, then generates a matching 180-degree rear 3:4 (~4 MP) view conditioned solely on that front view and stitches them side-by-side (~8 MP). Neutral and smiling 1:1 (1 MP) portraits are drawn independently from the best corresponding crops with head/face accessories removed on a plain pure white studio background and stitched into fixed 1024×1024 panels (2048×1024). The description refers to the generated front, back, and neutral portrait views. The only published assets are the two sheets. A new Look splits the approved body sheet at its vertical midpoint via the internal crop child, edits the front and back views independently at 3:4 (~4 MP each), and stitches them side-by-side while reusing the selected face sheet.

### Reusable results

A marked forward may populate a host snapshot. Strassen checks the current entry and byte limits and reserves host credit for unique payloads before copying. Repeated handles preserve their output positions and share the charge. If the snapshot cannot fit, the live result is still returned. Required host-tier spills reclaim oldest unborrowed snapshots before failing, and full caches turn over oldest unborrowed snapshots when host credit is tight, so explicit readbacks and spills remain independent of this optional fill.

### Video in and out

Outside a model, a video is counted in its own frames, at its average rate: on the Canvas, in Calcifer and `cozy render`, in a pickup's `out_frame` and in a result's `seams`. So in a clip whose rate changes a count still stands for a time. A model on another clock converts by time: `decode_video_file_resampled_rgb8` gives it the frames its clock shows, by when they really come.

`strassen_media::splice_video` makes every result that keeps part of a video (H3's pickup and retake). It lays the new part over the source's own frames, so their size, times, length and colours stay as they were, and encodes the whole once more (H.264, CRF 14): packets can only be copied from a keyframe on. The loss adds up over repeated pickups: a take's first frames are 44.3 dB from the original after one and 38.7 dB after eight. The model hands over one of its frames more on each side of a join, for the sound to cross over, in a file written with `for_splicing`. A clip without colour tags is read as BT.709 from 720 lines up and as BT.601 below, as browsers show them.

### 2.1 Single-Declaration Schemas (`cozy-plugin-spec` -> `ALL_SPECS` -> Multi-Language Codegen)

Quantization is a package operation. The caller can choose a local or published recipe package independently of the source checkpoint. `cozy model quantize MODEL --package PACKAGE --lane int8` preserves automatic selection. Add `--recipe klein_int8` to require that named recipe, for example when the FLUX.2 package offers both Dev and Klein for the same output lane. This selects an existing conversion. It has no effect on inference defaults, training targets or which layers an adapter updates.

Before Strassen v1, a single model parameter was duplicated across Rust parsers, hand-edited `crates/api/builtins/*.json`, Calcifer routes, CLI help, prompt rewriters, and external SDKs. Strassen v1 derives every surface from **one Rust type**:

1. **`crates/cozy-plugin-spec` + `crates/cozy-inputs-derive`:** Each model declares its request struct using `#[derive(ModelInputs)]` (`#[cozy(entrypoint = "generate", default = ..., range(1..=50), alias = "...")]`), its output type (`ModelOutput`), its `PromptingSpec`, and a static `ModelSpec`. Because this crate pulls in zero GPU/CUDA/network dependencies, `api`, `cli`, `calcifer`, `engine`, `cozy-runtime`, and `cozy-eval` project `cozy.package/1` manifests directly in-process. Fields take Cozy's request names (`steps`, `guidance`, `image`, `mask`), never Diffusers' (`num_inference_steps`, `guidance_scale`, `init_image`, `mask_image`), as names or aliases. Re-noising an existing picture or latent is `denoise`; `strength` is a LoRA's weight. Calcifer migrates old boxes, take fields and frozen asks together on open. The synced project header records `request_vocab: 2` (one per renaming step) so later takes keep their effective values, even when shared defaults still serve custom tools.
2. **`crates/cozy-model-catalog` (`CATALOG` / `ALL_SPECS`):** The single ordered registry of all **14 built-in models** (`11` `RuntimeKind::Strassen` + `3` `RuntimeKind::NativeLlm`), supporting lookup by canonical ID (`_/flux.3-klein`), short name, versioned ref (its number is ignored), alias, or executor application entrypoint (`find_spec`, `find_spec_by_application`). All 9 native prompt rewriters are consolidated into `ModelSpec::prompting` + `prompt_compiler` (`cr-405` Wave 3).
3. **`crates/cozy-codegen` + `crates/cozy-sdk` + `sdk/{python,typescript}`:** [`scripts/codegen.sh`](../scripts/codegen.sh) walks `ALL_SPECS` to generate typed Rust (`crates/cozy-model-catalog/src/targets.gen.rs`), TypeScript (`sdk/typescript`), and Python (`sdk/python`) client stubs. `crates/cozy-sdk` provides a dual-target Rust SDK compiling cleanly to both native hosts and `wasm32-wasip2` components (demonstrated in [`examples/hero-shot-workflow`](../examples/hero-shot-workflow/)).

#### Catalog assembly (cr-423)

The [ordered package list](../crates/cozy-model-catalog/src/models/mod.rs) declares each public module once and emits the checked registry. Public package identity is independent of the Cargo crate name. Several packages can share an implementation, as H3 and the Qwen LLMs do. Adding an unrelated file cannot publish a package.

The [Klein package](../crates/cozy-model-catalog/src/packages/flux_3_klein.rs) imports [typed inputs and metadata](../crates/models/flux-3-klein/src/catalog.rs) and supplies its conversion recipes. Both are required Rust sources under `crates/`. A missing input fails compilation. Models without conversions need no recipe. No model library, directory scan or custom build step is required to read the catalog.

On a tool with one required video `plate`, use `<Edit:Video1>` in the prompt to supply that input. A take number or frame range stays attached. A separate ordinary mention can still reference that same video. Only one edit target is allowed. Conflicting explicit inputs are refused. Old saved plate mentions remain readable. The selected tool and edit mode stay unchanged.

#### Self-description (cr-426)

`cozy __cozy_runtime --describe` prints one `cozy.describe/1` line: each package the runtime's registered plugins serve, as its `cozy.package/1` interface plus aliases, application and 16-hex `schema_hash`. Step A+B (`#5526`) landed `api::registry::Registry`, `engine::registry::Builtins`, and `GET /v1/packages` fed by `--describe` (replacing `native_executor`'s duplicate describe cache) and moved `crates/cozy-runtime/src/server.rs` off `api::builtins` across all 11 migrated built-in packages (`#5524`). The [design](https://github.com/cozy-creator/tracker/blob/master/tracker/cozy-runtime/cr-426-packages-describe-themselves.md) tracks Step C (moving Calcifer & CLI consumers onto `GET /v1/packages`) and deleting `CATALOG`.

### 2.2 `strassen-model` Package Contract

[`crates/strassen-model`](../crates/strassen-model/) defines the host/model boundary with **zero `cozy-runtime` dependency**. A model crate hands the host one [`TypedEntrypointPackage`](../crates/strassen-model/src/entrypoint_pkg.rs): its `ModelSpec`, its `#[entrypoint]` operations and the callbacks it needs.

1. **Prepare, before anything loads:** the [boundary](../crates/strassen-model/src/boundary.rs) parses the request once into the operation's typed inputs and resolves staged media. The operation's prepare callback returns `EntrypointPrepareHints` (geometry, LoRA activations, prepared resources), and `validate_before_load` can refuse the request. Use [canvas and edit geometry](../crates/strassen-model/src/geometry.rs) for bounded image sizes.
2. **Mount:** `mount_plan` names the weight slots to read and the warm-session key. The host mounts them into one [`HostAuthorSession`](../crates/strassen-model/src/author_host.rs).
3. **Run:** the `#[entrypoint]` records its networks with `Net`. Between requests the host keeps the session warm, and on reclaim it can release the session's scratch or demote its weights to host RAM.

[`RunCtx`](../crates/strassen-model/src/ctx.rs) carries what the host supplies to a run: weights (`WeightSlots`), text encoding (`TextEncoderService`), progress (`RunProgressSink`), VRAM relief (`VramReliever`) and the multi-GPU group (`UlyssesContext`).

A weightless entrypoint can stage an image with `hints.stage_image` during resolved preparation. A successful child hands back image handles and Engine grants. The parent can pass a handle's `staged_ref()` to a sibling by digest, open verified PNG or lossless WebP bytes, or return a typed record with named top-level image fields and ordinary metadata. A path in result JSON never authorizes a read. Inline bytes and mapped slabs remain shared, while spilled files are read on demand.

### 2.3 `strassen::toolkit` & CUDA graph replay

[`crates/strassen/src/toolkit/`](../crates/strassen/src/toolkit/) holds shared diffusion math and noise:

- **PyTorch CPU RNG port (`toolkit/noise.rs`):** `Noise::torch_cpu`, Strassen's only noise generator, ports PyTorch's CPU MT19937 + Box-Muller `torch.randn`. Bit-for-bit parity is tested only on `torch.randn(5)` at seeds 0 and 42 (the scalar path); the 16-wide block and tail paths are tested for determinism and moments, not against PyTorch output.
- **Schedulers, Named CFG, RoPE & VAE Tiling (`toolkit/diffusion.rs`):** Unified `TimestepSchedule` (flow-matching shifts, Karras/EDM, Euler/UniPC, ascending and descending schedules), named **`CfgArgs`** (preventing silent positive/negative conditioning swaps), cached RoPE frequencies, and blended spatial/temporal VAE tiling.

The execution engine captures and replays CUDA graphs itself ([`exec/graphlets.rs`](../crates/strassen/src/exec/graphlets.rs)): each contiguous run of compute ops in a plan's schedule becomes one graph, keyed by the graph fingerprint, plan layout and the virtual addresses it reads (arena, ring slots, staged offsets, pinned weights). An address that changed misses the cache and is captured again, so a replay never touches a stale mapping. Only inputs that kernels use in place may move: a graph follows those (§7.1, `cr-531`).

### 2.4 Static memory planning (`exec/`)

A model's `forward()` is recorded into an `OpGraph`, and everything after that works from the recording:

1. **Plan** ([`exec/planner.rs`](../crates/strassen/src/exec/planner.rs)): a liveness allocator places every activation and workspace in one arena (a value of up to 64 KiB stays until the last reader of its slices, so that they are read where they lie), and the planner emits a `PlanLadder` of residency tiers, fastest first: `FullResident`, `PartialResidentPin`, `FullDoubleBuffered`, `SingleSlot`, `ActivationStriped`. It refuses upfront only when the smallest workable plan does not fit the cap.
2. **Check** ([`exec/check.rs`](../crates/strassen/src/exec/check.rs)): `verify_schedule` checks weight bindings, kernel choices, arena overlap and the events between the compute and copy streams before anything runs. Operations merged into one step read some values later than the recording does: [`schedule_opt/late_reads.rs`](../crates/strassen/src/exec/schedule_opt/late_reads.rs) names them, the arena keeps them until then, and the check refuses a merged step that writes over what it has yet to read. The one-row sources of segmented modulation, whose last reader depends on the arena's own aliases, are kept in `planner.rs`.
3. **Run** ([`exec/executor.rs`](../crates/strassen/src/exec/executor.rs)): `OomStepDownRunner` starts at the fastest tier and moves to the next one only on out-of-memory. Nothing is allocated between `Ready` and `TerminalJoin`.

**A long run says that it goes on** (cr-596, [`exec/signs.rs`](../crates/strassen/src/exec/signs.rs)): the engine ends a run that shows no progress for 240 s, and a video's step can take longer. So after every 20 trillion multiplications and additions, or 2 GB of weights sent for a step, there is a sign: behind a block of a long graph, or behind the last of many short ones. It is a mark among the kernels, which a recorded CUDA graph keeps: once the card has got there, it sets four bytes of page-locked memory itself, so it never waits for a thread of the computer's. A card that hangs sets nothing, and its run is ended as before. A thread of the run's own looks once a second and passes a new sign on, as a frame without a stage, step or phase, so the page and the scheduler see nothing new. The mark stays as long as the process. A run ends by waiting for the card, so none is left for the next one. What a person sees of a long stage is a count that its author gives; work outside the executor has to give one too.

[CUDA schedule analysis](../crates/strassen/src/exec/schedule_opt.rs) runs once per concrete, untiled schedule before verification (cr-488). All compute segments and decode fusion passes read the same producer, consumer, last-use and original slice information. That keeps readers across copy boundaries visible. Alias and fusion decisions belong to each segment. The analysis is dropped after planning each residency tier. A graph's tiers are chosen first, then planned side by side. A plan is verified the first time it runs and keeps that receipt; a clone of it starts unverified (cl-1481).

### 2.5 Built-in model packages

`PluginRegistry::default_builtin()` ([`crates/cozy-runtime/src/plugin_host.rs`](../crates/cozy-runtime/src/plugin_host.rs)) registers these packages:

| Package | Crate | What it does |
|---|---|---|
| `_/birefnet` | `birefnet` | Foreground matting |
| `_/flux.3-klein` | `flux-3-klein` | Rectified-flow image, turbo and full, with LoRAs |
| `_/qwen-image-2` | `qwen-image-2` | Qwen-VL conditioned image generation and multi-reference edit, Restore upscaling |
| `_/minimax-h3`, companion `_/orbit` | `minimax-h3` | Joint video and stereo audio, upscale, 360° orbit around one source picture |
| `_/minimax-h3-image` | `minimax-h3` | Still images from H3 |
| `_/p-h3-image` | `minimax-h3` | P-H3 image generation and adapter stack |
| `_/relayvsr` | `relayvsr` | 4× video upscaling via Wan 2.1 + FlashVSR NA3D decoder (`kopper/relayvsr`) |
| `_/seedvr2` | `seedvr2` | One-step 7B NaDiT + 3D Causal VAE video & RGBA image restoration (`bytedance-seed/seedvr2-7b`) |
| `_/qwen3`, `_/qwen3.5`, `_/qwen4` | `qwen-lm` | LLM and VLM chat, prompt rewriting |

*(Note: On `rc/0.30.0`, **14 built-in packages** are migrated to pure `#[entrypoint]` + `TypedEntrypointPackage` and active in `PluginRegistry::default_builtin()`: `_/character`, `_/prompt-enhancer` (weightless), `_/birefnet`, `_/flux.3-klein`, `_/qwen-image-2`, `_/minimax-h3` (+ companion `_/orbit`), `_/minimax-h3-image` (explicit companion BF16 VAE precedence in `cr-477` `#5517`), `_/p-h3-image`, `_/relayvsr` (`#5689`), `_/seedvr2`, and `qwen-lm`'s 3 independent packages `_/qwen3`, `_/qwen3.5`, `_/qwen4` (`cr-470` `#5520`). PEFT LoRA loading is consolidated onto one strict `parse_checkpoint_peft_lora` loader enforcing `adapter_slot` pairing, duplicate refusal, and scalar `.alpha` (`cr-476` `#5522`). Remaining unmigrated legacy plugins stay excluded from workspace `Cargo.toml` until ported onto `#[entrypoint]`.)*

**Parked:** the crates `anima`, `fibo-2` (and its companion `_/rmbg-3`), `flux-2`, `hidream-o1`, `hunyuan-image-3`, `hy-nomas`, `ideogram-4-6`, `kandinsky-6`, `krea-2`, `ltx-2.5`, `moss-image` and `sdxl` are outside the workspace. They were written for the engine that has been removed, so they don't build until they are ported to `Net` and `#[entrypoint]`.

`face-detailer` and `face-swap` are also parked outside the workspace (`cr-566`): `cozy-eval` owns its lean native YuNet/Umeyama/ArcFace FaceID scorer directly in [`metrics/face_models/`](../crates/cozy-eval/src/metrics/face_models/), and `_/face-identity` isn't registered. It, the parked packages and `_/qwen3.6` have left the catalog, but their names stay their own (`REMOVED` in [`builtins.rs`](../crates/api/src/builtins.rs)): Calcifer refuses a run, render or prefetch of one with `model_unmigrated` before it asks a Hub or rents anything (a package that calls one is refused on the machine), a `.wasm` package can't be installed under them, and a saved box's `instructions` still becomes its `prompt`, ready for the next model.

**Weights run under their package's plugin (`cr-425`):** `Load` refuses with `weight_validation_failed`, before planning or any allocation, when the package's `family` names a registered plugin and its checkpoint resolves to another. Families compare through the registry, so `_/orbit` (`minimax-h3`) and `_/rmbg-3` (`fibo-2`) bind their host plugin's weights; P-H3 Image is checked after its H3 trunk is upgraded; packages without a registered family keep detection.

---

## 3. Two-Tier Kernel ABI, Precision Isolation & Digest-Pinned Delivery

> *Implemented across `cr-403`, `cr-404`, `cr-411`–`cr-414`, `cl-1446` in [`crates/strassen-kernels`](../crates/strassen-kernels/) and [`crates/cozy-wasm-host`](../crates/cozy-wasm-host/).*

Strassen enforces a strict two-tier boundary between **Tier 1 internal compiled hardware sidecars** (owned and signed by Cozy) and **Tier 2 external third-party packages** (sandboxed `.wasm` components and validated data-only GPU kernels).

### 3.1 Kernel Authoring Policy & Approved vs. Rejected Stacks

Before authoring a single line of CUDA or Metal in [`crates/strassen-kernels/`](../crates/strassen-kernels/), operations follow a strict upstream-first placement decision tree:

| Priority | Condition | Location | Mandatory Provenance & Gates |
|---|---|---|---|
| **1** | Runtime-loaded vendor library (`cuBLASLt`, `cuDNN 9`) hits peak speed | `csrc/shims/` (`sk_cudnn`) | Lazy `dlopen`/`LoadLibrary` trampoline (zero `DT_NEEDED libcudnn`/`libnvrtc`), explicit `*_workspace_bytes`, zero internal `cudaMalloc` |
| **2** | Unmodified, SHA-pinned upstream source (`CUTLASS 4.x`, `comfy-kitchen`, `ggml-cuda`) covers the op | `csrc/shims/` (`sk_upstream`, `sk_ggml_cuda`) | Exact tag + 40-hex commit in [`UPSTREAM-PINS.toml`](../crates/strassen-kernels/UPSTREAM-PINS.toml), CMake `git rev-parse HEAD` check, thin zero-PyTorch `extern "C"` shim |
| **3** | Upstream kernel requires a minimal Cozy delta (e.g., ConvRot epilogue, Windows MSVC TMA carrier) | `csrc/adapted/` (`sk_adapted`) | Mandatory provenance tracking in `UPSTREAM-PINS.toml` + Rule 17 validation gate |
| **4** | Genuinely Cozy-unique format or fusion (Sol block-sparse attention, W4A8 ConvRot, SVDQ, fused LLM ops, FP32 vocoder) | `csrc/custom/` (`sk_exact`) | Full Rule 17 4-gate validation: (a) exact reference numerical parity, (b) 0 B `ptxas` spill audit across all 8 SMs, (c) CUDA Graph eager-vs-replay bit-equivalence, (d) real-GPU `cozy-eval bench` speedup |

**Explicitly Rejected Stacks for Shipping Strassen Runtimes:**
- **Triton:** Requires Python + LLVM JIT, adds cold-start latency, spills registers unpredictably across SMs, and breaks Strassen's zero-Python single-binary sidecar model.
- **CuTeDSL-Python:** Useful only for external offline research; any validated schedule must be lowered to native C++20 CuTe/CUTLASS before entering `crates/strassen-kernels/`.
- **Scattered Inline PTX:** Inline assembly outside `csrc/ptx/` is blocked in CI (`scripts/check-ptx-isolation.sh`).
- **CUDA-Rust (`rust-gpu`):** Cannot consume upstream CUTLASS/CuTe/ggml headers or Hopper/Blackwell `wgmma`/`tcgen05` intrinsics cleanly. Rust owns host orchestration, safety, and `varena`; CUDA C++17/20 and Metal MSL 3.1+ own device code.

### 3.2 Tier 1 Codegen ABI (`strassen_kernels_abi.h` -> `kernel_table.hpp` + `abi.rs`)

[`crates/strassen-kernels/csrc/include/strassen_kernels_abi.h`](../crates/strassen-kernels/csrc/include/strassen_kernels_abi.h) is the single real C/C++20 ABI header for all **252** exported GPU kernel operations (`cr-440`), directly `#include`d by `kernel_table.hpp`, `kernel_table.cu`, and every `.cu`/`.cpp` unit so `nvcc`/`clang`/`msvc` enforce signature parity at compile time. `crates/strassen-kernels/codegen` executes automatically during both CMake (`sk_codegen`) and Cargo (`build.rs`) builds to emit:

- **`kernel_table.hpp` & `kernel_table.cu`:** Packed C++ dispatch struct (`KernelTable`, ABI v4, sole public export `kernel_table`) with fixed 32-byte validation header, explicit `extern "C"` function-pointer typedefs + 252 per-kernel `static_assert(std::is_same_v<decltype(&::<fn>), decltype(KernelTable::<fn>)>)` signature checks, and internal/hidden `strassen_kernel_manifest()` gated identically by `(STRASSEN_BUILT_SM, _WIN32, HAVE_*)` and exposed strictly via `KernelTable::manifest`:
  ```text
  offset 0..4   abi_version : u32   (checked against SIDECAR_ABI_VERSION)
  offset 4..8   struct_size : u32   (exact sizeof(KernelTable))
  offset 8..16  schema_hash : u64   (64-bit deterministic SIDECAR_SCHEMA_HASH over all 252 signatures)
  offset 16..20 built_sm    : u32   (embedded compiled target SM, e.g. 89, 90, 100, 120)
  offset 20..24 built_os    : u32   (embedded compiled target OS tag)
  offset 24..32 manifest    : *const StrassenKernelManifest (self-reporting capability manifest)
  offset 32..   fn_ptrs[]   : *const c_void (252 typed function slots)
  ```
- **`required_symbols.cmake`:** Link-time verification ensuring no compiled sidecar omits a required symbol (every `STRASSEN_KERNEL` requires explicit `sm` and `os` constraints, with `"all"` permitted).
- **`crates/strassen-kernels/src/abi.rs`:** Generated typed FFI bindings and fail-closed loader validation verifying `abi_version`, `struct_size`, exact 64-bit `SIDECAR_SCHEMA_HASH`, `(built_sm, built_os)` matching the active GPU and OS, non-null pointers for every required SM symbol, and full `StrassenKernelManifest` header (`kernel_count == 252`), SM-eligibility, and slot-activity consistency (returning typed `SidecarError` on mismatch).

#### Kernels that start before the last one has ended (`cr-522`)

From `sm_90` on a kernel may be launched while the one before it still runs, and then waits on the card before it touches memory (NVIDIA's programmatic stream serialization). Which ones do is decided where they are launched:

- **The runtime knows what stands last.** `varena::stream_tail` keeps for each stream whether its last work was such a kernel. `StreamHandle::launch` hands that to the library (`strassen_stream_tail`) and runs one export. Everything else goes through `other_work`, in the driver wrappers and in `StreamHandle::raw()`: copies, events, the start and end of a capture, a graph's launch, cuBLASLt, cuDNN, NCCL and every export not converted. After those, and wherever nothing is known, a kernel is launched as before.
- **CUTLASS's products (`strassen::launch_product`) start early by card generation, whatever stands before them.** On `sm_90` and `sm_120` they do: the loading warps wait, and the others read scales and bias only after the product of what those loaded. On `sm_100` and `sm_103` they don't: the epilogue warps of CUTLASS's kernel for tensor memory read scales and bias before anything has waited (`cr-548`). On Windows they don't either, because the kernel before them writes their parameters. All of this was read in the source of CUTLASS 4.9.0; no card has shown the fault.
- **The kernel waits before its first global access, on every path, and in at least one thread of every launch** (the kernel after it waits only for this one). Ours are launched with `strassen::launch` (`csrc/include/launch.cuh`), llama.cpp's with its own launcher, whose hook the library answers. A captured graph keeps what was decided when it was captured.
- **The build checks the machine code.** For each card generation from `sm_90` on, `codegen --check-early-start` follows every path of every listed kernel (`EARLY_START_KERNELS`) up to its wait. Before the wait only instructions listed as harmless may stand (`HARMLESS`). It also fails on a listed kernel that is missing, on an early launch in the sources whose kernel isn't listed, on a new file that sets the attribute itself, and on a product launched early that never waits or uses tensor memory. It can't follow CUTLASS from warp to warp: that every warp of the other products waits isn't checked, and has to be read again when the pin moves.

To let another kernel start early: launch it with `strassen::launch`, call `let_next_kernel_start()` and `wait_for_previous_kernel()` first, take its pointers as `STRASSEN_RESTRICT`, add it to the list, and call its export through `StreamHandle::launch`. The export may put nothing but kernels on the stream.

### 3.3 Five Precision- & Standard-Isolated CMake/Ninja OBJECT Targets

[`crates/strassen-kernels/CMakeLists.txt`](../crates/strassen-kernels/CMakeLists.txt) compiles each per-SM shared library (`libstrassen_kernels_sm{80,86,89,90,100,103,120,121}.so` on Linux; `strassen_kernels_sm{86,89,120}.dll` on Windows) from **five isolated OBJECT targets** so fast-math flags and C++ language standards never cross-contaminate:

| CMake Target | Language Std | Fast-Math & Spill Policy | Contents & Exact `UPSTREAM-PINS.toml` Commits |
|---|---|---|---|
| **`sk_exact`** | CUDA C++20 | **NEVER `--use_fast_math`**; strict IEEE-754 + build-time `ptxas` **0 B spill gate** | Norms, online-softmax attention (`attention_int8_mma`, `attention_int8_fp8_wgmma`, `attention_fp8_tcgen05`), Sol block-sparse routing (`mu + tau * sigma`), W4A8 ConvRot, NVFP4, SVDQuant (`nunchaku` `302e0e9`), MoE routing, fused LLM ops, strict-FP32 vocoder |
| **`sk_cudnn`** | Host C++20 | Zero `DT_NEEDED` on `libcudnn` or `libnvrtc`; lazy `dlopen`/`LoadLibrary` trampoline | NVIDIA **`cudnn-frontend` v1.35.1** (`9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef`) Flash SDPA + NHWC Conv2d + NDHWC Conv3d (load-time pre-warm, per-key lock-free compile, UBJSON plan cache under `--kernel-cache/cudnn_plans`, real `compile_ms` telemetry; attention over a cached prefix needs a plan per pair of run lengths, built beside the planner when a graph is first planned) |
| **`sk_adapted`** | CUDA C++20 | Targeted CUTLASS GDC flags (`CUTLASS_ENABLE_GDC_FOR_SM90/100`) | Cozy-adapted **NVIDIA `cutlass` v4.9.0** (`0383f97e16189dd5872503395e2f9be7dcf26c3f`) INT8/FP8/NVFP4 `mma.sync`/TMA/EVT GEMMs, `conv3d_int8_mma`, comfy-kitchen shim |
| **`sk_upstream`** | CUDA C++17 | Upstream comfy-kitchen flags; `ops/adaln.cu` **never** `--use_fast_math` | Unmodified **Comfy-Org `comfy-kitchen` v0.2.44** (`ab8e3cb3656344814806ef58622389ffbe0dbedf`) (`na3d`, FP16 conv3d, INT4 attention, RMSNorm/RoPE) |
| **`sk_ggml_cuda`** | CUDA C++17 | Upstream ggml flags (`-use_fast_math -extended-lambda`); hidden-symbol shim | Unmodified MIT **`ggml-cuda`** subset from **`llama.cpp` `b13235`** (`6790357d4f99d81e3ead72b4e7f64e33467d6066`, pinned in `UPSTREAM-PINS.toml [pins.llama_cpp]`): `mmvq`, `mmq`, `fattn-vec`, `gdn`, `topk-moe`, `top-k`, `rope` |

- **Consolidated PTX Headers (`cr-411`):** Every inline PTX instruction resides exclusively inside [`crates/strassen-kernels/csrc/ptx/`](../crates/strassen-kernels/csrc/ptx/): `mma_sm80.hpp` (Ampere/Ada/consumer Blackwell `mma.sync`), `wgmma_sm90.hpp` (Hopper `wgmma`), and `tcgen05_sm100.hpp` (datacenter Blackwell `tcgen05` UMMA/TMEM).
- **Zero-Spill Enforcement (`cr-414`):** `cmake/check_ptxas_spills.cmake` and [`scripts/ci/check-kernel-spills.sh`](../scripts/ci/check-kernel-spills.sh) enforce 0 B register spills across all 8 SMs (`sm_80`–`sm_121`). Following `cr-414`'s spill elimination across 7 formerly allowlisted kernels (slashing total allowlisted spills from `2,060 B` across 8 kernels to `4 B` across 1 kernel), [`scripts/ci/kernel-spill-allowlist.txt`](../scripts/ci/kernel-spill-allowlist.txt) permits only `svdquant_gemm_kernel=4` (4 B on `sm_120`/`sm_121`; 0 B on all other SMs).
- **Declarative Architecture Dispatch (`ARCH_SPECS`):** [`crates/strassen-kernels/src/catalog.rs`](../crates/strassen-kernels/src/catalog.rs) encodes hardware capability flags for all 8 NVIDIA architectures (`sm_80`–`sm_121a`) in one compile-time-verified `[ArchSpec; 8]` table, paired with universal Apple Silicon Metal slices:

| Target Arch | Representative GPUs | Default Lane | INT8 GEMM | FP8 GEMM | NVFP4 Strategy | cuDNN SDPA | Shipped Platforms |
|---|---|---|---|---|---|---|---|
| `sm_80` | A100 | `Int8ConvRot` | `MmaSync` | `FusedDequantBf16` | `FusedDequantBf16` | No | Linux x64 / arm64 |
| `sm_86` | RTX 3090 / 30xx | `Int8ConvRot` | `MmaSync` | `FusedDequantBf16` | `FusedDequantBf16` | No | Linux x64 / arm64, Win x64 |
| `sm_89` | RTX 4090 / 4060 Ti / L40S | `Int8ConvRot` | `MmaSync` | `CublasLtOnly` | `FusedDequantBf16` | Yes | Linux x64 / arm64, Win x64 |
| `sm_90a` | H100 / H200 | `Fp8Rowwise` | `TmaWgmma` | `WgmmaHybridCublasLt` | `FusedDequantBf16` | Yes | Linux x64 / arm64 |
| `sm_100a` | B200 | `Fp8Rowwise` | `TmaTcgen05` | `Tcgen05` | `Tcgen05BlockScaled` | Yes | Linux x64 / arm64 |
| `sm_103a` | B300 *(0 INT8 TC)* | `Fp8Rowwise` | `Unsupported` | `Tcgen05` | `Tcgen05BlockScaled` | Yes | Linux x64 / arm64 |
| `sm_120a` | RTX 5090 / PRO 6000 | `SvdqNvfp4` | `TmaSm120` | `MmaSyncSm120` | `MmaSyncBlockScaled` | Yes | Linux x64 / arm64, Win x64 |
| `sm_121a` | DGX Spark | `SvdqNvfp4` | `TmaSm120` | `MmaSyncSm120` | `MmaSyncBlockScaled` | Yes | Linux x64 / arm64 |
| `apple7–9+` | M1–M4+ Metal | `Bf16` / `Fp16` | MSL `simdgroup` | Native / RNE | Software dequant | MSL | macOS arm64 (`metallib`) |

### 3.4 Single-Shipped-Unit Digest-Pinned Delivery (D2, `cr-404`, `cl-1446`)

Cozy eliminated legacy separate `strassen-*` sidecar release channels in favor of **one shipped unit** with compile-time digest pins:

1. **Content-Addressed Kernel Blobs:** [`scripts/kernel-input-hash.sh`](../scripts/kernel-input-hash.sh) hashes every kernel source (including `csrc/include/strassen_kernels_abi.h`), `UPSTREAM-PINS.toml`, `TOOLCHAIN-PINS.toml`, and `CMakeLists.txt` into a deterministic 12-hex digest (`<hash12>`, e.g. `b6f54c6054c4`). [`_build-kernels.yaml`](../.github/workflows/_build-kernels.yaml) skips compilation on a cache hit and otherwise publishes immutable, Sigstore-attested per-SM archives under tag **`kernel-blobs-<hash12>`** alongside `kernel-pins.toml`. Each CUDA target also gets a `cuda-runtime` pin: a `.tar.gz` of the pinned CUDA runtime, cuBLAS, NVRTC and cuDNN 9 libraries the sidecars load (`TOOLCHAIN-PINS.toml` `[cuda_runtime.*]`, packed by `scripts/bundle_cuda_runtime.sh`), so hosts with only the NVIDIA driver need no CUDA Toolkit or cuDNN. The Linux files load wherever `cozy` runs, from glibc 2.28 on (`cr-538`): the sidecars are built in NVIDIA's CUDA image for RHEL 8, NVIDIA's libraries are packed unmodified and with its licences, as those ask (the cuDNN trampoline opens NVRTC's builtins, which NVRTC looks up by name alone), each also linked under its full version, so that cuDNN, which opens its parts by that name, never takes one of the system's beside ours, and `scripts/check_linux_floor.sh` fails the build when a file needs more. An installed sidecar whose digest isn't the pinned one is replaced before a job runs. An earlier CUDA runtime still works, so no job waits for the new one: `cozy doctor --install-gpu` replaces it, or the start of a machine without jobs. One without `libcudnn_engines_tensor_ir`, as Cozy packed them until 25 December 2026, fails at the first attention, so it counts as missing: the next start replaces it, shows how far that is, and if it can't, no GPU job starts and the person reads why. What arrives is kept under its digest, so a download goes on where it was after a restart, by the engine or by the doctor.
2. **Compile-Time `KERNEL_PINS` Embedding ([`pins.rs`](../crates/strassen-kernels/src/pins.rs)):** `rc-dev.yaml` and `cozy-publish.yaml` pass `COZY_KERNEL_PINS_FILE` with Cargo feature `strict-kernel-pins` (or `strict-kernel-pins-linux-x86_64`), baking exact SHA-256 digests, `SIDECAR_SCHEMA_HASH`, and blob URLs into the `cozy` executable.
3. **Atomic Co-Install & Rollback (`cl-1446`):** Downloading or updating kernels for a host GPU verifies SHA-256, Sigstore attestation, and embedded `(built_sm, built_os)`, staging all required files into a sibling temporary directory before atomic rename. Missing or truncated companion blobs (`M16`) roll back without touching the active sidecar.

### 3.5 Tier 2 External `.wasm` Packages & Data-Only Custom Kernels

Third-party extensions are strictly sandboxed and never load host native shared libraries (`.so`/`.dll`):

- **Unified Wasmtime Component Host ([`crates/cozy-wasm-host`](../crates/cozy-wasm-host/), `cl-1497`):** Compiles guest `.wasm` components strictly via safe `Component::new` (`#![forbid(unsafe_code)]`; never `unsafe Component::deserialize`) against [`crates/cozy-wasm-host/wit/cozy.wit`](../crates/cozy-wasm-host/wit/cozy.wit):
  - `package cozy:package@0.3.0`: Single unified WIT world (`interface host` + `world guest` exporting `invoke(entrypoint, request-json)` and optional `describe()`) running exclusively on `/v1/runs`. Exposes bounded host functions `call`, `call-batch`, `llm-ask`, `memo-get`, `memo-put`, `get-input` (allowlisted handle-only, path-traversal-proof, returning RAII `artifact`), `write-output` (bounded by `max_output_bytes`, returning RAII `artifact`), `emit-output` (pinning an `artifact` as a standard run output), `progress`, `log`, `report-preview`, `discover`, and `guide`. Weightless `.wasm` packages (`accelerator: false` / zero GPU slots, without custom GPU kernels) execute in-process inside Engine with zero GPU lease and SHA-256 `CompiledPackage` caching; GPU / custom-kernel `.wasm` packages execute in `cozy-runtime` (with multi-module SHA-256 `CompiledPackage` caching) or isolated `cozy __cozy_wasm_gpu_worker`. Guests receive **zero** WASI filesystem, network, environment, or process capabilities.
  - `package cozy:media@0.2.0`: Exposes host-managed RAII `image` and `audio` resources backed by native `strassen-media` so pixel and audio buffers stay in host RAM at native speed with automatic drop cleanup.

---

## 4. Unified VRAM Management (`varena::GpuMemoryManager`)

> *Implemented across `var-043`–`var-048` in [`crates/varena`](../crates/varena/).*

Every GPU worker process owns **exactly one `varena::GpuMemoryManager`** per physical GPU. Device identity is anchored to NVIDIA's immutable 16-byte `CUuuid` formatted as NVML UUID (`format_cuda_uuid` in `crates/varena/src/backend.rs`), eliminating ordinal-shift bugs across `CUDA_VISIBLE_DEVICES` and multi-GPU gangs.

### 4.1 Pool Topology, Atomic Reservation & Content-Addressed Dedup

```text
               ┌──────────────────────────────────────────────────────────┐
               │       varena::GpuMemoryManager (1 per physical GPU)      │
               │   Hard Cap = min(physical_vram, --gpu-memory-limit)      │
               │   Atomic Reservation Tx + External Debits (NCCL, cuDNN)  │
               └──────┬─────────────────────┬──────────────────────┬──────┘
                      │                     │                      │
                      ▼                     ▼                      ▼
         ┌──────────────────────┐ ┌─────────────────────┐ ┌──────────────────────┐
         │    ChunkSlabPool     │ │    ScratchArena     │ │    PersistentPool    │
         │  2 MiB VMM physical  │ │ Fixed-VA bump slab  │ │ KV caches, adapters  │
         │  SHA-256 chunk dedup │ │ Graph-safe VA base  │ │ Event-fenced retires │
         │  Fence-gated ready   │ │ RAII Freeze / Use   │ │ Quarantine on error  │
         └──────────────────────┘ └─────────────────────┘ └──────────────────────┘
```

- **Atomic Reservation Transactions (`manager.rs`):** Every allocation reserves budget atomically before calling `cuMemCreate`/`cuMemMap`. If remaining headroom is insufficient, `GpuMemoryManager` runs its 4-rung `reclaim()` ladder while holding protection against reclaiming the caller's own active scratch (`ReclaimProtectGuard`) and forbidding recursive allocations inside hooks. On failure, partial reservations roll back cleanly.
- **2 MiB VMM `ChunkSlabPool` (`chunk_slab.rs`):** Maps weight regions in 2 MiB CUDA VMM slabs. Duplicate weight chunks across models or LoRA variants deduplicate by `ChunkSha256`. A chunk undergoing an asynchronous H2D fill remains in exclusive writer state until its CUDA completion event is recorded; concurrent readers wait on that fence before accessing the slab (`M10`), and an aborted/errored fill cleanly releases ownership without poisoning waiting readers.
- **Fixed-VA `ScratchArena` (`scratch.rs`):** Reserves a large contiguous virtual address window (`DEFAULT_SCRATCH_WINDOW_BYTES`) and backs active prefixes with 2 MiB VMM pages. Pinning the window via `ScratchFreezeGuard` / `ScratchUseGuard` keeps `ScratchArena::base_va` constant across captured CUDA graphs while allowing idle tail pages to be unmapped between steps or invocations.
- **`PersistentPool` & Error Quarantine (`persistent.rs`):** Backs long-lived tensors (LLM KV caches, persistent LoRA deltas, cached embeddings). Freed buffers record stream fences (`cuEventRecord`) and remain unrecycled until `query_event`/`sync_event` reports completion. If **any** driver event call fails (`record_event`, `query_event`, `sync_event`), the allocation is **permanently quarantined** (`quarantined_bytes`, `quarantined_count`) — never recycled or unmapped while the GPU might still reference it (`var-045`, `var-046`).
- **Persistent mapping reuse (var-049).** The manager may hand completed storage to a fresh allocation of the same class or rounded extent. Each handoff resets logical ownership and stream tracking. Callers still initialize all readable bytes. Idle physical bytes remain charged. An incompatible miss trims eligible idle mappings before growing the pool. Rung 1 releases enough full slabs or ranges to meet the shortfall. An explicit drain releases all eligible idle backing. A tensor above 1 MiB has one physical handle, since ranges are reused and released whole: mapping 54 MiB in 2 MiB handles took 3.25 ms, in one 0.13 (cr-519).
- **Persistent allocations that grow (cr-531).** An allocation may reserve more addresses than it maps (`alloc_persistent_to_grow`) and map more behind itself later (`grow_persistent`). Only mapped bytes are charged. Freed, it gives back all of them, and addresses it reserved ahead never hold memory.
- **External Library Debiting:** NCCL communicators (`ncclCommMemStats` / `cuMemGetInfo` delta) and transient cuDNN workspaces (`TransientCudnnScratch`) debit against `GpuMemoryManager`'s unified budget so external driver libraries cannot push process VRAM past the configured cap.

```text
ChunkSlabPool Content-Addressed Dedup State Machine (per ChunkSha256):

  [Absent] ──(reserve tx + claim writer)──▶ [Filling(writer_stream, ready_event)]
                                                 │            │
                      (H2D ok + record_event) ───┘            └─── (H2D fail / drop / event error)
                             ▼                                            ▼
                     [Ready(refcount >= 1)]                [Aborted] (release writer) OR
                      • Readers reuse slab                 [Quarantined] (if fence errored;
                        after cuStreamWaitEvent              physical slab never recycled!)
                      • Refcount 0 -> Cold LRU / Belady eviction candidate
```

**Re-Entrancy & Self-Eviction Protection (`ReclaimProtectGuard`):**
- While allocating or growing a caller's own `ScratchArena`, the thread enters a `ReclaimProtectGuard` carrying `(protected_arena_id, protected_owner_id)`. Rung 3 skips any protected arena and any `ReclaimHook` owned by `protected_owner_id`, preventing self-eviction mid-kernel-setup.
- A thread-local re-entrancy depth counter (`ReclaimHookScopeGuard`) rejects recursive `varena` GPU allocations invoked from inside a `ReclaimHook::reclaim` callback (`"recursive varena allocation inside ReclaimHook is forbidden"`), eliminating re-entrant lock deadlocks and unbounded reclaim spirals.

### 4.2 Four-Rung Cost-Ordered `reclaim()` Ladder (`var-048`)

All runtime VRAM reclamation hooks (shared VAE, warm caches, cuDNN scratch, captured graphs) register with `GpuMemoryManager::register_hook` via [`crates/cozy-runtime/src/gpu_residency.rs`](../crates/cozy-runtime/src/gpu_residency.rs) so `GpuMemoryManager::reclaim()` acts as the sole reclamation authority per GPU. Each rung runs in strictly increasing latency cost and **never calls `cuCtxSynchronize()`**:

| Rung | `ReclaimRung` Variant | Operations Executed | Reclaim Cost |
|---|---|---|---|
| **1** | `Rung1ZeroCost` | Zero-sync poll of already-completed slab/persistent retirements + `HookPriority::ZeroCost` hooks. Drops no live scratch, graphs, or caches. | ~0 µs |
| **2** | `Rung2ColdWeights` | Evict unpinned idle cold `WeightRegion`s ordered **furthest-ahead in the upcoming queue first** (Belady optimal via `set_upcoming_region_order` / `LoopPlan`, fallback LRU). | Future H2D re-stream |
| **3** | `Rung3IdleScratchAndEphemera` | Trim idle unprotected `ScratchArena` tails (respecting thread-local `ReclaimProtectGuard`) and fire `HookPriority::WarmCache` hooks (captured graphs, cuDNN scratch, cuBLAS workspace, LoRA cache, shared VAE). | Graph recapture / cache warm |
| **4** | `Rung4FenceWaitAndRetry` | Targeted waits on individual in-flight retirement fences (quarantining on any fence error) + `HookPriority::LastResort` hooks. Still never calls `ctx_synchronize()`. | Individual stream wait |

A warm session retires only enough unused storage to cover the remaining request. It releases scratch first, then cached LLM prefixes, then whole cold weight allocations. A shared slab stays resident until its final owner drops it. The manager polls completed retirements between sessions. Pending fences can defer further eviction, but only confirmed physical releases count toward the grant. Explicit full drains retain their previous semantics (var-050).

**A chat under a memory limit (`cr-445`):** a worker reports what it holds before an answer's first words and again at its end, so the engine counts its own model and conversations as free, never as another program's. A slot with a 4-bit floor takes its lane from the Hub by that figure; room for CUDA is left before a worker has it. The answer is held, and asked again once free memory has moved by 256 MiB, to more than when it lowered the lane or to less than the lane needs. Live conversation state stays on the GPU: when it doesn't fit, idle saved state moves to host memory first, then scratch is released, and weights leave last, because a weight off the GPU is copied back at every token.

**Words cost only themselves (`cr-445`):** a written word wakes the followers of its run, which read it from memory. The run's record holds the whole prompt, so it is read again only when something else in it moves; the Status and the host-memory watcher sleep through words.

**What was read outlives Calcifer (`cl-1500`):** the project's journal gets a run's new words after its followers do, once an eighth of what it has of them waits, or 256 bytes, whichever is less. The write is tried once, never waited for: reading a stream doesn't depend on it, and what couldn't be written goes with the next word. No timer starts it. What is still only in memory goes into the journal before the run ends or is queued again. So a run that ends partway keeps all its words beside its reason, or what the journal has if Calcifer was killed. The journal's copy goes when the run ends. It is written as it is, not sealed as a record of its own: an encrypted project's journal lies in its encrypted folder, and Calcifer's own database, which nothing encrypts, takes no words.

**An answer is one attempt's (`cr-445`):** Calcifer sends a lost run again, and the new attempt may say something else. Each piece of words names the attempt that first said them and the byte they begin at. An attempt that repeats what is held goes on from it silently, as the same seed usually does; one that differs replaces all of it and is told from its first byte. Every reader (`api::calcifer::Heard`, the SDKs) keeps one attempt's words: the CLI says the answer starts over, and a Responses stream, which can't take words back, ends with `answer_restarted`.

**A limit on thinking (`cr-482`):** `reasoning_effort` sets about how many tokens a language model may think: 512 at `minimal`, 1,024 at `low`, 4,096 at `medium` (also when only `thinking` is asked for), 16,384 at `high`, or half of `max_tokens` if that is less; `xhigh` has no limit. At the end of the line that reaches the limit (or an eighth past it), the shared answer loop says Qwen's own early-stop sentence for the model and closes the thought, and the model answers from what it has; cut within a number, a thought left a wrong one that the model then answered with. A model whose template states an effort still states it.

Every reclaim pass returns a structured `ReclaimReport` (`requested_bytes`, `reclaimed_bytes`, `rung1_bytes..rung4_bytes`, `evicted_regions`, `rung_reached`) surfaced into worker telemetry and `J6a` cap audits.

**Qwen-Image 2.1's references (`cr-612`):** their keys and values take 0.5 MiB a token and go through `strassen::KvCache`. The pass over prompt and references is one computation, and so is each step, with keys and values in BF16. If there's no plan for that, or memory runs out in it, both run block by block: keys and values are in FP8 and lie on the card, in RAM or in files, and the weights of blocks that the card can't keep are loaded again in every step. A layer that a step without room moved to RAM is read from there. A paused picture goes on the way it began, where that has room.

### 4.3 Hard 6 GiB VRAM Cap & Algorithmic Activation Striping

Every built-in Cozy model is engineered to finish end-to-end under `--gpu-memory-limit 6GiB` with zero OOMs (`J6a`, `M06`):

- **CUDA weight preparation.** The live executor reads each missing resident weight, checks its byte count and finishes its upload before loading another. New device buffers become visible together after every miss succeeds. A failed fill releases those buffers and preserves matching warm entries. This bounds the host payloads held by the upload loop. Source caches and per-weight decode scratch have separate costs.
- **A plan pays for what it merges.** Merged decode steps need scratch beside the arena and small F32 or BF16 copies of some weights. A `FullResident` plan reserves both as `DecodeScratch`, inside its peak; without room for that it merges none of the steps that need them. In `prepare`, a larger scratch buffer kept from an earlier plan may use only what the current plan doesn't need, and a weight that was loaded without its copy is loaded again with it. So the same plan always rounds the same way, whatever ran before it or shares the GPU.
- **Layer-Granular VMM Streaming:** Multi-billion-parameter checkpoints (including 121.9 GiB `ltx-2.5` video weights) stream block-by-block through pinned host staging while Rung 2 immediately reclaims finished blocks behind the active layer.
- **Algorithmic Activation Striping (`ec13cc33c3`):** Long 15-second video renders (`minimax-h3`) previously exceeded 6 GiB from DiT intermediate activations alone. In the `ActivationStriped` tier (§2.4), Strassen partitions frame/token activations into exact stripes through norm, MLP, and attention projections, cutting peak activation VRAM by **-72% to -82%** with bit-for-bit mathematical equivalence.
- **Co-Tenancy Headroom:** Before transitioning between diffusion text encoding, DiT denoising and VAE decode, registered ephemeral pools trim cleanly so a 6 GiB GPU runs `DiT -> VAE` back-to-back without fragmentation or OOM.

---

## 5. Single-Writer TensorFS & `.cozytensors` Storage

> *Implemented across `tfs-315`, `tfs-316` in [`crates/cozytensors`](../crates/cozytensors/), [`crates/tensorfs`](../crates/tensorfs/), and [`crates/tensorfs-tools`](../crates/tensorfs-tools/).*

### 5.1 Three-Crate Modular Split

| Crate | Safety & Dependency Contract | Owned Surface |
|---|---|---|
| **[`crates/cozytensors`](../crates/cozytensors/)** | `#![forbid(unsafe_code)]`; **zero `faer`, zero `pulp`, zero `rayon`** (verified across both `Cargo.toml` and `Cargo.lock` in `check-strassen-invariants.sh`) | `.cozytensors` CBOR header & chunk reader/writer, closed `ExecLayout` validator, pure-Rust encoded CPU decode (`int8.convrot`, `#4971`), content SHA-256 verification, and node-wide `HostMemoryBudget`. |
| **[`crates/tensorfs`](../crates/tensorfs/)** | `#![deny(unsafe_code)]` (audited `mmap` boundaries in `fetch/mod.rs` & `store/mod.rs`) | Single-writer daemon store (`StoreWriter`), content-addressed blob fetch & Hugging Face remote ingest, durable `WorkerLeaseRecord` registry, and zero-copy read-only worker opening. |
| **[`crates/tensorfs-tools`](../crates/tensorfs-tools/)** | Offline CLI & conversion toolkit | Offline checkpoint import, `conform`, quantization (`int8.convrot`, FP8, NVFP4, W4A8), repacking, GGUF name mapping, and export. |

A store has one writer process, enforced by the OS `<root>/owner.lock`: another process gets `StoreBusy`. Within that process, `Store::shared(root)` returns the handle already open for that canonical root (the daemon's `StoreWriter` store or an earlier `Store::shared`) and opens one otherwise; a second `StoreWriter` is refused. Readers open `ReadOnlyStore` and take no lock.

In Calcifer the writer is the in-process machine while one runs, else Calcifer itself for as long as it writes. A machine starting or stopping takes the store or gives it back in a `Handover` (`runs/files.rs`): whoever asks for the store then waits for it, and an upload under way lets go of it, however slow its client, and goes on from the bytes kept once the store is free. A machine stops once nothing holds it, so a stream that follows a run or an update holds it only while it reads. A run still preparing as its machine stops ends there, whatever its Hub does, and prepares again at the next start. The start itself is one task of Calcifer's own that every caller waits for; it goes on when they leave, since a boot can't be called back and holds the store (cl-1611).

### 5.2 Closed Canonical `ExecLayout` at Ingest (`exec_layout.rs`)

Runtime model loading never performs ad-hoc weight transposition, nibble reordering, or heuristic format guessing. Both `StoreWriter` publish and read-only open boundaries invoke `ExecLayout::validate_header(header)`, accepting **only** the closed exhaustive set of canonical GPU execution layouts:

```rust
pub enum ExecLayout {
    Plain(Dtype),       // Unencoded row-major little-endian tensor in a known Dtype
    Int8ConvRot,        // rotation="kron_regular_h4", power-of-four rotation_size
    Fp8Rowwise,         // Parameter-free rowwise FP8
    Nvfp4,              // block_size=16, nibble_order="low_first", scale_layout="row_major", global_scale="multiply"
    SvdqNvfp4,          // Canonical Nvfp4 + pre_quant_scale + low-rank branch
    W4a8ConvRot,        // group_size=16, rotation="kron_regular_h4", power-of-four rotation_size
    Ggml(GgmlQuant),    // Canonical q4_k, q5_k, q6_k, q8_0 (+ fallback q5_0, q5_1; older q4_0, q4_1) for unified LLM execution
}
```

Any non-canonical wire encoding (such as ComfyUI `high_first` / `cublas_128x4` NVFP4, reciprocal `divide` scales, unknown `Dtype::Other`, or third-party `comfy.*` / `bnb.*` schemes) is **refused loudly** where it would be computed with, rather than silently producing corrupted outputs. An import keeps an encoding no kernel computes with (a GGUF in Q3_K or IQ4_XS) as its source has it, and says before the download that Cozy can't run it.

`ExecLayout::schemes` is the one list of encodings that run (`cr-585`). The loaders check against it, and `selection.json`, the table the Hub chooses a lane by, is written from it: a lane in another encoding is never chosen by itself. A run that names one is refused once its header is here, before its weights are downloaded, and the refusal names the part, and the release's lanes that run (`Publisher::runnable`, the check the worker makes of every checkpoint it opens for a slot). A run that names a file by its address is refused the same way, by that address, once the file's header is read (`import::Request::to_run`). The whole header counts, also parts the run doesn't use, and the refusal says so. Quantizing one is refused as well: the result would keep the part that can't run. A plain download of one goes on, with a warning.

Only the Hub chooses among a release's lanes: a run and a download that name none ask it. Of those that rank alike it takes the smallest that fits, but one in Q4_1, and then one in Q4_0, only after the others (`last` in the table), since they keep less of the model than Q4_K.

#### One format is written: `cozytensors/2` (`tfs-325`)

- **Everything that makes a checkpoint writes `cozytensors/2`:** imports, quantization, repacking, cuts and compositions. Nothing loads `cozytensors/1` any more but a LoRA in it.
- **One place decides what a component is:** [`tensorfs-tools/src/canonical`](../crates/tensorfs-tools/src/canonical/) needs only names, shapes and the declared config, and gives the component's architecture, tensor names, config and load groups. Imports and `tfs migrate-v2` both ask it, so a model comes out the same either way.
- **What isn't recognized is stored as it is:** its architecture is `cozy.unrecognized/1`, its names and config stay its own, and the import warns how to name it (`--arch <component>=<namespace>/<major>`, on `cozy model install`, `cozy lora install`, `cozy model upload` and `tfs import`). It is never taken for a model it resembles, and a mixture of experts not for the model without: it has a name of its own (`WITH_EXPERTS`), by its weights and not by its class, which mixtures share with plain models. `--source-format as-is` only leaves out the converter tables: names and architecture follow the same rule, and `--arch <component>=cozy.unrecognized/1` keeps every name as its source has it.
- **At load time the architecture decides.** A language model's loader is the one whose `LlmArchSpec::arch` the component carries, whatever its config says. A model none of them loads is refused with the component's name and what to do.
- **A composition's config follows its tensors:** a component put onto a base takes the base's config, but for the fields its architecture reads off the tensors (FLUX.3 Klein's `flow_map`), which are its own.
- **Quantization recipes name tensors as they are stored**, so a language model's are `blk.0.attn_q.weight` whatever its source calls them. Only imports map names (`canonical/keys.rs`). A recipe that names no tensor of a component it is for is refused.
- **Old imports:** a machine-made import is named by its source, its options, the converter tables, the rules beside them and the format, so importing again after one of them changed makes a new one. Whoever changes what `canonical` or `import/lora.rs` writes changes `canonical::RULE` with it, or a person gets the old file back. A model still in `cozytensors/1` neither runs nor takes a LoRA or a component. A kept answer of the Hub's that leads to such a file is asked for again before the run goes on (`resolve_by`), so a run by name, and the rewriter's, gets the converted file. What is left (a `local/` model, a file named by its hash, a model the Hub hasn't converted) is refused by its header, before its weights come: `model_outdated` names the model and says to import it again or to choose it by name.

### 5.3 Single-Writer Daemon, Crash-Safe Worker Leases & `HostMemoryBudget`

- **Single-Writer Store (`StoreWriter` in `writer_daemon.rs`):** Only the node daemon (`Engine` / `Calcifer`) creates, downloads, converts, or garbage-collects files in the local TensorFS store. Every GPU worker opens checkpoints strictly read-only. A file that arrives in parts has one handle that all its writers share: its commit waits for the writes under way and takes the handle away before it hashes, so a late write lands nowhere.
- **A write the disk refuses ends its file (`cl-1637`):** Linux reports it once for each open file and from then on counts the pages as written, so the file still reads whole and the next flush succeeds. The first error of `platform::durable::Paced`, `ordered` or a flush is therefore final: the file is removed, never named and never resumed from, all writers of a file in parts get the same error, and the person reads that the disk refused (`machine_disk_failed` for a model, the run's warning `output_unstored` for an output, which Calcifer fetches again). What is read back from a file that no digest was taken of before is asked the same: the temporary files of a conversion before its checkpoint gets a name, and a decrypted or newly encrypted project is compared with digests taken from its original before that goes. A rented machine's container disk (overlayfs) isn't covered: the store flushes no download there, and pacing doesn't see its pages (`cl-1647`).
- **Durable Read-Only Worker Leases:** Before mapping a checkpoint, a worker obtains a `WorkerLeaseRecord` persisted durably to disk (`persist_lease`). Across daemon restarts, `StoreWriter` loads `prior_leases` via `load_durable_leases` and reconciles live worker heartbeats (`reconcile_lease`), guaranteeing background disk reclamation can never unlink or overwrite files still mapped by a running worker.
- **Single Machine `HostMemoryBudget` (`engine/src/scheduler/host_budget.rs`):** Coordinates pinned CUDA host staging slabs, CPU weight caches, and concurrent download/decompression buffers across Engine and all worker processes under one node-wide host-RAM budget.
- **A table read by rows (`cr-534`):** Qwen4 looks up 16 rows of 88 bytes a token in a 14 GB table that never goes to the card. It takes no RAM of ours: text keeps bringing new rows, so a cache of some of them saves little, and the whole table is the system's page cache's to hold. A step's rows are announced to the disk together, then read, so a token waits for the disk once and not 16 times. From 1,024 rows on, up to eight threads share them, and each reads, scales and rounds its rows itself (`cr-540`). During a call the engine reads the table into the page cache, after the weights and in the background, and only while the machine has RAM that nothing uses; the next call goes on where the last one ended (cr-519).
- **A host short of RAM (`cr-514`):** Clean page cache is room, never a shortage, inside a container as outside one. A real shortage ends an idle worker without a GPU first, then has the GPU idle the longest let go of the models that hold the computer's RAM. One goes at a time, and only a look begun after its answer lets the next one go. Each worker says which models hold some (`ResidentModel::holds_ram`): those parked in RAM, those that keep a LoRA and the weights it was worked into (5.6 GB for FLUX.3 Klein) or the state of earlier chats that was moved off a full card, and all of them on a GPU that shares the RAM. A model that is only in a card's own memory gives none back and is never dropped for it. The runtime keeps no pinned copies of weights; code that adds some must count them there.

```text
  StoreWriter (Engine / Calcifer — SOLE Writer)           Permanent GPU Workers (Read-Only)
  ─────────────────────────────────────────────           ─────────────────────────────────
  1. Download / conform / quantize into staging           
  2. ExecLayout::validate_header(header) [fail-closed]    
  3. Atomic publish -> sealed `.cozytensors` chunk set    
  4. Register durable `WorkerLeaseRecord` on disk  ◀────── 5. Request lease before `mmap`
     (survives daemon restart via `load_durable_leases`)   6. Zero-copy read-only `mmap`
  7. Daemon restart: `reconcile_lease()` merges            7. Heartbeat re-binds live leases
     `prior_leases` + `active_leases`                     
  8. GC sweeps ONLY unleased content digests               (Never unlinked while mapped!)
```

---

## 6. Option B Multi-GPU Scheduling, Preemption & NCCL

> *Implemented across `cl-1443`, `cl-1444`, `cl-1445`, `var-047` in [`crates/engine`](../crates/engine/) and [`crates/strassen`](../crates/strassen/).*

### 6.1 One Zero-CUDA `NodeScheduler` + `N` Permanent Per-GPU Workers

Cozy's "Option B" multi-GPU architecture cleanly isolates control-plane scheduling from GPU driver state:

- **Zero-CUDA `Engine::NodeScheduler` (`crates/engine/src/scheduler/`):** Engine never loads `libcuda.so` or touches a GPU context. All admission, queueing, fairness aging, topology-aware gang placement, preemption, and failure isolation execute inside a pure synchronous state machine:
  ```rust
  impl Core {
      pub fn apply(&mut self, at: Tick, ev: Event) -> Vec<Command>;
  }
  ```
  - **Inputs (`Event`):** `WorkerRegistered { gpu: PhysicalGpuId, local_ordinal, worker_incarnation, vram_capacity_bytes }`, `TopologyLink { gpu_a, gpu_b, link: LinkClass }`, `SubmitJob(JobSpec)`, `PlanFailed` (strictly isolated to `job_id`, never stalling other scopes), `CancelJob`, `JobProgress`, worker exit/rank-loss events, and lease/yield ticks.
  - **Memory another program holds:**
    - **What a run is placed by:** each GPU's latest free-memory reading, plus what its idle worker can give back. The NVML sampler reads every GPU once a second on a thread of its own and hands each reading to the scheduler, which never asks the driver itself. A reading asked for before the worker's last report isn't used: memory the worker has let go of since would count twice. A new worker isn't used before its GPU was read once.
    - **How much a run asks:** its weights, 4 GiB at most, as every model streams. If no GPU has that, the run takes the one with the most, down to 512 MiB, below which no worker has room to start. A GPU at work counts by what it had when that work was sent there (`GpuRecord::had`). So a small card's run doesn't wait for memory the card can't have.
    - **When the memory goes before the run starts:** only the worker knows a run's real minimum. If the GPU has less, it refuses the run before running any of it and says how much must be free (`Frame::needs_free_bytes`). The run goes back in line (`Execution::needs_vram`) and starts by itself once a GPU has that much. Each refusal makes a run ask for at least 64 MiB more than before. Nothing is paused for it unless the GPU then has that much. A run that got less than runs usually ask and ran out of it partway goes back in line once, for that usual amount.
    - **When it can never have the memory:** a GPU can have what is free, what Cozy's idle worker gives back and what other programs hold, all from the same reading (`GpuRecord::others`), and no more than its limit. That leaves out what the driver and the worker keep. A run that needs more ends as `device_out_of_memory` and says both figures. For a run on several GPUs, what counts is a group it can really use (an NVLink pair). What a parked parent keeps isn't counted for a run it waits for. A worker that hasn't run anything yet isn't in the driver's list, and holds nothing. Where the driver doesn't tell what other programs hold (Windows, WSL, some containers), a refused run waits only for what runs usually ask, and otherwise ends.
    - **When readings are taken in:** while any waiting run finds too little free on an idle GPU (`Core::short_of_memory`), so none waits for memory unheard. `random_events_leave_no_run_waiting` holds the scheduler to that.
    - **What the user sees:** the waiting run says how much is free, how much it needs, and which other program holds the most, if the driver tells.
  - **Outputs (`Command`):** `SpawnWorker`, `MintNcclUniqueId`, `InitNcclComm`, `AbortNcclComm`, job dispatch/yield/cancel commands, and telemetry updates.
- **SQLite WAL Event Log & Offline Replay (`event_log.rs`):** Every `(Tick, Event)` input and emitted `Vec<Command>` is logged to a WAL-mode SQLite database, without waiting for the disk: nothing reads it to run anything, and a power loss may cost its last events. Of a run's progress only its loop's steps are events; what a stage counts otherwise (`Request::count`, a decode's slices) decides nothing and isn't told to the scheduler. **`cozy machine replay`** feeds any captured trace back through `Core::apply` offline on a CPU laptop to reproduce and debug multi-GPU scheduling decisions deterministically.
- **A run's record that can't be written (`cl-1474`):** another program can hold the runs database, or its disk can be full. A run whose claim wasn't written goes back to waiting and is sent again. A run whose end wasn't written keeps that end in memory until it is. Neither holds up another run. A run whose worker was killed waits the same way: how it ended is kept in memory until the worker's process has gone or is found stuck in the kernel, then the dispatch loop finishes it, a call held only in memory too (`cl-1596`). Nothing announces that a database takes writes again, so while one doesn't, the dispatch loop looks each second; otherwise it wakes on events only.
- **Permanent Per-GPU Workers & Truthful Capability Advertisement:** Engine maintains one permanent worker process per physical GPU (`Hello::option_b_worker`). Workers advertise code-derived `Hello::parallel_capabilities` listing the exact `(family, entrypoint)` pairs wired for multi-rank execution; models lacking multi-rank wiring stay cleanly single-GPU (`degree = 1`) rather than hanging or silently misbehaving.
- **A worker's answers belong to a run by the machine's own id for it (`cl-1621`).**
- **One FFmpeg everywhere (`cr-493`, `platform::tools`):** `ffmpeg_folders` is the one search order: Cozy's own build, the system's folders, then `PATH`. `ffmpeg` answers the first that starts and encodes H.264; `cozy doctor`, Calcifer and Engine all use that answer. Each model process has the same folders as its `PATH`, those whose FFmpeg doesn't work last. A video run of a built-in package is refused with `ffmpeg_missing` before its models load when its model process would start none that works.
- **Video timelines (`cl-1580`):** `strassen_media::timeline` validates a draft without opening media. Before dispatch, it resolves every output frame to the pinned source, a bounded edit or a generation with an explicit predecessor. The caller verifies the source digest and schedules only paid windows. An unchanged source bypasses encoding. A mixed timeline fits generated pictures to the original canvas and keeps one continuous source soundtrack across its edits. Delivery uses H.264, so exact decoded pixel checks use a lossless pass through the same assembly filters. The first H3 route requires 24 fps and explicit cuts at unsupported handoffs.

### 6.2 On-First-Use Per-Gang NCCL, VMM Safety & Rank-Loss Recovery

```text
  Job A (2-GPU Ulysses video)             Job B (1-GPU SDXL)     Job C (Interactive LLM)
  ┌────────────┐   ┌────────────┐         ┌────────────┐         ┌────────────┐
  │ Worker GPU0│◄─►│ Worker GPU1│         │ Worker GPU2│         │ Worker GPU3│
  └────────────┘   └────────────┘         └────────────┘         └────────────┘
     ▲  per-gang NCCL comm (lazy)            disjoint               disjoint
     │  NCCL_GRAPH_REGISTER=0             (zero interference     (zero interference
     │  NCCL_LOCAL_REGISTER=0              if GPU1 crashes!)      if GPU1 crashes!)
     └─ MintNcclUniqueId -> InitNcclComm (NodeScheduler)
```

- **Lazy Arbitrary-Subset Gang Communicators:** Rather than binding all GPUs into one static world communicator at boot, `NodeScheduler` mints per-gang communicators (`CommKey`, monotonic `comm_generation`) on first use via `MintNcclUniqueId` -> `InitNcclComm`. Arbitrary disjoint GPU subsets run concurrently without cross-job synchronization.
- **VMM Remap Protection (`var-047`, `crates/strassen/src/nccl_ffi.rs`):** Because `varena` dynamically unmaps and remaps 2 MiB CUDA VMM slabs, NCCL's graph/local buffer registration caches stale VA->PA translations and causes silent corruption or Xid faults. Engine's pre-`exec` worker launch seal (`SEALED_ENV_NAMES`) enforces **`NCCL_GRAPH_REGISTER=0`**, **`NCCL_LOCAL_REGISTER=0`**, and **`NCCL_RUNTIME_CONNECT=0`** unconditionally, while `NcclProcessRankComm` enforces the per-GPU live communicator cap (`LiveCommLimiter`) and debits NCCL communicator GPU memory via `ncclCommMemStats` (falling back cleanly to `cuMemGetInfo` delta / conservative estimate on older NCCL builds) directly into `GpuMemoryManager`.
- **Single-Rank Reclaim & Fault Isolation (`M09`):** Each GPU runs in its own OS process with its own `GpuMemoryManager`. If a nonzero NCCL rank terminates mid-run, `NodeScheduler` issues `AbortNcclComm` to tear down only the affected gang cleanly while independent jobs on healthy GPUs continue to completion.

### 6.3 Unified Priority Scheduling, Gang Resizing & Step Checkpoints (`cr-497`)

Long background video renders never block interactive studio actions (`cozy route`, prompt enhancement, canvas previews), and multi-GPU gangs seamlessly shrink, pause, or expand at denoising step boundaries:

1. Jobs are classified into **3 priority tiers** (`High`, `Regular`, `Flex`) by one pure deterministic allocator (`crates/engine/src/scheduler/allocate.rs`).
2. When higher-priority work arrives or GPUs free up, `NodeScheduler` sends a single `Command::Yield` to rank 0. Rank 0 broadcasts a 1-byte decision to followers at the next denoising step boundary.
3. Rank 0 hands the engine a tiny between-step checkpoint (latents, encodings, source pictures and the step's index, zero weights) as sealed shared memory right behind its reply, and ALL participating ranks exit `Invoke` cleanly (`terminal == "paused"`), immediately freeing the permanent workers for any incoming job (no parked threads, no standalone-borrower side paths).
4. Interactive work executes directly on the contended machine (`J6b` verifies placement on the contended machine — `M07`, `M08`).
5. When GPUs become available (at the original width, a shrunk width, or an expanded width), `NodeScheduler` dispatches `Invoke { resume_checkpoint }` on rank 0 with the checkpoint behind it, which restores the step checkpoint, broadcasts to any resized gang, and finishes seamlessly with zero lost progress. Another GPU joins only when that saves more than it costs. The cost is what the last join measured for the model, apart for joins where every new GPU has it loaded and joins where at least one must load it; until there is one, an estimate. Each render that only a measured cost kept from a GPU moves that cost an eighth of the way to the estimate, so a slow join is forgotten.

A paused run's state is kept in memory, never in a file. The engine alone holds it while the run is paused, and lets it go once the worker that goes on has it. It also goes when the run ends, is canceled, or the engine stops. It counts against the node's RAM budget, and the allocator pauses a run only where there is room for its state (`RunnableJob::paused_state_bytes`). The first time that is a fixed amount, from then on the size its state had. Without room the run goes on, and the more urgent one says it waits for free RAM.

```text
  Studio / CLI           Engine::NodeScheduler (Zero CUDA)        Worker GPU 0        Worker GPU 1
  ────────────           ─────────────────────────────────        ────────────        ────────────
  SubmitJob(video,2GPU) ─▶ Core::apply() -> MintNcclUniqueId ────▶ mint UID
                           Core::apply() -> InitNcclComm(g0,g1) ─▶ comm init   ◀────▶ comm init
                           Core::apply() -> Dispatch(video) ─────▶ denoise s=1 ◀────▶ denoise s=1
                                                                   (graph replay)     (graph replay)
  cozy route             ▶ Core::apply() -> Yield(rank 0) ───────▶ step ckpt   ──1B─▶ exit Invoke
  (High / Interactive)     Core::apply() ◀─ JobPaused(ckpt, s=k) ─ exit Invoke        (free!)
                           Core::apply() -> Dispatch(route, g1) ─────────────────────▶ run route
                           Core::apply() -> Dispatch(video,g0,k) ▶ resume s=k (1-GPU)
  ◀── route JSON ───────── Core::apply() ◀─ JobFinished(route) ─────────────────────── done
  ◀── video MP4 ────────── Core::apply() ◀─ JobFinished(video) ── done
```

**A restart keeps every run that had computed nothing (`cl-1576`):** Engine keeps a run's spec until the run ends. One that waited for its turn or its weights, or was still loading them as the machine stopped, prepares again at the next start: its download goes on from the chunks already here, and one that came with access waits until its sender sends that again. Its time counts from that later start. A run that had taken a step on the GPU it has now, called a function or published something isn't replayed: it ends. A paused run that was loading again as the machine stopped starts over from step 1.

---

## 7. Unified Native Strassen LLM & Text-Encoder Architecture

### 7.1 The Strassen Developer API and Qwen models (cr-470)

Model authors use [Strassen](../crates/strassen/src/) for typed operations, graph construction, prefill and decode. [Strassen Components](../crates/strassen-components/) supplies reusable network blocks. [Strassen Model](../crates/strassen-model/src/) hosts model packages, mounts weights and manages sessions. It has no dependency on any particular model crate.

To add an LLM family, implement [`LlmArchSpec`](../crates/strassen-model/src/llm_arch.rs) in the model crate, register its architecture (`arch`, which a `cozytensors/2` component carries), tags and parsers, and build each catalog package with `llm_package`. Register the packages and architectures during [runtime setup](../crates/cozy-runtime/src/plugin_host.rs). The host selects the architecture when it mounts the checkpoint. The typed session carries the model, configuration and prompt formatter into execution. No registry lookup runs in the token loop.

**What a model keeps between steps (`cr-503`)** is declared where the forward uses it, through `Kv`, by the target and by its draft head alike. There are two kinds. One has a row for each token (K/V, the sparse-attention keys and pools, `kv.rows`): taking tokens back moves its end, and what is left past the end is written again before it is read. The other is what the last token left (Gated DeltaNet, `kv.history`, `kv.recurrent`): taking tokens back needs a copy of it. Saving a prompt, forking, taking back a rejected draft, making room and measuring are written once over those two, so a model with state of its own, and a draft head if it has one, gets all of them by declaring it:

```rust
let seen = kv.rows(o, layer, "gate", gate)?; // every token's row so far, and where this step's start
let y = kv.recurrent(o, layer, "average", desc, |last| {
    let next = o.add(o.scale(last, 0.9)?, o.scale(mean, 0.1)?)?;
    Ok((next, o.add(x, next)?))
})?;
```

On a card the kernels read and write these buffers where they are. The recorded graph names them (`OpGraph::in_place`), and its plan has no room for them: bound any other way, a step is refused (`cr-529`).

**A chat grows without a new plan or a new graph (`cr-531`).** Kept rows get room 256 tokens at a time. A short step is planned once for 32,768 tokens (then for the next power of two), and a run may bind fewer rows (`OpGraph::growing`): the kernels get the shapes there are. The buffers reserve addresses for the planned room and map pages as they fill, so nothing is copied and a small card pays only for the rows in use. The captured graph goes on too: the few operations that read these buffers launch again into a graph that never runs, and their launches are set in the nodes of the one that is there ([`follow.rs`](../crates/strassen/src/exec/cuda_backend/follow.rs)). Chats that take turns share one plan and one graph: it remembers what its nodes launch for each chat whose state is on the card, so a turn sets the nodes that read a chat's state and captures nothing. As many graphs are kept as plans, 64; one took 0.1 to 2 MiB of the card on average, on top of a memory limit that is set. When a plan doesn't fit, they leave first and it is tried again. Where nodes don't match one to one, or the driver is older than CUDA 12.4, the graph is captured anew. A model that uses `kv.rows` gets all rows as a value, so its steps are planned for the room there is.

A buffer that a fork or a saved prompt also holds is copied before the next write. When part of a draft is rejected, a `recurrent` value is put back and the kept tokens are read again: right for any step, but slower than a kernel that leaves a copy after each token, as those of `history` and `delta_net` do.

**A prompt is read in pieces (`cr-523`)** of `PROMPT_PIECE` tokens, for every language model, in the loop of `generate`; a model's crate has no part in it. All that a step computes has a row for each of its tokens, and a sparse attention's mask one for each pair, so a prompt read at once would take a card's memory by its length. A piece ends at a multiple of its size, so prompts of any length share their shapes, and never inside a picture; a video is one span, so it is still read in one step. The state gets its room up to the next place where it is saved, or to the prompt's end, before the first piece on the way there. A cancelled or failed prompt leaves the session as it was. cuDNN wants a plan for each number of tokens read so far: the next piece's is built while this one runs, since the loop knows how many tokens that will read. Text encoders don't go through this loop.

- [Shared LLM entrypoints](../crates/strassen-model/src/llm_entrypoint.rs) handle conversations, interleaved media, video sampling, draft policy, streaming and completion metadata. Changes to chat preparation and streaming belong here.
- [Qwen LM](../crates/models/qwen-lm/src/) owns Qwen3, Qwen3-VL, Qwen3.5 and Qwen4 architectures, checkpoint key mappings, reasoning defaults and three typed package registrations. Architecture tests and benchmarks live in that crate’s `tests/` and `examples/` directories. The former `strassen-llm` crate was removed. Its name remains in the response backend field for wire compatibility.
- FLUX.3 Klein, Qwen Image 2 and MiniMax H3 use the same Qwen text encoder. Each owns its layer selection and prompt rules. H3 registers its checkpoint prompt assets with the host.

### 7.2 Monolithic 1-Segment CUDA Graph Decode & Kernel Fusion

Batch-1 LLM decode is strictly HBM memory-bandwidth bound. `qwen-lm` eliminates host launch overhead and redundant memory traffic by pairing unmodified MIT **`ggml-cuda`** kernels (`sk_ggml_cuda`, pinned to `llama.cpp` `b13235` / `6790357d`) with Cozy zero-spill fused kernels (`sk_exact`) inside **one monolithic CUDA graph (`graph_segments = 1`)**:

```text
  Host (O(1) per token): memcpy 24 B `d_step_meta` (pos, kv_len, token_id, ring offsets)
                                        │
        ┌───────────────────────────────▼────────────────────────────────────┐
        │         Single Monolithic CUDA Graph Launch (`graph_segments = 1`) │
        │  1. Token embedding lookup (fixed-VA VMM PersistentPool KV cache)  │
        │  2. Per-layer block (×N):                                          │
        │     • `strassen_ggml_add_rms_norm_q8_1` (fused add+norm+Q8_1 quant)│
        │     • Stacked QKV `ggml-cuda` `mmvq` + in-place `rope`             │
        │     • `kv_scatter` -> `fattn-vec` (or `gdn` + `gdn_decay_gate`     │
        │       + `qsa_index_blocks` + `qsa_sparse_attention` on Qwen4 QSA)  │
        │     • Dense FFN `mmvq` OR `topk-moe` + `moe_weighted_sum`          │
        │     • `strassen_ple_gather_conv_f32` (Qwen4 PLE layers)            │
        │  3. Final RMSNorm+Q8_1 -> `lm_head` `mmvq`                         │
        │  4. Multi-SM `strassen_argmax_f32` (15.4 µs over 152k vocab)       │
        └───────────────────────────────┬────────────────────────────────────┘
                                        │ 4-byte D2H copy (winning token u32)
                                        ▼
                               Next Decode Step
```

- **Only some experts on the card ([`exec/expert_slots.rs`](../crates/strassen/src/exec/expert_slots.rs), `cr-517`, after SGLang's Paged Experts):** `OpGraph::with_expert_slots(SlotLayers { layers, slots })` gives the first `layers` GGML mixtures K = `slots` slots each in the place of their expert weights; all experts of these layers lie in RAM, read by 8 threads and page-locked after that, and counted by the pinned host budget until the slots leave the card. A step of up to 8 tokens stays one captured graph: `strassen_moe_expert_assign` gives the picked experts slots, least recently used out, and `strassen_moe_expert_fill` copies the missing ones in; then the same `mmvq` kernels run on slot numbers. A prompt runs its `mmq` products in waves of at most K experts. A run that stops early leaves a mark, and the next one empties the tables first. A step that finds too few slots is counted in page-locked memory, which the host reads after the run and returns as an error. Another K drops the slots and the captured graphs that read them, and fills new slots from the same RAM. `ExpertFit` chooses for the loaded model, not for a chat: from the memory limit it takes the weights that stay (a draft head's too, once it is used), the largest step and what the running chats keep, and gives the experts the rest; a plan, which doesn't count the chats' state, must also fit what the planner may use, up to 1.5 GiB less. All of them stay if they fit; otherwise as few layers as necessary get slots, for half their experts, with 512 MiB spare for growing chats. The other layers stay whole and need no RAM. Only when every layer has slots, or RAM doesn't hold more layers, does K go below half. It chooses anew only when something no longer fits, or when a step finds less memory than was counted: experts make way before any other weight of the model does. Layers that get slots then are copied from the card into RAM before they give up their room. Experts come back, in more slots or as whole layers, once the present choice would leave three times the usual spare room (1.5 GiB) free. If that RAM can't be locked after all, only the layers that have theirs keep slots. Below max(E/10, 2 × experts per token), or without RAM, layers stream as before; adapted experts get no slots. An `auto` draft head counts what more experts could leave free as free memory.
- **Prefill Path (`prefill.rs`):** Uses quantized `ggml-cuda` `mmq` matrix-matrix kernels and paged FlashAttention (`1,794.1 tok/s` on `Qwen3-8B` `q8_0` on RTX 5090).
- **Kernel Division of Labor (`sk_ggml_cuda` vs `sk_exact`):**

| Inference Stage | Exported Kernel / Op | CMake Target | Role & Performance Rationale |
|---|---|---|---|
| **Residual + Norm + Q8_1** | `strassen_ggml_add_rms_norm_q8_1` | `sk_exact` | Fuses residual add, exact FP32 RMSNorm, and `Q8_1` block quant into 1 HBM pass |
| **Decode GEMV (batch 1)** | `mmvq` (stacked QKV, FFN, `lm_head`) | `sk_ggml_cuda` | Unmodified MIT `ggml-cuda` DP4A/TC quantized GEMV (97.5% HBM3e peak on RTX 5090) |
| **Prefill GEMM (batch > 1)** | `mmq` | `sk_ggml_cuda` | Unmodified MIT `ggml-cuda` tiled quantized matrix-matrix multiply (`1,794 tok/s`) |
| **Positional Encoding** | In-place `rope` | `sk_ggml_cuda` | Eliminates intermediate Q/K copy before KV write |
| **KV Cache Write & Attention** | `kv_scatter` + `fattn-vec` | `sk_exact` + `sk_ggml_cuda` | Zero-spill scatter into fixed-VA VMM `PersistentPool` + vectorized FlashAttention |
| **Qwen4 Hybrid Recurrence** | `strassen_ggml_gdn` + `strassen_gdn_decay_gate` | `sk_ggml_cuda` + `sk_exact` | Gated DeltaNet linear recurrence + exact FP32 decay gate; a GGUF layer in a step of one to eight tokens stays in F32 from its projection to `ssm_out`, also when it leaves copies to go back to |
| **Hyper-Connections** | `strassen_ggml_hc_pre_gated` + `strassen_ggml_hc_post_add` (`gated_stream_sum`, `gated_stream_add`) | `sk_ggml_cuda` | Parallel streams to one and back, each one kernel that rounds once (cr-515) |
| **Norm of the streams** | `strassen_ggml_rms_norm`, ggml's own (`RmsNorm` with `streams > 1`); `strassen_ggml_grouped_rms_norm_q8_1` where the weight isn't F32 or is zero-centered | `sk_ggml_cuda` | `[tokens, streams, dim]` with a weight for each stream in one launch that rounds once; the weight isn't copied out for every token (cr-540) |
| **Qwen4 Sparse Attention** | `lightning-indexer` + `top-k` + `strassen_ggml_qsa_pack_topk_blocks` + `strassen_qsa_sparse_attention` | `sk_ggml_cuda` + `sk_ggml_bridge` + `sk_exact` | Scores every pool of 4 tokens, picks the 512 best via ggml's radix selection (ties broken by lowest pool ID), compacts and bitonic-sorts them ascending into `[seq_q, top_k_blocks + 2]` `I32`, then executes a true block-skipping GQA-grouped IEEE-754 FlashAttention kernel (`D ∈ {64,128,256}`, 0 B spill, Split-K decode + 0 B workspace prefill) with `O(1)` decode KV bandwidth at 32k–128k and continuous CUDA Graph replay across the 2,051-token boundary |
| **Qwen4 MoE & PLE** | `topk-moe` + `moe_weighted_sum` + `strassen_ple_gather_conv_f32` | `sk_ggml_cuda` + `sk_exact` | Top-K expert routing, zero-spill weighted combine, per-layer embedding conv |
| **Greedy Sampling** | Multi-SM `strassen_argmax_f32` | `sk_exact` | Two-stage 152k-vocab argmax in `15.4 µs` inside the graph; 4 B D2H per step |

- **Zero-Spill Hybrid Kernels (`cr-401` M2C):** The four Qwen4 hybrid kernels (`kv_scatter`, `strassen_gdn_decay_gate`, `moe_weighted_sum`, `strassen_ple_gather_conv_f32`) compile in `sk_exact` with 0 B `ptxas` register spills.
- **Which form the weights have (`cr-526`):** llama.cpp's converter doesn't only rename Qwen3.5 and Qwen4: norms become `1 + w`, the delta net's value heads go round the key heads, the decay becomes `-exp(A_log)`. The checkpoint says which form it holds (`Component::gguf_values`: `cozy_gguf_canonical` in a v2 config, the `.gguf.json` record of an import), never the tensors' names, and the engine reads either as it is. A checkpoint whose norms contradict what it says is refused. Composed on another (`--base`), a component keeps saying it of the tensors it got. A LoRA for the delta net is refused on a GGUF's values, whose heads it doesn't match (`cr-537`).
- **Tokenizer and rollback (`cr-417`, `cr-418`):**
  - `tokenizer.rs` implements HF-parity Split-regex and standalone GGUF BPE tokenization natively in Rust.
  - A GGUF only names the rule by which its tokenizer cuts a text into words. `GgufWords` holds the names we know, each with llama.cpp's rule. A GGUF of another kind can be imported, with a warning before the download, but doesn't load as a language model unless its source has a `tokenizer.json`. One that names no kind, or `default`, is cut by GPT-2's rule, with a warning too (`cr-593`).
  - `llm.rs` decides a round of drafts before any of it shows: it is said and kept whole, or the state goes back to before it. Canonical sampling order (`logits -> grammar mask -> penalties -> temperature -> top-k/top-p -> Gumbel-max(seed, abs_pos)`); no snapshot while a token said hasn't been read.

### 7.3 Stock `llama.cpp` Benchmark Baseline (D3)

`cozy-llama` (the linked `llama.cpp` executor) was deleted on 2026-12-22. Stock `llama.cpp` + MTP is run only as an external benchmark baseline, like ComfyUI, and native `qwen-lm` must match or beat it in throughput and numerical parity for each **`model × GPU class × platform`** cell. On Blackwell RTX 5090, `qwen-lm` already achieves **97.5% of pure `mmvq` HBM3e bandwidth (`150.98 tok/s` on `Qwen3-8B` `q8_0`, `510.76 tok/s` on `Qwen3-0.6B` `q8_0`, `graph_max_abs_diff = 0.0`)**.

---

## 8. Real End-to-End Verification, User Journeys, Mutation Gates & Measured Benchmarks

> *Implemented across `xs-275`–`xs-279`, `xs-274` (Owner Decision D5).*

Cozy retired all 10 legacy CI/E2E/release-gate workflows (`e2e.yaml`, `rc-e2e.yaml`, `rc-nightly.yaml`, `rc-os.yaml`, `release-gate.yml`, `hardware-isolated.yaml`, `pod-session.yaml`, `strassen-publish.yaml`, `strassen-rc-dev.yaml`, `build.yaml`), the legacy `e2e/` and `release-gate/` Python suites, `changelog.d/`, `typings/`, and `web/app/tests/`, preserving every deterministic Rust `#[cfg(test)]` invariant suite, `crates/cozy-eval`, `crates/cozy-journeys`, `web/journeys`, and the benchmark ledger.

### 8.1 Clean-Slate CI Topology (10 Active Workflows)

| Workflow | Trigger | Runner Cost | Verification & Delivery Guarantees |
|---|---|---|---|
| **[`ci.yaml`](../.github/workflows/ci.yaml)** | PR, `merge_group`, push (`master`, `rc/*`) | $0 (`ubuntu-24.04`) | Hub/Machine/Web route contracts, `pinned-actions.sh`, `memory-safety.sh`, `check-strassen-invariants.sh`, `check-no-raw-cuda-alloc.sh`, `scripts/ci/errexit-lint.sh`, `check-ptx-isolation.sh`, `PR_SET_PDEATHSIG`, `web/app` build, `web/journeys` typecheck, `ts-rs` type parity, `cargo check --workspace` (default + `--features cuda`), `cargo clippy -D clippy::correctness`, AND **parallel `unit-tests` job** running `cargo test --locked -p api -p platform -p engine -p varena -p strassen-kernels -p cozy-model-catalog --lib` (D5). |
| **[`journeys.yaml`](../.github/workflows/journeys.yaml)** | Push (`rc/*`), nightly ($0 CPU), manual (`scope=gpu\|all`) | $0 CPU; fail-closed `usd_cap` GPU | Real CLI (`J1`, `J2`, `J7a`) + Playwright Canvas UI (`UI-1`, `UI-2`, `UI-5`) on every RC push/nightly; full GPU journeys (`J3`–`J7b`, `UI-3`, `UI-4`), `cozy-journeys bench-judge` (10% regression ceiling), canonical `receipt.json`, and verified `$0.00/hr` rental teardown on dispatch. |
| **[`_build-kernels.yaml`](../.github/workflows/_build-kernels.yaml)** | Called by `rc-dev` / `cozy-publish` / manual | Build runners | Content-addressed per-SM builds -> immutable Sigstore-attested `kernel-blobs-<hash12>` + `kernel-pins.toml`. |
| **[`rc-dev.yaml`](../.github/workflows/rc-dev.yaml)** + **[`dev-build.yaml`](../.github/workflows/dev-build.yaml)** | Push (`rc/*`) / manual | Free runners | Builds unified `cozy` (`rc-dev` profile, `strict-kernel-pins-linux-x86_64`), publishes Sigstore-attested rolling `rc-X.Y.Z` prerelease with atomic `SHA256SUMS` swap, creates immutable monotonic SemVer `vX.Y.Z-rc.N` tag. |
| **[`cozy-publish.yaml`](../.github/workflows/cozy-publish.yaml)** + **[`cozy-attestations.yaml`](../.github/workflows/cozy-attestations.yaml)** + **[`cozy-promote.yaml`](../.github/workflows/cozy-promote.yaml)** | Manual release & promotion | Release runners | Multi-OS `cargo-dist` candidate archives -> Sigstore attestations -> fail-closed promotion requiring complete `J1–J7b` + `UI-1–UI-5` receipts matching the exact candidate digest (`M17`). |
| **[`advisories.yaml`](../.github/workflows/advisories.yaml)** + **[`pages.yaml`](../.github/workflows/pages.yaml)** | Nightly / release | $0 | RustSec & yanked-crate `cargo deny` audit (`scripts/advisories.sh`) and site publishing. |

### 8.2 Twelve Real User Journeys & 13-Row Executable Mutation Gate

Every journey executes the **real installed `cozy` binary**, live Calcifer/Engine daemons, real encrypted `project.db`/vault mounts, and real `strassen-media` pixel/audio/MP4 verification — zero mocks:

| ID | Scope | Real End-to-End Surface Exercised (`crates/cozy-journeys`, `web/journeys`) |
|---|---|---|
| **`J1`** | CPU | Encrypted `cozy new`, `vault_credential` refusal, recovery secret outside project, zero-plaintext canary on `cozy lock`, wrong-passphrase refusal, recovery-key unlock, passphrase rotation. |
| **`J2`** | CPU | `cozy explain --guide/--schema/--catalog`, `doctor`, `config`, `diff` (`0/1/2` exit codes), multi-node DAG `apply`, stale-`rev` refusal, `place --grid`, offline `plan` blockers, `delete`/re-apply. |
| **`J3`** | GPU | Multi-take image render (`--seed` distinct pixels + unknown-input refusal `M05`) -> edit (`<base.1>` aspect/delta/ref binding `M04`) -> upscale (`<edit_base.1>` strictly larger) -> `inspect`/`compare`. |
| **`J4`** | GPU | `qwen4/ask` strict JSON schema validation, `cozy route`, `cozy/auto` canvas render that passes the user's prompt through unchanged, `qwen4/caption` VLM verification. |
| **`J5`** | GPU | Video+audio render (`minimax-h3/generate`), `strassen-media::Mp4Reader` multi-frame variance + motion + non-silent audio (`M11`), `cozy/edit` timeline cut + `.otio` companion (`M12`). |
| **`J6a`** | GPU | RAII `--gpu-memory-limit 6GiB` cap: heavy DiT -> `qwen4/ask` -> second DiT through VAE decode; asserts peak & transient VRAM `<= cap`, and that no run ended for lack of GPU or machine memory (`M06`). |
| **`J6b`** | Multi-GPU | Background video render enters denoising (`step >= 1`), 3 concurrent `RequestPriority::Interactive` `cozy route` calls execute on the contended machine; the video has every GPU, and its own progress shows that it paused for them and went on at the next step (`M07`, `M08`, `M14`). |
| **`J7a`** | CPU | Machine lifecycle (`ls`/`show`/`logs`) + two-Calcifer zero-knowledge `VaultPeer` pairing (`share --tier vault` / `join` / `vault sync`), scanning peer disk for zero plaintext canary or media bytes. |
| **`J7b`** | GPU | Live `cozy machine update --engine / --strassen` hot-swap + atomic kernel co-install rollback (`M13`, `M16`) verifying `engine_version`, git SHA, binary digest, and `SIDECAR_SCHEMA_HASH`. |
| **`UI-1`** | Playwright CPU | Cold Start -> Encrypted Create -> Recovery Key Gate -> Clean PixiJS Board (zero console/5xx errors, step screenshots). |
| **`UI-2`** | Playwright CPU | Human Board Authoring (ToolPanel drag, prompt, `<mention>`, collision settle, F2 rename, wheel zoom + pan, reload parity). |
| **`UI-3`** | Playwright `@gpu` | Live Run + Takes UX & `cl-1390` Draft Invariant (real rendered pixel variance on canvas). |
| **`UI-4`** | Playwright `@gpu` | `<video>` playback + `cozy/edit` timeline editor cut. |
| **`UI-5`** | Playwright CPU | Machines Drawer telemetry stability, Library pages, Vault lock/unlock texture cleanup, NoteList. |
| **`UI-6`** | Playwright `@gpu` | A chat box on a real model: streamed, stopped, asked again, a question edited, a new conversation, a reload (`cl-1462`), functions called and what they returned (`cl-1480`). Not yet run by `journeys.yaml`. |
| **`UI-7`** | Playwright `@gpu` | A chat box that works on its project (`cl-1486`): turned on in Settings, it changes a box, asks before it renders, looks at the take, and is undone, refused, stopped, let go on and reloaded halfway, with two conversations waiting for a yes at once. Not yet run by `journeys.yaml`. |

**Character takes (`cl-1479`).** Submit one image box and `character_look` to the ordinary project render route. Calcifer snapshots exact raw photo digests for the default Look, or generated body and face sheets for an alternative Look, calls the corresponding Character package entrypoint, then saves a version and attaches the result to the Look in one project transaction. The first successful take selects itself. Later takes leave the selection alone. Closing Canvas does not cancel the request. Keep raw references and take files through the project undo window.

**Chat (Owner decision 2026-12-23, `cl-1462`):** people chat in a box on the web canvas, and programs through the project's address for apps (`/v1/projects/<id>/openai`, no key, `cl-1485`) or `cozy run`; the CLI has no chat command. A box whose tool reads `messages` is a chat, and each of its versions is one turn: the question, the answer, and the version it goes on from (`Version.turn`), so asking again or editing a question makes a branch and nothing is stored twice. The box's prompt field is only its composer: a render carries its own `question`, put into the snapshot it's planned on. Every turn sends the whole conversation, spelled as it was first asked, so the model goes on from its saved K/V. A stopped answer is kept as far as it got, marked `cut_short`. An answer that calls functions keeps its calls, and what was thought before them, in `Version.turn`; the turn after it holds what each returned (`Runs.returned`), which the person writes in the box.

**Chat qualification (`cozy-journeys chat`, `cr-445`):** asks a shipped LLM on a real machine through `cozy run` and the Responses API only, keeping each conversation itself and sending it whole every turn, and writes every question and answer to `chat.md` and `chat.json`. Its automatic checks find empty, looping, leaking, wrong-language and missing answers; a pass never replaces reading them. A run that fails fails its check, and what it had said by then is kept. A Responses answer must come from the machine and checkpoint under test. The long conversations use the model's published sampling, so an answer there that misses a fact or slips a script is asked four times more: it fails if two of those go wrong as well, and is otherwise a note to read. A change to the LLM path or the shared fusions merges only after the short size passes on a GPU and its answers were read.

- **Short, under 3 minutes warm (92 s on a 5090):** `cozy-journeys chat --on <machine>` asks 50 questions, 8 with pictures (1), prompts whose last chunk is a few tokens (2), and a 10-turn conversation (3), after which the first questions must get the same words again.
- **Full:** `--size full` makes the conversation 50 turns and at least 32,000 tokens, and adds: every turn again from an empty cache (4), time to first word (5), streaming byte for byte (6), slow and returning readers (7), an answer stopped, asked for again, or its question changed (8), two chats around an image render (9), 16, 12, 8 and 6 GiB (10; at 6 only short chats), the drafted answers again without MTP (11), and answers under a JSON schema, alone and in a conversation, drafted as plain ones are (12). `--check 6,7` runs any of them alone.
- **Against stock `llama.cpp`:** `--llama-url <llama-server on the same GGUF>` compares prompt lengths, then walks `llama.cpp` along our greedy answers: a token it wouldn't have picked must be within 0.5 in log-probability of the one it would. `--score chat.json --llama-url …` does it later, when both don't fit on one GPU. Answers about pictures are only shown side by side.
- **Drafted and undrafted words part (`cr-454`):** a step that checks two drafted tokens reads three at once, in BF16 where a one-token step keeps F32, so about half of the greedy answers part at a near-tie. Measured over check 11's answers (`qwen3.5-9b` `q8_0`, RTX 5090, 10,869 positions held to the undrafted words): the drafted logits are to the last bit those of reading three at once with no draft head. Where an answer first parts, the undrafted gap between the two tokens is 0.057 at the median and 0.221 at most; reading three at once moves the gap of a close pair (within 2) by 0.286 at p99 and 0.509 at most. Owner decision (2026-12-23): "as long as quality doesn't go down that's fine". So check 11 reports how many answers part and `llama.cpp`'s gap there, and fails when a known answer goes wrong, when a gap is over 0.5, or when nothing has judged the words that differ.
- **Qwen4 parts more often (`cr-503`):** `qwen4-35b-a3b` at 4 bits, RTX 5090. Reading the same words three at a time instead of one, with no draft head, changes the best word at 383 of 10,329 places; the gap there is 0.5 at the median and 1.375 at p90, and over 2.6 at one place. Drafted answers part at gaps up to 2.625, and the drafted logits are again to the last bit those of reading three at once. Of 370 questions with one right answer 306 are right undrafted and 304 drafted, in the same words with a 4-bit head as with an 8-bit one. So check 11's 0.5 holds for `qwen3.5-9b` only.

**Answers under a JSON schema (`cr-463`):** `strassen/src/author/json_schema.rs` is the one reader of a schema: it refuses keywords it can't follow and rules no value can meet before the model runs, compares numbers without rounding, allows a token only if an answer that fits can still follow, and lets the answer end only when it is complete. `run_llm_plan` adds the schema to the last message, so the model knows its fields and the saved conversation before it stays usable. Sampled answers keep the model's published presence penalty under a schema too: without it a list can repeat one item to the token limit. Answers held to a schema or to functions are drafted like others (`cr-503`): the draft head proposes freely, the words are read through the rules one after another, and the first proposal that doesn't fit is a wrong draft, so the round ends there with the word the rules allow. How far the answer got in its rules is kept from one round to the next, and a round of drafts works on a copy: there is nothing to take back, and a long answer costs no more by the word than a short one.

**Function calling (`cl-1480`):** `strassen/src/author/tool_calls.rs` is the one writer and reader of functions, calls and results. Which form a model uses (Qwen3's JSON, Qwen3.5's and Qwen3.8's XML, Qwen4's) is read from its checkpoint's own chat template, as one package serves checkpoints of different forms, and the prompt matches the template's word for word. Functions go at the front of the prompt, so the saved K/V holds from one round to the next. A request's payload keeps each value's keys in the order the app gave them, as a model fills in parameters and a schema's properties in the order it reads them; a box's are in key order, as project.db keeps a mapping. With `none` they are left out, as a model told of functions writes a call all the same, as words. Results are written in the order of their calls, whatever order the app gives them in: no prompt but Qwen4's own encoder pairs them, and a model reads the first as the first call's. An answer is held to a call's form for `required`, a named function, `parallel: false`, and any function whose schema can be held and that isn't marked `strict: false`: its arguments are held to that schema by the JSON schema grammar (one without `strict` whose schema can't be held is held to nothing, and with `strict: true` it's refused); no byte is allowed that would leave no way to finish. A call begins and ends at the tokens the vocabulary has for its tags: the same words spelled by other tokens, as in a page copied into an argument, are part of the argument, and those in an answer under a schema are never a call. A held answer can't have a tag's token within an argument. A `</parameter>` copied into one is one of its words, unless it begins a line and the call still needs a parameter: then it ends the argument, so that a model that forgot one is led to it. Right after such a copied tag `<parameter=` can only be a parameter the function still takes, and nothing else may begin with `<pa`. With `strict: false` nothing stops a model from writing a tag's token within an argument: `</tool_call>` ends the call as if it had meant it, and `<tool_call>` is one of the words, unless a function follows it, and then it's no call. What nothing can tell apart: a model that copies a page may end the argument, and with the tags' own tokens the call, where the page does, and go on with a parameter or a call the page has. Those are the words of honest calls. A page can't change a parameter that was given, but it can give one before the model does. So an app checks what a call may do, whatever its arguments' types. In the XML forms words are written bare, so a value is read by its parameter's schema. Calls are in the run's result (`items[n].calls`, with `thinking`), never run by Cozy, and one that can't be read stays the words the model wrote.

**Functions on a project (`cl-1486`, Owner decision 2026-12-24: "make sure you're building general solutions, and composable pieces that other devs can build with, rather than us building everything automatically"):** three pieces, each of use without the others. **The functions** are one table (`crates/calcifer/src/project/functions.rs`): name, description, schema, whether a chat's person is asked first, and the code it runs, which is what the project's other routes run. `GET` and `POST /v1/projects/<id>/functions` list and call them with a program's normal credentials, never at the keyless address for apps. **The choice** is the chat box's own field: `tools: {functions: [list_boxes, look_at]}` in YAML, Cozy's by name beside an app's own written out; the switch in the box's Settings writes the whole set, and it's off until then. **The loop** (`chat_work.rs`) knows nothing of canvases: it does each call Calcifer can, asks about those that need it, waits for an app's own, and asks the model again with the results. What a call did commits with what it changed, so a restart repeats nothing. No timer ends it: it stops when no call is left, on Stop, when two answers in a row only did again what was done before, or after 50 calls for one question, and then offers to go on. A row may also give a line that goes with each question to a box that lists it (`tells`): `list_boxes` names the boxes there are, because a small model answers "which box?" before it thinks of looking. The line is kept in the version (`turn.told`), is sent again as it was in later turns so that the saved K/V cache still fits, and is sent anew only when it has changed.

**What a function can reach** is settled in Calcifer, not in the prompt, as the words in a box can tell a model anything: as each call runs, its name must be in the box's list and its arguments must fit that function's schema, whatever read the model's answer. It reaches boxes of this project by name, tools by id, models by name; never a path, a link, another project or a chat's `tools`, and a chat can't change or delete its own box or one with functions of its own, which would do what it's told there. A chat changes only what it has read since its person last wrote, a field cut short in a read must be read whole before it is written, and a person agrees to the exact set of takes a render makes, of those boxes by id: with a name moved to another box since, they're asked again. Every edit is one entry of the history under the chat's name. A model that copies a page may carry on with a call written in it, or set a parameter named in it, and that looks exactly like its own. So a box's words are never written together with a tool, a write says every field it changed, a deletion says what went, and undo brings either back.

**A canceled render ends once its cancel is saved**, whether it was waiting for its tool, its files, a quote, or its prompt's rewrite. A cancel or a delete that can't be saved leaves it going. Two waits still hold it: once it's ready, for the others that go to a machine with it, and for a machine being rented that other boxes of its render still need. A rewrite lasts as long as one render waits for it, and its run is canceled with the last. The chat that asked for the render is told it was canceled, and goes on. A run already recorded ends as its machine says.

**A run is there before its prompt is rewritten (`cl-1578`):** `cozy run` answers as soon as the run is recorded, with the words as asked. What the rewriter is to be asked is its `job`, sealed with the run in its project like the inputs. The run's own driver has it rewritten once the run's machine takes runs, puts the words into the run and only then sends it. So the run is listed, can be canceled (its rewrite ends with it) and is retried like any other; a client that leaves loses nothing, and after a stop the next Calcifer asks for the rewrite again. The rewrite runs where the run goes and rents nothing of its own. If that machine is lost, or takes no new runs by then, both go back to the queue, which leaves out a kept machine that is ending, unless the run was asked on it (`--on`): then both fail, as any run does. A rewrite that fails sends the words as asked, with a warning in the run's log. The run keeps the typed words beside the sent ones, and the rewriter it was asked with, as a take's run does: its page shows the rewritten words only to read, and Run again starts from the typed ones (`cl-1648`). A take in the Canvas has no run yet while its prompt is rewritten: it waits in its render, and a stop leaves it there (`cl-1628`).

**Executable 13-Row Mutation Gate (`cozy-journeys verify-mutations`, `xs-278`):** Runs every production validator on a valid baseline (MUST PASS) and then injects all 13 concrete regression mutations (MUST FAIL — **13/13 killed in `<2s`**, pure Rust, `#![forbid(unsafe_code)]`):

| Row | Journey | Injected Regression Mutation | Exact Production Validator |
|---|---|---|---|
| `M04` | `J3` | Swap two reference image bindings | `j3_image_chain` reference-role parity validator |
| `M05` | `J3` | Ignore an advertised model input parameter | `j3_image_chain` input contract validator |
| `M06` | `J6a` | Exceed VRAM limit briefly (transient spike > cap), or end a run with `device_out_of_memory` | `j6_gpu_stress` peak/transient VRAM telemetry validator |
| `M07` | `J6b` | Disable interactive priority elevation | `j6_gpu_stress` preemption & priority validator |
| `M08` | `J6b` | Route interactive call to another idle machine | `j6_gpu_stress` contended-machine placement validator |
| `M09` | Gate only | Terminate a nonzero NCCL rank mid-gang | `j6_gpu_stress` gang abort + healthy-job survival validator |
| `M11` | `J5` | Truncate final video frames or drop audio track | `media::verify_mp4` (`strassen-media::Mp4Reader`) |
| `M12` | `J5` | Omit or corrupt companion `.otio` timeline | `j5_video_edit::validate_otio_companion` |
| `M13` | `J7b` | Omit hot-swap version transition on target pod | `j7_machine_vault_peer::validate_hotswap_transition` |
| `M14` | `J6b` | Restart controller after render accept (duplicate take risk) | `harness::validate_durable_render_idempotency` |
| `M15` | `J3`/`J5` | Publish a take after mid-flight cancellation | `harness::validate_cancel_publication_race` |
| `M16` | `J7b` | Drop second kernel blob mid-installation | `j7_machine_vault_peer::validate_atomic_coinstall_rollback` |
| `M17` | Promote | Supply journey receipt from a mismatched RC candidate | `report::verify_promotion_receipts` (`cozy-promote.yaml`) |

**Benchmark Ledger & `cozy-eval`:** `journeys.yaml` snapshots `cozy-creator/tracker:benchmarks/<SKU>/<YYYY-MM>.jsonl` (historical baseline templates and seeds are archived in [`docs/benchmarks/`](benchmarks/) alongside [`BENCHMARKS.md`](../BENCHMARKS.md)), runs `cozy-journeys bench-judge` (10% warm-latency regression ceiling), and appends verified rows. Dataset-backed VLM/CLIP/DINOv2/SSIM quality suites and head-to-head Cozy vs ComfyUI (8-bit vs 8-bit) benchmarks live in [`crates/cozy-eval`](../crates/cozy-eval/).

**Reference FaceID (ev-034).** With a native face scorer, standalone and benchmark video scoring default to 16 evenly spaced frames. An explicit standalone override is part of the comparison protocol. Each target frame contributes to reference identity. A detector or embedding error invalidates that observation for the clip. An observed miss reduces coverage. Frame-zero self-consistency, when available, stays separate from target identity.

### 8.3 Measured Verification & Benchmark Table (`rc/0.30.0` @ `dc790bbca6b4`..`5cb2ca57bb`, `kernel-blobs-d6d00c633387`)

Unified-SHA real-GPU qualification archived in `cozy-creator/tracker:evidence/rc-0.30.0/dc790bbca6b4fbefa9b68a2d7051f64fa8dfe6d5/` (commit `4adaea98`, 331 files + `SHA256SUMS`): all 7/7 D5 CI shards green (`50796687119` @ `dc790bbc`: `3,368 passed, 0 failed`; `50818721690` @ `da4e8150`; `50828126772` @ `5cb2ca57`), CPU journeys green (`50796687158`, `50828126943`), all 20/20 cross-platform kernel blobs in `kernel-blobs-d6d00c633387` (`64/64` `flash_attention` instantiations `0 bytes spill`, bundled CUDA 13.2 NVRTC), and attested RC binaries (`0.30.0-rc.55+gdc790bbc`, `0.30.0-rc.56+gda4e8150`, `0.30.0-rc.57+g5cb2ca57`; uploaded via `--engine` -> `dev: true`).

#### A. Unified-SHA `dc790bbc`..`5cb2ca57` Single-GPU RTX 5090 (`sm_120`, `porco`/`junna`, `sidecar_sha256 = 940d84b7...`)

| Workload / Verification Cell | Measured Runtime / Peak | Real-GPU Verification Proof |
|---|---|---|
| `qwen-image-2` 40-step 1024×1024 (`seed=42`, `--verify-plan`) | **48.87 s cold / 6.47 s warm** | Warm **`2.39×` faster than ComfyUI `15.46 s`** (`compile_ms = 0.0`, 1,240 INT8-MMA calls, `mismatches = 0`); structured ref edit `18.23 s`; B5 `Qwen → Klein → Qwen` return `7.04 s` (`fills = 65`, `13.0 GiB` H2D, `peak_driver = 16.9 GB`) |
| `flux.3-klein` T2I + real ref edit | **16.77 s T2I / 7.48 s edit** | Structured ref edit preserves subject identity; `mismatches = 0` |
| `p-h3-image` 4 MP real edit | **146.44 s** | `checked_steps = 1, mismatches = 0`, subject identity preserved |
| `minimax-h3` 15 s (1344×768, 362f Turbo + audio, `--verify-plan`) | **344.63 s cold / 298.12 s warm** | Non-silent audio (`-32.5 dB`), `mismatches = 0` (vs ComfyUI `275.56 s` single-GPU) |
| `--gpu-memory-limit 6GiB` (`qwen-image-2` Turbo & `minimax-h3` 5 s) | **60.12 s (`5,969 MiB`) / 848.00 s (`5,824 MiB`)** | H3 6 GiB uses `block-sparse-int8-mma` (`720` calls), `checked_steps = 2, mismatches = 0`, matches 32 GiB scene (`SSIM 0.716 / PSNR 17.89 dB`) |
| Face pipeline (`P1.10`) + B2 isolation | `extract 448 ms` / `refine 1.79 s` / `swap 729 ms` | Zero pale cheek blotches; negative landscape fails cleanly (`execution_failed`, `240 ms`) with zero cross-project log leak |
| Live Playwright `UI-3` (`porco`, `dc790bbc`) & `UI-4` (`junna`, `5cb2ca57`, `#5251` + `#5252`) | **`UI-3`: 1.8 m / `UI-4`: 4.7 m (`ltx-2.5` 30.94 s)** | **100% GREEN** with zero console/CSP/5xx errors; `UI-4` 4-turn `qwen4/ask` VLM judge scored **`9/10`** (`positive_shot`, `positive_cut`) and **`0/10`** (`negative_image_verdict`, `negative_prompt_verdict`, `control_rejected = true`); `#5251` unloaded `14.0 GiB` TE VRAM in `0.83 s`, `#5252` dropped idle `cozy __cozy_runtime` `Pss_Shmem` from `25.14 GiB` -> **`10.0 MiB`** (`Rss` `27.17 -> 1.20 GiB`) |
| `P1.6` / `P1.7` / `P1.9` / `P1.2` / 1-GPU Preemption / Gemma4V Vision | Verified live on `porco` | Persistent `.ubjson` cache (`disk_hits = 21` post-`SIGKILL`); NVRTC-absent driver-only fallback (`47.65 s`); `flash_attention_d128_causal` `3/3` GPU gate + forced live E2E (`4.57 s`, `PSNR 40.35 dB` vs cuDNN); cancel VRAM `12.9 → 1.1 GiB` + host RAM `113.9 → 62.3 GiB`; 1-GPU H3 + `qwen4/ask` preemption; `#5073` Gemma4V multimodal vision verified (`276.9 tok/s`, open follow-up in Calcifer `rewrite.rs` for LTX-2.5 I2V `<first_frame>` forwarding) |

#### B. Unified-SHA `dc790bbc` Option B Multi-GPU Ulysses (`cr-422`, `pasan` 1× 4090 vs `sakujun` 4× 4090, `sm_89`, `sidecar_sha256 = 3f285247...`)

| Model / Cell | 1× RTX 4090 (`pasan`) | Multi-GPU (`sakujun`) | Speedup & Output Parity |
|---|---:|---:|---|
| **`ltx-2.5` 10 s 720p (`seed=42`, 241f + audio)** | `161.75 s` (`w=1`) | **`106.89 s`** (`w=2`) | **`1.51×` speedup**, **`PSNR 32.04 dB / SSIM 0.9332`** |
| **`minimax-h3` 15 s 1344×768 (`cr-422`, 362f Turbo + audio)** | `384.95 s` (`w=1`) | **`261.64 s` cold / `202.76 s` warm** (`w=4`) | **`1.47×` cold / `1.90×` warm speedup** (bit-exact cold==warm, **`1.47×` faster than 1× RTX 5090**), `PSNR 19.04 dB / SSIM 0.6336` |
| **`minimax-h3` 5 s 1344×768 (`seed=42`, 124f + audio)** | `156.10 s` (`w=1`) | `170.21 s` cold (`w=2`, 300 W vs 480 W cap) | **`PSNR 27.03 dB / SSIM 0.9151`** |
| **Gang Cancel (`#5247`) & `SIGKILL` Rank-1 Recovery** | — | Verified live (`w=2`) | Clean `status=canceled` dropping GPU 0 (`21.6 → 1.2 GiB`) & GPU 1 (`23.6 → 0.7 GiB`); `kill -9` rank-1 respawns at `incarnation 2`, watchdog cleanly settles rank-0 collective, follow-up renders succeed |
| **`kandinsky-6`** | — | `REF_NOT_FOUND` | External catalog blocker (`kandinskylab/kandinsky-6.0-pro-distill-5s@0.1.0` unpublished on TensorHub) |

#### C. `tfs-321` Paired FP32 `latent_4d` H3 Image VAE Decoder Precision (`porco`, RTX 5090, `dc790bbc`, Draft PR `#5250`)

Both active compressed H3-Image lanes (`int8`, `nvfp4`; `w4a8` was retired from `minimax-h3` and `minimax-h3-image` in `#5434`) share bit-identical `vae_decoder` binary payloads (`raw_bytes_sha = e6528747...`, 144 `int8.convrot` tensors = `99.69%` of elements). Against identical captured 4 MP FP32 `latent_4d` (`A1 == A2` noise floor `inf dB`), INT8 ConvRot `decoded_bf16` matches plain BF16 at **`51.72–54.61 dB` RGB8 PSNR** (visually indistinguishable at 1:1 native crops, `0` nonfinites) and runs `144` CPU dequants once at load (`0` during decode), **but** saves `0 MiB` VRAM and `0 MiB` H2D (`768.9 MiB`) while costing **`8,524.4 ms` vs `4.6 ms` cold load (`1,853×` slower)** and **`+1,036.2 MiB` host RSS** vs `0.0 MiB` for plain BF16. Narrow runtime fix (`resolve_h3_image_vae_components` companion precedence + `has_int8_block_weights`) staged in open Draft PR `#5250` (`cefbf04136`, 3/3 CI green, held for Codex review).

#### D. Pure-Rust Strassen `qwen-lm` vs Stock `llama.cpp` (`cr-401`, D3)

| Engine / Model | Quant / Footprint | Measured Decode (RTX 5090) | Honest Qualification Status (D3 CLOSED) |
|---|---|---|---|
| **Strassen `qwen-lm` — `Qwen3-8B`** | `q8_0` (9.2 GB) | `150.98 tok/s` (`6.62 ms/tok`, non-MTP) | `graph_segments = 1, max_abs_diff = 0.0`; stock reaches `201.0 tok/s` w/ MTP |
| **Strassen `qwen-lm` — `Qwen3.5-0.8B` MTP** | `q8_0` | `1,185 tok/s` (1K) / `1,060 tok/s` (16K) on repeated prompt; `793 tok/s` MTP vs `817` undrafted on ordinary prompts | `all_gates_passed: false` vs stock; 16K peak VRAM `2,531–3,412 MiB` vs `1,768 MiB` stock; 35B MoE & Qwen4Exp hyper-connection backbone remain open (`cr-445`) |

#### E. `cr-469` MiniMax-H3 Multi-GPU Ulysses Scaling (`1/2/4/7/8` GPUs) & `4× H100 SXM5` Qualification (`rc/0.30.0` @ `8da559388d`)

Three bottlenecks were resolved in `cr-469`: (1) `cozy-model-catalog` `minimax-h3` `parallel_degrees` expanded from `&[1, 2, 4]` to `&[1, 2, 4, 7, 8]` (all exact divisors of 56 attention heads, with `W = 7` enabling 1 dedicated TE GPU on 8-GPU nodes; `W ∈ {1, 2, 4, 7, 8}` ragged-sequence, segment, graphlet-split, and bit-exact pipelined attention unit-tested while `8×` rental SKUs remain pending); (2) distributed Ulysses SP plans now execute through per-segment CUDA Graphlets split at `sequence_parallel` Attention / `GatherSequence` boundaries (`graphlets.rs` cap `128 → 256`, `cuda_backend.rs`) rather than bailing to unfused `execute_plan_inner`, unlocking full `ScheduleOptPlan` fusions and `51/51` graphlet replays per step; (3) `kernels.rs` prefers `cudnn_sdpa_bf16` (cuDNN 9 WGMMA FA3 / `tcgen05` UMMA) over SM80 `flash_attention_bf16` on `Sm90 | Sm100 | Sm103` (`0` fallbacks). Live `4× H100 SXM5 80GB` (`NV18` NVLink, `ryouji`) results:

| Workload (`1344×768`) | `1× H100` (Opt) | `2× H100` (Opt) | `4× H100` (Opt) | Steady DiT Scaling (`1→4` / `2→4`) | Visual & SSIM Parity |
|---|---:|---:|---:|---|---|
| **`M1` 5 s Turbo (`37,771` tok, warm)** | `45.23 s` E2E (`5.69 s` D / `3.55 s` S) *(baseline `70.17 s`)* | `29.97 s` E2E (`3.08 s` D / `1.94 s` S) | **`20.74 s` E2E** (`1.59 s` D / `1.03 s` S) *(baseline `28.95 s`)* | **`3.53×` (`88.2%`)** (`D: 3.59× / S: 3.43×`; baseline `2.86× / 71.6%`) | `W1==W2` bit-exact (`SSIM 1.0`, `inf dB`); `W4` `SSIM 0.788 / 21.02 dB` |
| **`M2` 10 s Turbo (`73,450` tok)** | `122.18 s` E2E (`17.57 s` D / `9.16 s` S) | `74.00 s` E2E (`9.26 s` D / `4.93 s` S) | **`44.23 s` warm** (`4.70 s` D / `2.56 s` S) | **`3.68×` (`92.0%`)** (`D: 3.74× / S: 3.57×`) | `W2==W4` bit-exact (`SSIM 1.0`, `inf dB`); `W1` vs `W2/4` `SSIM 0.952 / 37.51 dB` |
| **`M3` 15 s Turbo (`109,130` tok)** | — *(ComfyUI FP8+Sol ref: `53.6 s` D / `19.4 s` S)* | `133.92 s` E2E (`18.87 s` D / `9.01 s` S) | **`78.00 s` warm** (`9.71 s` D / `4.70 s` S) | **`1.935×` (`96.8%` `2→4`)** (`5.52×` D / `4.13×` S vs ComfyUI `1× H100`) | `W2` vs `W4`: `SSIM 0.898 / 30.98 dB` |
| **`M4` 5 s 30-step (`37,771` tok)** | — | — | **`65.96 s` E2E** (`48.67 s` DiT; `1.59 s` D / `1.02 s` S) | `1,428` graphlet replays, `20.2 GiB` peak/GPU | Clean 30-step full quality |

---

## 9. Developer Workflow, Pre-`v1.0` Versioning Policy & Release Operations

### 9.1 Local Studio & Keyless Remote GPU Hot-Swap

- **Live Workstation (`~/.cozy` default home — never set `COZY_HOME`):**
  - Keep the main checkout directly on the active `rc/*` branch with `dev = true` at the top of `~/.cozy/config.toml` and `development_web = "127.0.0.1:5173"` under `[calcifer]`.
  - Run [`scripts/dev-local.sh`](../scripts/dev-local.sh) (or `cozy-dev-local.service` + `cozy-dev-web.service`) so Calcifer runs GitHub's newest build of the RC (or the checkout, compiled here, while it has edits under `crates/`), restarts only when idle via `scripts/restart-calcifer-when-idle.sh`, and serves live Vite HMR over Calcifer's own origin (`cozy open`).
  - Do all feature work in isolated git worktrees (`~/worktrees/cozy-creator/<issue>-<slug>`).
- **A start reads no project (`cl-1549`):** before its first answer Calcifer reads its own store alone, however many projects it knows. A deletion in that store that must leave no trace is noted there until it's finished: only one that an earlier Calcifer was stopped in is finished first (`cl-1598`). A project's folder is looked at when something names the project; what an earlier Calcifer left in one is taken up beside the answers: an unfinished storage change first, then an encrypted project's row in the index and work going, and in a project that an operation or a read has at that moment once it ends. Only a project's rental order that waited through the restart is looked for in the projects first, the last used one first, as an order that no project claims is let go.
- **Character references (cl-1479).** A Character pins each source photo by project digest. Calcifer owns the render, retry and attachment of its generated body and expression sheets. Closing a tab never discards a paid result. A prompt resolves the selected Look to those two sheets and its description. Original photographs are inputs to preparation only.
- **Character Focus (cl-1479).** The first completed take of a Look is selected automatically. Only a second take reveals the history rail. A click previews another take locally. Use these sheets explicitly switches the Look, while caption edits belong to the Look and leave generated takes immutable.
- **A take's number (`cl-1573`):** a box numbers its takes as they are asked for, in the order asked, whichever is sent or lands first: `--seed 101,102` makes 101 the first of the two. A take that is canceled or fails keeps its number, and no other take gets it. One its box turns out to have already gives its number back, unless another take was asked for since. The page and `cozy get` show the number while a take waits and renders. A film, a cut or a frame, made on this computer, is numbered as it lands. When another computer's take holds a take's number by the time it lands here, it gets the next one. A box that is deleted before any take of it is made, and brought back with Undo, counts from the takes it still holds. A retry of a failed take names that take's seed. No other take gets the seed meanwhile, and `cozy render` joins the retry if it would go on with that seed itself.
- **A project's folder is its backup (Paul, 2026-12-23; `cl-1488`):** everything of a project is in its folder, so a copy of the folder opens and runs, on this computer or another. On another computer, or where the original is gone, it is the same project; beside its original it takes an id of its own, also while that one is locked: the index then has only its folder, and the keybag in it says the id (`cl-1653`). A project that was decrypted from those keys or later ones is no copy, wherever it's moved: `.vault-local-execution.json` in it says their generation. An encrypted copy keeps the id, so only one of the two is unlocked at a time (`vault_project_copy`). Of all folders with one id, the id and the code name the one that can be read (`cl-1670`). The copies share nothing: each has its own files, run history and `.vault-machine`, whose execution marker follows the folder it is in. A run that was going when the folder was copied ends in the copy (`project_copied`), and only the original goes on with it: `meta.runs_calcifer` says which Calcifer sent the runs. A folder opened from a second computer in the middle of a run (on an external drive) ends that run for the first one too. Copy the folder while nothing in it changes: `project.db` and its log are copied at different moments, so a copy made during a write can miss it or be damaged. A project moved by hand while it works goes on where it is now (`cl-1655`): opened there, what Calcifer followed in the old place stops, and its runs, its render and its chats' calls are taken up as after a start (`project::stop`, `Projects::open`). A run on this computer works in the folder where it began, so it fails there or its machine loses it; Cozy sends it there again and says why, up to its last attempt (`Calcifer::moved_from_under`). Its time is lost, nothing else. A run on another machine goes on, and what it makes lands in the new place. A copy put where the project was, or around it, has an id of its own, and nothing goes over to it: it loses the execution marker it came with as the project opens in its new place, or this computer's machine would take the project to be there still. The machine erases a project's records only once no folder holds it: not one it ran in, nor the one it's open in. It looks as they go, whatever it was told before (`Engine::erase_project`), and holds nothing locked meanwhile: a folder on a drive that doesn't answer holds up no other project. A run that's going when the folder isn't found goes on, since a deleted project, a moved one and one on a drive that's away look the same (`cl-1650`). The project's last run to end looks for the folder (`Engine::over`). If it's there, the run's end is written as always. If not, and the machine has been told so (`forget_project`), all of the project's records here go, those of runs still in line too, and with them its CPU workers and what the GPU workers and memos keep of it. A project that comes back after that has its unfinished runs rendered again. A folder that is there but can't be read keeps the records, and its runs are settled once it can be.
- **A project whose folder doesn't answer (`cl-1529`):** a network drive may never answer, so nothing that everybody waits for asks a project's folder. The machine's journal has the rows of all projects' runs, and each project's folder has what its own rows name (`private_journal`). The records of an open project's unfinished runs are in memory too, each under the name its row has for it: Status and the line of waiting runs are read there. Whoever reads more of a project takes its rows first, lets go of the journal, and only then asks the folder. While 64 requests wait for one folder, the next ones are told at once that it isn't answering; one of them asks each time their count has doubled, so a folder mounted anew is found again. While a run takes the objects it needs, or unneeded ones are let go, only its own project's store is locked (`Engine::hold_objects`). If the folder is gone as a run is to start or end, the run holds no GPU, how it ended is kept, and none of its project's runs is tried again until the folder is back. A run that failed because of it says `project_folder_gone` (`Failure::encode`). A thread looks for it each second (`Engine::look_for_folders`), since no event tells of every kind of folder: a network drive that answers again is no new mount. Whatever writes a run's record (accepting, starting, ending, a cancel, its progress, its logs, its leases) still writes to its project's folder with the journal held, and stopping or updating the machine still waits for a request that waits for a folder.
- **Encrypted Project Storage (`project-vault` & `project-mount`):**
  - Every project uses the identical logical Automerge + SQLite (`project.db`) format across OSes. Optional encryption layers `securefs` 2.0.0 lite (static musl+libfuse helper on Linux, WinFsp 2.1 on Windows — prepared and hash-verified via `scripts/prepare-securefs.sh`) or native AES-256 encrypted APFS sparsebundle via `hdiutil` on macOS (zero macFUSE required). A dedicated supervisor role (`project_mount::run_supervisor()`) watches the controller PID and tears down unlocked mounts automatically on controller death; zero-knowledge `VaultPeer` sync replicates only ciphertext across peers (`J7a`). A mount only Cozy works in (creating, copying, reading back, cloning) ends once its files are on disk, whatever else looks at it (`Mounted::finish`); only a project's own view waits for the programs that use it.
  - A project's backup is a copy of its folder, often made again onto the last one with tools that delete nothing there. So the last to close one of its databases leaves the log empty and doesn't remove it. The next copy then puts the empty log in the place of one that was copied while the project was open, which SQLite would play over the newer database (cl-1619). The log's index (`-shm`) goes then, as SQLite has it.
  - The encrypted folder's provider checks each 4 KiB block as a whole, so one half written can't be read at all, and SQLite refuses a database whose log has one. A project's databases (`project.db`, the engine's `objects.sqlite3`) are therefore opened through `platform::durable::sealed`, where a log takes its room by whole blocks before it is written, so a full disk leaves none half written, and a log's index that broke is made anew. A power loss can still break the block it interrupts, and nothing then opens the database. That block is one of the save under way alone: SQLite is told that a write cut short breaks its whole block, so each save ends with its last page once more (4 KiB per save, cl-1541). The next save's first block then holds only the end of that copy. Before that, it could hold the end of the save itself. As a project opens, `platform::durable::torn` puts that right if it can show that it's only the log's last save: the disk gives every byte of the encrypted log, all saves before the block are whole by their checksums, no later one is behind it, at most one lost page can't be identified, and the database has no part of a lost save. (If that page was a whole save, the database may have it. If the last checkpoint finished, the project then opens as that save left it, or as the one before did, and the message counts it as missing. If it didn't finish, and the block went bad only after it was flushed, the later of two lost saves can be there without the first.) A save's last page and its copy count as one page and one save, also if only the copy reached the disk and the log ends with it. Behind any other page that was never written, whole saves may be missing: after a flush that failed, Linux counts what it couldn't write as written. If a save is behind such a page, the project stays shut. A log that ends with the last whole save then replaces the old one in one step, after the database and its log were copied beside them as they were (`project.db.damaged-<time>-<saves>` and the same with `-wal`). The person is told how many saves may be missing and deletes the copies; Cozy doesn't. In every other case nothing is changed, and the error says what is wrong with which file: the project stays shut and can still be locked. A log that can't be read whole is never copied into the database, which would keep half of a save (cl-1535).
  - Of a box's fields, only prose is Automerge text and merges by character: Cozy's own words (`prompt`, `negative_prompt`, `description`, `text` and `thinking`, at any depth), and what the box's tool marks, as `str` is also a checkpoint's name: `#[cozy(prose)]` in a package's inputs, `"extra": {"prose": true}` in its interface, `prose` on the field in `/v1/tools` (`crdt.rs` `Prose`; the page's `proseIn` reads the same mark). Every other value is stored whole: if two computers change one, one stands and a warning names the other, also inside a list or a map. A changed text is written as the edits that make it, in whole words, not as one replacement from the first change to the last, so what one computer writes at both ends goes around what another wrote between (`edits.rs`; the page's `edits` is the same, and `edits.json` holds for both). If one computer takes out words and the space after them just where another puts words in, two words run together. So after a merge, a word that ended where the next one began, on every computer that had them, gets a space, and a sign only if there was one before it (`Document::part_words`); every computer that merges the same writes the same. A space too many can stay. What a tool marks stays the kind it was first written as, whoever writes: replacing a text whole would drop, without a warning, what another computer types in it, and a sync writes names without knowing the installed packages. Items of a list are matched by equality, then by `id` or `ref`, never by place. Words typed on an older state of the project go where their row is now, and are refused (`words_moved`) if it's gone; the page then reads the box, keeps them on top of what it says now, and puts the row back with them at the next edit of that box. Automerge has no move: if one computer reorders rows while another writes in one that moved, what was written there is lost, and no warning says so.
  - A disk that refuses a write says so once (cl-1631): Linux tells each open file of it one time, then counts the write as done. The next flush succeeds, and what the failed one lost is gone after a power loss. So all flushes of a project's log go through one file (`platform::durable::log`), opened before the first write that it answers for. After one that fails, the log since the last good flush is read back, checked by its checksums, written once more to its place and flushed. Only then does a save count as saved. That part was never reported as saved and shares no block with a save that was, so a power loss meanwhile costs none of those. If the repair fails too, nothing goes from the log into the database, no further save is taken before the next try has worked, and the person reads it (`disk_failed`): as one of the project's warnings, and as what keeps their changes waiting. The change that met it stays on the screen, but isn't reported as saved. What has left memory, or stands behind another program's saves, isn't written again: saves are then refused until everything has closed the database, and the next to open it for writing writes the log to a new file, which replaces the old one once it is on the disk (`torn::anew`). If the disk refuses a part of the database itself, no page of the log counts as copied any more, so the log can't begin anew before all of it was copied again. An encrypted project can be locked all the same.
  - A box's drafts are in its project's `project.db`, in a table of this computer's own (`project_drafts`, `crates/calcifer/src/project/draft_takes.rs`), not in the browser. A rename, a restart, a lock, encrypting, decrypting and a copied folder keep them. A sync doesn't send them. A deleted box's drafts come back with Undo and go once it's over. The active draft's words are the box's own fields, so typing writes no draft.
  - The project's own key encrypts its files; the passphrase and recovery secret only wrap that key, in the keybag. Changing either re-wraps it, and the next `cozy vault sync` replaces a copy's keybag and sends no content. The passphrase and the recovery secret each have their own slot, and neither says when it was made, so a sync overwrites a slot only when this device's own came after it: it replaced that one, or had seen it on a copy when it set its own. The copy's other slot stays as it is, and `vault status` and `vault sync` say so. A keybag names the one it replaces (`If-Match` on `PUT /v1/vaults/{vault_id}/keybag`), so when two computers sync at once the later one is refused, reads the copy again and keeps the other's change. A copy under another key (the same project encrypted on two computers) stays the first computer's, and a machine too old to compare keybags has to be updated: the sync stops there and sends no content. A replaced keybag may already have given up the key, so a leak calls for `cozy vault rotate`, which re-encrypts the content and publishes it with its keybag at the next sync. A rotation names the keybag it replaces too, and the log by its last entry (`VaultRotation::last_entry`, cl-1651). Both are compared in the transaction that writes, so it replaces nothing it hasn't read. It stops if the copy's keybag has a passphrase or recovery secret that it can't tell to be older: setting one here again lets the next sync replace it.
  - A sync counts on from the entry it stopped at in the copy's log, and first looks whether that entry is still there, by its id (`PeerSyncCursor::last_envelope`). If the machine lost the copy, or an older one was put back, it isn't, however many entries other computers have added since. The copy may also be replaced while a sync runs, so it looks again after each part of the log that it reads, where it stops with nothing kept, and after it has sent its own entry. The next sync then finds it, reads the whole log, in as large parts as an answer may have, sends what that log lacks and says so (`VaultSyncResult.replaced`, cl-1588). If it's an entry of its own that is missing, one that landed behind another it hadn't read, it sends all of the project. A rotation counts on from a place kept before entries had their id remembered, since the old keys are gone by then, and first remembers the id it finds there. The place also names the edits it stands for (`synced_heads`), and is good only for a `project.db` that has them. If one that lacks them is put back while a sync runs, that sync merges nothing into it (`vault_project_replaced`), and the next one reads the whole log and brings back what the copy has (cl-1651). Older entries, and other computers, still name files of takes that were deleted for good: neither a sync nor a clone fetches a file that only such takes had (`crdt::Document::purged_files`).
  - Two computers can each add a box with one name before they sync, and a project holds a name once. The box with the lowest id keeps it and the other is renamed (`hero_2`). What a name meant is read from the project as each computer had it, never from the copy that merges, so any computer that merges makes the same of it: the box named by each prompt, take's settings, board attachment and history entry stays that box (`crdt::Document::settle_names`, cl-1477). A name both wrote in one field is the exception: it stays with the box that keeps the name. Computers that merge the same changes at once write one change, which the document holds once.
  - Two computers can each give one box the same field, or the header the same key, before they sync. The merged order then lists it twice, so everything that reads that order (`crdt::ordered`) takes each key once, at its first place. If the values differ, all computers use the same one of them. Of a box's single value (a number or a switch), the project's warnings say which one stands and what the other was, until it's changed (`crdt::told`). Nothing is told of a text, a list or a map, as nothing done to it would end that yet (cl-1567).
  - Undo and Redo go by an entry's `uid`, which is the same on every computer and no other entry's. Two computers that edit apart give their entries the same numbers, so a number only puts them in order. After a merge the history has the edits of both, and either computer can take back any of them. A step goes by the entry's own two values and what is there now, never by the other entries (`history::Now::left`). What is still exactly as the entry left it goes back, and nothing else moves (`crdt::taken_back`): a single value, an item of a list, an entry of a map, and a text only if all of it still stands in one piece, with other words around it at most. A text with something new inside it stays, as no one can tell where the entry's words would go. A take is found by its id, as a merge can give it another number. An entry with nothing left to take back is passed over. The history's `undo` names the next one, and the page's button takes that. Asked for by its id before its turn, an entry goes back whole or is refused with the reason. Undo brings back only what the entry itself took out. If two computers replaced the same words, both did: "x" became "A" on one and "B" on the other, and once both are undone it's "xx". A deleted box stays in the document with its fields, so Undo of the deletion puts it back as the document has it now, with what another computer wrote in it before it knew, the name it gave it and the takes it added (`history::Now::as_documented`, cl-1583).
  - A merge that renames a box here, whether it parted two or brought another computer's rename, moves what this computer keeps by name in the same transaction: the takes on their way, the queue, the snapshots it reads and a chat's work (`db::walk_renamed`). A take that began under the old name lands in its own box, never in one that has the old name now. A render planned before a box it names was renamed is refused (`render_plan_changed`). `cozy vault sync` names each box whose name another box has.
  - A machine locks a project once the last computer following it there has disconnected and none of its runs is going (`SealedVaultManager::let_go`).
  - A file in an encrypted project goes only where it stays encrypted: the command line sends it to no other project that isn't encrypted, and to nothing that's kept for all projects, such as a model made from it (`Sender::independent`; links are followed, and every file of a folder is looked at). Copying it out first is the person's own step. What a run names by its content or as another run's output (`ArtifactRef`) is looked for in its own project alone. A browser doesn't say where a file that is picked or dropped comes from.
  - A project that is still open or mounted is never called locked, and an encryption that couldn't remove its original says so. On Linux what serves a view ends with its supervisor, however that ends.
  - An unlock that fails leaves the project locked (`cl-1653`): whatever fails after the mount, the view it opened goes again, and the keys with it. If a program keeps the view, or a run still writes into it, the project is `locking`: nothing more reads it, it locks as that ends, and the answer says what holds it. A project's folders keep their modes in a storage change. A read-only one is moved with the rest (`put`), writable only for that, and goes with what Cozy deletes (`delete`). A folder that can't be deleted all the same keeps nobody out: the project opens, and the answer (`unfinished`) or its status names the folder and what to do. An encrypted one is moved out beside a project that isn't encrypted, by the decryption itself or as the project is next opened. An unencrypted one, of a decryption that was undone, never leaves the project's folder, and the project doesn't count as locked while it's there. A project that was open before stays open. A lock notes itself in the project; if that can't be written, it locks all the same.
  - Encrypting, rotating and decrypting build a replacement inside the project folder, have all of it on the disk, read it back against what was copied, and record that in the receipt before switching it in; only then may the source be deleted. An encrypted one is flushed from beneath its view, once that is unmounted: `securefs` passes on no flush of a folder, and never flushes the configuration without which nothing opens. Stopped before the switch completes, encrypting and rotating put the source back; decrypting undoes itself until its copy is verified, and from then on finishes. Stopped after the switch, the cleanup finishes as Calcifer starts if no file of the replacement was written since it was read back, else when the project is next open. Once the new keys are in, the change answers with success and its new recovery secret whatever fails after it, and says what isn't finished (`VaultChanged.unfinished`). The receipt names folders inside the project, so it still describes a project folder renamed or copied meanwhile. It also lists each side's files and their hashes (a decrypted replacement's list is with it). A copy made meanwhile, another directory than the receipt records, may lack files of either side, so its change waits until someone opens or unlocks it: listing it or starting Calcifer leaves it as it is, with an open project's files where they are. Then each side's files go back together (`settle_copy`), and the side that has all of them is the project, first the one that was. Its files were listed with the project closed, so a log of a database that is as listed is an older one, unless it's empty: it moves out beside the project. In an encrypted project a log is any file that isn't listed, or was listed as empty, and moves only if all the others are as listed. A copy with a link or a special file in its storage folders is refused. The other side is deleted only once every file of this one was read back and is as listed; else it moves out beside the project, and the vault's status names it and the files the copy lacks. If neither side can open, the copy is refused as it is, with its folders named. The guards of a storage change, the index and the receipt all know a project by its folder's real path (`vault::real`), so a request that spells the path another way finds the same change going. If the folder moves while a change of it is going, a request at its new place finds that change by the folder's identity (`vault::guarded`). The path is resolved before any lock that projects share is taken: one project's stalled disk holds up no other. A project's folder that moves while it's unlocked locks it: its view is detached from where the folder is now, and requests find it there, locked. That view by its new path is no folder of its own: opening it is refused, so the id in it stays. A project an earlier build left without that record, and used since, can't be checked: its next unlock moves the source out beside it (`<name>-unencrypted-copy`, `<name>-old-keys-copy`), recorded in `.vault-kept.json` with its directory id before the move. Nothing of an encrypted project stays readable outside it (Paul, 2026-12-24; cl-1585): once the project is open, a readable copy beside it goes into it, to `kept-copies/`, where a storage change takes it along as plain files (`take_in`). All of it is in the project and on the disk before any of it goes outside, and each file goes only once the one inside reads the same. The project stays open for it past its limits. Stopped, it goes on at the next unlock. What a copying leaves in the folder while the project is open goes in as it's locked, before the keys go. With the project closed it stays where it is. A lock succeeds only if nothing of the project can be read in its folder or beside it; else it fails and names that. One that doesn't fit stays, and the vault's status says why. One that somebody has opened as a project of its own since stays too: it's a project in use, so the status names it and a lock succeeds. The vault's status and the project's warnings name each source that is still there, inside the project or beside it, and its record goes once it has. Where the project's database can't be read, they say to keep it. Deleting the project names them once more, as the record goes to the trash with it.
  - A package's source never includes a project in its folder, or a copy of one: `api::code::source_files` leaves out the whole folder, and `cozy` says so wherever the package is sent from. A package that is itself a project's folder is sent without the project's storage.
  - On a machine that isn't its own, an encrypted project's run keeps its working files (`staging`, `scratch`) and its own packages in memory (`/dev/shm`), never on the disk; its journal and results there are encrypted. All executors' logs are there too. The `TMPDIR` they share is on the disk, and no call's files go into it. About what a run's files take (its inputs, its outputs twice, its videos' frames: `api::output_capacity::files`) counts in the computer's RAM from its start until its folder is gone (`Core::files`), and its worker leaves as much again free for the next run's. If they don't fit, idle GPUs' workers let go of the models they hold in RAM, where that makes room, then the run waits. One that can never fit is refused before anything is downloaded. The machine reports the room it has for one run's files (`StatusFrame::files_memory_bytes`), and Calcifer sends such a run to none with less (`placement::Job::files_bytes`, for a render counted as it's sent, when every file it reads is there: `Walk::outgrows`). If everything that holds RAM waits for room or for a call of its own, the last one ends that gives some back, so that the others go on (`machine_memory_small` both times). A lock removes the project's working files; packages and logs, whose folders all projects share, go when the engine ends, a killed engine's at the next one's start. Other runs' files stay on the disk, each scope's in its own folder. A model file of the person's own sent with such a run is refused, as in the project's own runs here.
- **Keyless Remote GPU Hot-Swap (~15 s incremental on warm rental, zero SSH required):**
  ```sh
  # Preview Git-indexed source snapshot (paths, sizes, SHA-256) without uploading
  cozy machine update <pod> --source . --list-source

  # Compile & atomically activate Engine + Strassen (drain -> healthcheck -> rollback on failure)
  cozy machine update <pod> --source .

  # Hot-swap only Strassen worker (zero Engine restart) or only Engine
  cozy machine update <pod> --source . --strassen .
  cozy machine update <pod> --source . --engine .

  # Fast watch loop & remote cargo test/clippy on pod's warm CARGO_TARGET_DIR (zero laptop RAM)
  scripts/dev-remote.sh <pod> [--with-engine] [--watch] [--ssh]
  scripts/dev-remote.sh test <pod> -p api -p cli --lib
  ```
  [`scripts/dev-remote.sh`](../scripts/dev-remote.sh) defaults to keyless `--source` over the authenticated Engine control plane and automatically falls back to `--ssh` when Engine is down or when building `--release`. Always inspect `cozy machine show <pod> --json` (`status.engine_sha256`, `status.executor_sha256`), use `cozy run watch <id> --full` to inspect remote builds, and terminate rentals immediately after measurements (`cozy machine end <pod>`, confirming `$0.00/hr` in `cozy machine ls`).

### 9.2 Pre-`v1.0` Versioning Policy & Bidirectional N±1 Skew

While the workspace is in `0.y.z`:

- **Patch Releases (`v0.x.0` -> `v0.x.1`):** Strictly non-breaking and additive-only across all **8 locked surfaces**:
  1. CLI `--json` / NDJSON output (`crates/cli`).
  2. Calcifer HTTP / SSE API (`crates/calcifer`, `crates/api`, `web/app/src/api/calcifer.ts`).
  3. Engine OpenAPI / SSE API (`crates/engine/api/openapi.yaml`).
  4. Executor IPC protocol (`crates/executor-api`).
  5. Project storage (`crates/project-vault`, `crates/project-mount`, `project.db` / Automerge).
  6. TensorFS `.cozytensors` CBOR headers, chunk layout, and `selection.json` (`crates/cozytensors`, `crates/tensorfs`).
  7. Kernel sidecar C-ABI (`crates/strassen-kernels/csrc/include/strassen_kernels_abi.h`, runtime-guarded by `SIDECAR_ABI_VERSION` + 64-bit `SIDECAR_SCHEMA_HASH`).
  8. `crates/strassen` & `crates/strassen-model` public Rust API (`#[non_exhaustive]` on extensible configs/enums; `strassen::internal` excluded).
- **Minor Releases (`v0.x` -> `v0.(x+1)`):** May introduce breaking changes when accompanied by bumped ABI/protocol version constants and strictly forward-versioned additive `project.db` migrations.
- **Bidirectional N±1 Client ↔ Worker Skew:** Rolling upgrades between `v0.x` and `v0.(x±1)` are guaranteed by: (1) tolerant-reader JSON ignoring unknown optional fields, (2) explicit `protocol_version` handshake negotiation, (3) explicit capability advertisement (`Hello::parallel_capabilities`, lane/tool capabilities), and (4) structured HTTP `426 Upgrade Required` refusals on N±2 skew or missing required capabilities.

### 9.3 RC Cadence, Monotonic SemVer Tags & Release Promotion Playbook

**One version (`cl-1546`, Owner decision 2026-12-24: "I wouuld think that we just have one versioning for the repo, which is simpler. Whatever is conventional in rust"):** the workspace's `version` is every crate's (`version.workspace = true`) and every built-in package's. `api::RELEASE` is that version as names carry it (`_/flux.3-klein@0.30.0`, without the build's `+g<sha8>`); `api::VERSION` adds the commit. A machine always runs its own built-ins: a number in a saved project, a preset or another machine's request is accepted and not looked up, and the run says so when it isn't Cozy's. A computer asks a machine for a built-in without a number, so machines of other versions take the run (`cl-1615`; `v1::Release::of`). The run and its take name the version that ran; a machine whose built-in doesn't have the function or take a field refuses it, and the refusal names both versions. An update keeps a built-in's installation as long as its functions are unchanged, and every downloaded and converted file; plans (which checkpoint, lane and components each slot binds) and memoized results are kept per commit (uncommitted edits swapped onto a machine still get what it stored before them), so the first run after an update makes its plan again from the files held. Published `.wasm` packages, models and datasets have versions of their own. The one crate that doesn't take the workspace's is `strassen-kernels-codegen`, whose files are hashed into the kernels' address (`scripts/kernel-input-hash.sh`).

1. **Active RC Branch (`rc/X.Y.Z`):** Workspace `Cargo.toml` carries `X.Y.Z-dev`; CI RC builds stamp monotonic SemVer prereleases **`X.Y.Z-rc.<N>+g<sha8>`** matching their `vX.Y.Z-rc.<N>` tags (local untagged builds stamp `X.Y.Z-dev+g<sha8>`). Every push to `rc/X.Y.Z` runs:
   - `ci.yaml` (route contracts, safety guards, web build, workspace checks, D5 deterministic unit tests).
   - `journeys.yaml` ($0 CPU `J1`, `J2`, `J7a` + Playwright `UI-1`, `UI-2`, `UI-5`).
   - `rc-dev.yaml` -> `_build-kernels.yaml` (cache hit or build of `kernel-blobs-<hash12>`) -> `dev-build.yaml` (`rc-dev` profile, `strict-kernel-pins-linux-x86_64`) -> Sigstore-attested upload to rolling prerelease `rc-X.Y.Z` with atomic `SHA256SUMS.sigstore.jsonl` -> `SHA256SUMS` swap -> immutable monotonic SemVer tag **`vX.Y.Z-rc.<N>`**.
2. **Release Candidate Cut (`cozy-publish.yaml`):**
   - Step 0 audits [`scripts/check-upstream-kernels.sh`](../scripts/check-upstream-kernels.sh) `--strict` and [`advisories.yaml`](../.github/workflows/advisories.yaml).
   - `cozy-publish.yaml` cuts multi-OS `cargo-dist` archives embedding `strict-kernel-pins` and verified `securefs` helpers, publishing a GitHub **prerelease candidate** alongside Sigstore attestations (`cozy-attestations.yaml`).
3. **Qualification & Fail-Closed Promotion (`journeys.yaml` -> `cozy-promote.yaml`):**
   - Dispatch `journeys.yaml` with `scope=all` and `tag=vX.Y.Z` on real GPU hardware to verify the exact published candidate binary, produce canonical `receipt.json` covering all 12 journeys (`J1`–`J7b`, `UI-1`–`UI-5`), and pass `bench-judge`.
   - `cozy-promote.yaml` verifies that every required cell succeeded against the exact candidate digest (`M17`) before promoting the prerelease to `latest`.

### 9.4 Release Cut & Promotion Reference Commands

| Stage | Command / Workflow | Verified Output Artifact |
|---|---|---|
| **Step 0 — Pin & Advisory Audit** | `./scripts/check-upstream-kernels.sh --strict && ./scripts/advisories.sh` | Zero unpinned or drifted upstream kernel SHAs; zero RustSec/yanked advisories |
| **Step 1 — Kernel Blob Build** | `_build-kernels.yaml` (automatic on `rc-dev.yaml` / `cozy-publish.yaml`) | Immutable Sigstore-attested `kernel-blobs-<hash12>` + `kernel-pins.toml` |
| **Step 2 — Candidate Build** | `gh workflow run cozy-publish.yaml --ref rc/X.Y.Z -f tag=vX.Y.Z` | Multi-OS `cargo-dist` prerelease archives embedding `strict-kernel-pins` + Sigstore bundles (`cozy-attestations.yaml`) |
| **Step 3 — Real-GPU Qualification** | `gh workflow run journeys.yaml --ref rc/X.Y.Z -f scope=all -f tag=vX.Y.Z` | Canonical `receipt.json` (`J1`–`J7b`, `UI-1`–`UI-5`), screenshots, `bench-judge` PASS, verified `$0.00/hr` teardown |
| **Step 4 — Fail-Closed Promotion** | `gh workflow run cozy-promote.yaml --ref rc/X.Y.Z -f tag=vX.Y.Z -f journeys_run=<run_id>` | Strict digest-matched receipt verification (`M17`) -> prerelease promoted to `latest` |

### 9.5 Retired Legacy Documentation & Infrastructure Cross-Reference (`xs-274`)

For contributors consulting older tracker issues or commit messages, the following pre-Strassen-v1 artifacts were retired in `xs-274` (Owner Decision D5) and superseded by the living surfaces documented above:

| Retired Artifact | Living Replacement |
|---|---|
| `docs/KERNEL-ARCHITECTURE.md` | Section 3 of this document + `crates/strassen-kernels/csrc/include/strassen_kernels_abi.h` & `UPSTREAM-PINS.toml` |
| `docs/remote-development.md` | Section 9.1 of this document + `crates/cli/DEV.md` |
| `docs/VERSIONING.md` | Section 9.2 of this document |
| `docs/canvas-migration.md`, `docs/external-agent-trial.md` | PixiJS canvas live in `web/app`; agent journeys live in `crates/cozy-journeys` (`J2`) & `web/journeys` (`UI-1`–`UI-5`) |
| `e2e/`, `release-gate/`, `web/app/tests/`, 10 legacy `.github/workflows/*` | `crates/cozy-journeys` (`J1`–`J7b` and the mutation gate), `web/journeys` (`UI-1`–`UI-5`), `crates/cozy-eval`, `ci.yaml` (incl. D5 unit tests), `journeys.yaml`, `docs/benchmarks/`, `scripts/ci/errexit-lint.sh` |

### Frame references

Use `<FirstFrame:Opening>` and `<LastFrame:Closing>` for tools that declare those image slots. Hyphenated and underscored spellings remain equivalent. Preserve the spelling when a box is renamed. Binding, validation and Auto use the same slot key. The package still receives `first_frame` and `last_frame`, with the mentions removed from the prompt.

### Character references

Drop a photo card onto a Character in Wander to pin the visible take without moving or merging the card. Drop photos from disk onto the Character in either view, or choose Add photos in Focus. Repeated references to the same image are stored once.

A Character mention resolves one approved Look. The take ID, face and body sheet digests and effective description form its input signature. The raw photos, other Looks and previews do not travel with it. Repeated mentions in one prompt reuse the pair. The project binds the sheets in order, promotes any edit plate and preserves the group. The H3 catalog supplies the subject definitions and checks the same picture, video, audio and total limits as the model. A rewrite that no longer identifies the two sheets together falls back to the authored text.

### Face-only Character references

`<Face:Mara>` and `<Face:Mara.Winter>` select only the approved face sheet. The project omits the body sheet and the Look description from the request. H3 Edit keeps the source performer's hair, body, clothing, expression and performance unless the editor specifies a change. This applies only to that performer. In generation without a source the tag supplies facial identity only. A normal Character mention still supplies both sheets. Mixing scopes or Looks for one person in a shot is refused. The editor still selects the operation and adapter.

### Optional shot planning

The [shot-planner example](../examples/shot-planner/README.md) parses and locks `<Edit:VideoNode>` and `<Character>` / `<Face:Character>` mentions in code, batches brief cue extraction and timestamped multi-shot frame inspection into a single bounded `_/qwen4/ask` call (chunking automatically above 16 stills, matching `_/qwen4/ask`'s `images` limit), pulls approved Character descriptions from the project (omitting turnaround wardrobe for `Face:` swaps and never leaking unapproved draft takes), and deterministically assembles canonical MiniMax-H3 6-section prompts (with `fully_preserved` untouched bystanders, chronological `MM:SS.mmm` beats, periodic identity/wardrobe re-anchoring, and `--mode edit` / `--mode reference` support) onto a validated `video_timeline` v1 draft (omitting untouched `keep_source` intervals so zero H3 calls run on them, and holding ambiguous `review` spans as empty-prompt drafts). An opt-in `--apply <VideoNode>` writes the draft via `cozy apply` without starting any render. Per-shot suggestions, including provisional pass-throughs, always require review. The example does not add a runtime package, alter a standard H3 call, or automatically render or repair any frames.
