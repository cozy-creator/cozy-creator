# Strassen Kernel Architecture & Development Principles

> **Owner decisions (2026-12-17):**
> 1. **Single-crate consolidation (`crates/strassen-kernels/`):** Consolidate all GPU kernels into a dedicated **`crates/strassen-kernels/`** crate inside `cozy-creator` (eliminating the cross-repo split with legacy `cozy-runtime/kernels/`), organized into three explicit C++/CUDA directories — `csrc/shims/`, `csrc/adapted/`, and `csrc/custom/` — plus `csrc/metal/`.
> 2. **Upstream-first policy:** Never write a greenfield hand-written kernel or maintain a forked copy when an unmodified, SHA-pinned upstream kernel (`comfy-kitchen`, `CUTLASS`, `FlashAttention`, `cuDNN`, `cuBLASLt`) covers the operation behind a thin zero-PyTorch `extern "C"` shim.
> 3. **Mandatory RC release pin audit:** Checking every pinned upstream kernel against upstream `HEAD`/tags (`scripts/check-upstream-kernels.sh --strict`) is a mandatory Step 0 gate of every RC release.
> 4. **Custom kernel validation gate (Rule 17):** Any genuinely needed custom or adapted kernel must pass (a) numerical parity against an exact reference across edge shapes and ragged tails, (b) `nvcc --ptxas-options=-v` zero-spill register/local-memory audit across every target SM (`sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`), (c) CUDA Graph capture/replay verification, and (d) head-to-head real-GPU end-to-end benchmarking (`cozy-eval bench`) proving it beats or matches upstream/ComfyUI on every target architecture before enabling by default.
> 5. **No Python scripts in `cozy-creator`:** All tooling, builders, harnesses, and benchmarks live in Rust crates (`cozy-eval`) or POSIX shell scripts.

This is the canonical engineering reference for GPU kernel authoring, packaging, C-ABI interoperability, validation, and performance evolution across Strassen (`crates/strassen` and `crates/strassen-kernels`).

---

## 1. Principles & Owner Decisions (2026-12-17)

Strassen is Cozy's native, zero-Python, zero-PyTorch, zero-Triton inference runtime. Its kernel layer exists to deliver hardware-peak throughput on NVIDIA CUDA (`sm_80`–`sm_121`) and Apple Silicon Metal (`apple7`–`apple9+`) while maintaining a tiny, deterministic, auditable surface area.

### 1.1 Non-Negotiable Architectural Invariants

1. **Upstream-first, zero gratuitous forks.** Maintained vendor and ecosystem libraries (`cuBLASLt`, `cuDNN 9`, `NVIDIA/cutlass`, `Comfy-Org/comfy-kitchen`, `Dao-AILab/flash-attention`, `thu-ml/SageAttention`) represent thousands of engineer-hours of architecture-specific tuning. Strassen consumes them verbatim at pinned commits behind thin `extern "C"` shims whenever they cover the op.
2. **Single-repo ownership.** Splitting kernels between `cozy-creator/crates/strassen/csrc/` and legacy `cozy-runtime/kernels/csrc/` creates dual build systems, stale pins, MSVC/Linux divergence, and duplicate shims (`strassen_cozy_shim.cu`). All kernels consolidate into `crates/strassen-kernels/` inside `cozy-creator`.
3. **Per-SM C-ABI sidecars — never `include_bytes!`.** Precompiled per-SM shared libraries (`libstrassen_kernels_sm{80,86,89,90,100,103,120,121}.so` on Linux, `strassen_kernels_sm{86,89,120}.dll` on Windows; target ~40–60 MiB per user GPU, ~150–250 MiB across all targets) are loaded dynamically via `libloading` and runtime-verified via `cozy_kernels_abi_version()`. Only pure-device elementwise `.fatbin`/`.metallib` modules may use `cuModuleLoad`/Metal library loading.
4. **Zero raw GPU allocations & 100% CUDA Graph capturability.** Every scratch buffer and workspace is owned by `varena` (`StepCtx` / `ScratchArena`) and passed explicitly by pointer + byte length. Calling `cudaMalloc`, `cudaMallocAsync`, `cudaFree`, or `cuMemAlloc` inside kernel code is forbidden and blocked in CI by `scripts/ci/check-no-raw-cuda-alloc.sh`.
5. **Exact IEEE-754 precision discipline.** Never pass blanket `--use_fast_math` to normalization, online-softmax attention, Sol block-sparse routing (`mu + tau * sigma`), rectified-flow Euler, or strict-FP32 audio vocoder translation units. Fast-math intrinsics (`__expf`, `__frsqrt_rn`) are permitted only explicitly per call site after numerical parity verification.
6. **Zero Python in `cozy-creator`.** Sidecar builds, spill checks, pin audits, and GPU benchmarks are written strictly in Rust (`crates/cozy-eval`, `crates/strassen-kernels`) or POSIX shell (`scripts/*.sh`, plus `build_sidecar.ps1` for Windows MSVC).
7. **Data-driven hardware dispatch.** Every SM capability flag, quantization strategy, and fallback threshold lives in one declarative table (`ARCH_SPECS` in `catalog.rs`), backed by real-GPU `cozy-eval bench` measurements rather than hand-waved heuristics.

### 1.2 Kernel Placement Decision Tree

Before writing a single line of CUDA or Metal, classify the operation using this strict priority order:

| Priority | Condition | Destination | Required Artifacts |
| --- | --- | --- | --- |
| **1** | Runtime-loaded vendor library (`cuBLASLt`, `cuDNN 9`) covers the op at peak speed | `csrc/shims/` (e.g., `strassen_cudnn.cu`) | Zero compile-time vendor header dep (`dlopen`/`LoadLibraryA`), explicit `*_workspace_bytes` + `*_prepare`, zero internal `cudaMalloc` |
| **2** | Unmodified, SHA-pinned upstream source (`CUTLASS 4.x`, `comfy-kitchen`, `FlashAttention`, `SageAttention`) covers the op | `csrc/shims/` | Pin entry in `UPSTREAM-PINS.toml`, thin zero-PyTorch `extern "C"` launcher, SHA-256 verification |
| **3** | Upstream kernel needs a minimal Cozy-specific delta (e.g., ConvRot epilogue, SVDQ low-rank add, MSVC TMA carrier) | `csrc/adapted/<name>/` | Mandatory `UPSTREAM.md` (repo, commit, base SHA-256, license, exact delta) + full Rule 17 validation gate |
| **4** | Genuinely Cozy-unique fusion or format with no upstream equivalent (e.g., Sol block-sparse attention, W4A8 ConvRot, fused DiT prologues, strict-FP32 audio vocoder) | `csrc/custom/` | Full Rule 17 validation gate: parity + zero-spill audit + CUDA Graph + `cozy-eval bench` across target GPUs |

---

## 2. Modern Kernel Authoring Stack (2026)

Strassen chooses the minimal, highest-leverage native toolchain for each hardware class and workload regime.

### 2.1 Approved Authoring Stack

| Workload Class | Approved Stack | Rationale |
| --- | --- | --- |
| **Compute-bound NVIDIA Tensor Core ops** (GEMM, Grouped GEMM, Implicit-GEMM Conv, Quantized/Sparse Attention) | **CUTLASS 4.x / CuTe C++20 + `nvcc`** (CUDA 13.x), plus runtime-loaded **cuDNN 9** & **cuBLASLt** | CuTe layouts, TMA descriptors, Hopper `wgmma`, Blackwell `tcgen05` UMMA/TMEM, `sm_120a` block-scaled FP4 (`mxf4nvf4`), persistent schedulers, and Epilogue Visitor Trees (EVT) compose cleanly in standard C++20 with zero Python and first-class NVIDIA support across `sm_80`–`sm_121`. |
| **Bandwidth-bound & elementwise/fusion ops** (RMSNorm, LayerNorm, AdaLN, RoPE, quantizers, Sol routing, MoE route/permute, VAE/Audio ops) | **Vectorized CUDA C++17/20** (`nvcc`, **no** blanket `--use_fast_math`) | Explicit 128-bit `uint4` coalesced loads/stores, warp-shuffle (`__shfl_xor_sync`) reductions, `__launch_bounds__` occupancy control, and deterministic FP32 accumulation give predictable zero-spill SASS and exact numerical parity. Parity-checked intrinsics are opted in per expression, never per TU. |
| **Apple Silicon (`M1`–`M4+`)** | **Metal Shading Language (MSL 3.1+)** (`xcrun metal` / `metallib`) | Compiles `csrc/metal/strassen_kernels.metal` into a single universal `strassen_kernels_apple.metallib` carrying `apple7`/`apple8` (`simdgroup_float8x8` + bit-exact RNE BF16) and `apple9+` native `bfloat` slices with strict FP32 accumulation. |
| **Third-party / sandboxed custom kernels** | Data-only **`.fatbin` / `.cubin` / PTX / `.metallib`** via `strassen::custom_kernel` | Validated header-checked device binaries launched through `CustomKernelModule` with bounds-checked `Tensor` handles (`#![forbid(unsafe_code)]`) — never arbitrary host `.so`/`.dll` loading. |

### 2.2 Explicitly Rejected Stacks for Shipping Strassen Runtimes

Do **not** introduce any of the following into `crates/strassen-kernels` or `crates/strassen`:

- **Triton:** Requires a Python runtime and LLVM JIT stack for compilation/dispatch, introduces cold-start JIT latency, frequently spills registers unpredictably across SM generations (`sm_86` vs `sm_89` vs `sm_120`), has brittle CUDA Graph capture semantics, and fundamentally breaks Strassen's zero-Python single-binary sidecar model.
- **CuTeDSL-Python:** Useful for offline research prototyping outside the repo, but depends on Python/MLIR tooling incompatible with Rule 18 (no Python scripts in `cozy-creator`) and zero-Python shipping builds. Any schedule or tile layout validated in CuTeDSL externally must be lowered to native CuTe C++20 / CUTLASS 4.x before merging into `crates/strassen-kernels/`.
- **Raw hand-indexed PTX** *(for new compute-bound kernels)*: Hand-writing large PTX kernels does not scale across Hopper `wgmma`, Blackwell `tcgen05` TMEM, and consumer Blackwell `sm_120a` block-scaled MMA, and fights `ptxas` register scheduling. Inline PTX is restricted to minimal single-instruction wrappers (`mma.sync`, `ldmatrix`, `cp.async`, `fence.proxy.tensormap`) embedded inside structured C++/CuTe tiles.
- **CUDA-Rust (`rust-gpu` / `rustc_codegen_nvvm`):** Lacks mature support for CUTLASS/CuTe, TMA, `wgmma`, `tcgen05`, and block-scaled FP4 intrinsics, forces fragile nightly Rust compiler pins, and cannot include upstream NVIDIA/ComfyUI C++ headers. Rust owns host orchestration, type-safe layouts, `varena` memory safety, and FFI validation; CUDA C++20/MSL owns GPU device code.

---

## 3. Single-Crate Layout (`crates/strassen-kernels/`)

All GPU kernel sources, upstream pin metadata, sidecar build scripts, and C-ABI Rust bindings consolidate out of `crates/strassen/csrc/`, `crates/strassen/src/kernels/`, and legacy `cozy-runtime/kernels/csrc/` into one workspace crate: **`crates/strassen-kernels/`**.

### 3.1 Target Directory Layout

```text
crates/strassen-kernels/
├── Cargo.toml                         # Standalone FFI + ABI crate (unsafe isolated here; `crates/strassen` stays `#![forbid(unsafe_code)]`)
├── UPSTREAM-PINS.toml                 # Single source of truth for all pinned upstream repos, tags, SHAs, and archive SHA-256 digests
├── LICENSE                            # Dual Apache-2.0 / MIT + upstream attribution
├── NOTICE                             # Consolidated upstream notices (NVIDIA CUTLASS, Comfy-Org, FlashAttention, SageAttention, Nunchaku, SGLang, vLLM)
├── csrc/
│   ├── include/
│   │   ├── strassen_export.h          # STRASSEN_EXPORT macro, ABI version constant, common status/stride types
│   │   └── strassen_attn.h            # Unified StrassenAttnDesc C-ABI descriptor
│   ├── shims/                         # Unmodified SHA-pinned upstream kernels behind thin zero-PyTorch `extern "C"` wrappers
│   │   ├── cudnn_shim.cu              # Runtime dlopen/LoadLibraryA cuDNN 9 Flash SDPA + NHWC Conv2d + NDHWC Conv3d
│   │   ├── cutlass_gemm_shim.cu       # Standard CUTLASS 4.x INT8/FP8/NVFP4 TMA GEMM & Grouped GEMM shims
│   │   ├── comfy_kitchen_conv3d.cu    # Thin C-ABI shim for unmodified comfy-kitchen `group_norm_pad3d.cu` + `cutlass_conv3d_fp16.cu`
│   │   ├── comfy_kitchen_attn4.cu     # Thin C-ABI shim for unmodified comfy-kitchen `qk_int_sv_i8_cuda.cuh` (`kInt4`) + `quant_v_int8.cu`
│   │   ├── comfy_kitchen_rms_rope.cu  # Thin C-ABI shim for unmodified comfy-kitchen RMSNorm + split-half RoPE (replaces vendored fork)
│   │   ├── fa3_sm90_shim.cu           # Thin C-ABI shim for unmodified FlashAttention-3 Hopper forward (`sm_90a`, Linux)
│   │   └── sage3_sm120_shim.cu        # Thin C-ABI shim for unmodified SageAttention3 Blackwell FP4 forward + quantizers (`sm_120a`/`sm_121a`)
│   ├── adapted/                       # Upstream-derived kernels with documented Cozy deltas (EVERY subdir MUST have `UPSTREAM.md`)
│   │   ├── int8_convrot/
│   │   │   ├── UPSTREAM.md            # Mandatory provenance: SGLang `convrot_int8`, comfy-kitchen `cutlass_gemm_int8.cu`, vLLM tiles
│   │   │   ├── int8.h                 # `cozy_int8::Prologue` & launcher declarations
│   │   │   ├── rotate.cu              # Hadamard-256 INT8/FP8 quant + fused Prologue + skinny-M GEMV
│   │   │   ├── gemm_sm80.cu           # CUTLASS `mma.sync` INT8 GEMM (`sm_80`/`86`/`89`/`120`/`121`)
│   │   │   ├── gemm_tma.cu            # CUTLASS TMA INT8 GEMM (`sm_90a` WGMMA, `sm_100a` tcgen05)
│   │   │   ├── gemm_fp8.cu            # CUTLASS TMA FP8 rowwise GEMM + EVT epilogue (`sm_90a`/`100a`/`103a`/`120a`/`121a`)
│   │   │   ├── gemm_tma.cuh
│   │   │   └── win_tma_carrier.cu     # MSVC C2719-safe 128B-aligned `.global` ring staging + tensormap proxy fences
│   │   ├── svdq/
│   │   │   ├── UPSTREAM.md            # Mandatory provenance: Nunchaku `gemm_w4a4.cuh` (`302e0e9`) + Cozy changes
│   │   │   ├── svdq.h
│   │   │   └── svdq.cu                # `svdq.nvfp4` quantize + block-scaled FP4 MMA (`sm_120a`/`sm_121a`)
│   │   └── attn4_quant/
│   │       ├── UPSTREAM.md            # Mandatory provenance: comfy-kitchen `DataType::kInt4` layout contract
│   │       ├── attn4.h
│   │       └── quant.cu               # Hadamard-rotated symmetric INT4 Q/K quantizer (`sm_80`/`86`/`89`)
│   ├── custom/                        # Genuinely Cozy-unique kernels (strictly gated by Rule 17)
│   │   ├── attn/
│   │   │   ├── common.cuh
│   │   │   ├── quant_prep.cu          # Deterministic int64 K-mean, INT8/FP8 Q/K/V quant + Sol block pooling
│   │   │   ├── sol_route.cu           # Single-pass cached-score 8-warp Sol exact FP32 routing
│   │   │   ├── sol_approx_merge_tc.cu # BF16 Tensor Core 128x128 Sol approx-block & prefix-keys LSE merge
│   │   │   ├── attn_int8_sm80.cu      # Class-A INT8 QK^T + INT8 PV dense & Sol sparse attention
│   │   │   ├── attention_int8_fp8_wgmma.cu # Class-B Hopper WGMMA `Int8Fp8Wgmma` & `BlockSparseInt8Fp8Wgmma`
│   │   │   └── attention_fp8_tcgen05.cu    # Class-C Blackwell `tcgen05` `Fp8Tcgen05` & `BlockSparseFp8Tcgen05` (zero INT8 MMA)
│   │   ├── w4a8.cu                    # Group-16 W4A8 ConvRot-256 `mma.sync` GEMM + `w4a8_unpack`
│   │   ├── conv8.cu                   # NDHWC INT8 ConvRot 3D convolution + fused quantizer (`conv8.cuh`)
│   │   ├── conv8.cuh
│   │   ├── strassen_nvfp4.cu          # Plain block-scaled NVFP4 GEMM/GEMV (upgrading to hardware Blackwell FP4 MMA)
│   │   ├── strassen_moe.cu            # GPU-native MoE top-K route, atomic-free permute & grouped GEMM
│   │   ├── strassen_elementwise.cu    # Exact IEEE-754 BF16 norms, AdaLN, RoPE, activations, Euler & ABI probe
│   │   ├── strassen_conv_vae.cu       # BF16 Conv2d, GroupNorm+SiLU, GEGLU, VAE SDPA, FLUX.2 unpatchify
│   │   ├── strassen_vae_3d.cu         # 4-for-1 MiniMax-H3 3D Video / 2D ViT VAE ops
│   │   └── strassen_audio_f32.cu      # Strict-FP32 Audio VAE / BigVGAN / DAC vocoder kernels
│   └── metal/
│       └── strassen_kernels.metal     # MSL 3.1 compute kernels (`apple7`/`apple8`/`apple9+`)
├── scripts/
│   ├── build_sidecar.sh               # Per-SM Linux sidecar builder + `--ptxas-options=-v` zero-spill check
│   ├── build_sidecar.ps1              # Per-SM Windows MSVC sidecar builder
│   └── build_metallib.sh              # Apple Silicon universal `.metallib` builder
└── src/
    ├── lib.rs                         # Crate exports, ABI version guard, telemetry hook integration
    ├── abi.rs                         # `#[repr(C)]` descriptors, function pointer types, `libloading` sidecar loader
    ├── catalog.rs                     # `SmArch`, `ARCH_SPECS` declarative capability/dispatch table, search paths
    └── plan_cache.rs                  # `BoundedLruPlanCache` for cuDNN/execution plan caching
```

#### Mandatory `UPSTREAM.md` Contract for `csrc/adapted/`

Every subdirectory under `csrc/adapted/` **must** include an `UPSTREAM.md` (following the provenance standard established in legacy `cozy-runtime/kernels/csrc/conv/UPSTREAM.md` and `norm/UPSTREAM.md`) containing:
1. Upstream repository URL, tag, exact commit SHA, and license (`LICENSE` / `NOTICE` reflected in crate root).
2. Exact SHA-256 digest of every unmodified base file from upstream.
3. Concise bullet list of every Cozy delta and **why** an unmodified `csrc/shims/` wrapper could not achieve it.
4. Target SM list and known platform constraints (e.g., `sm_103` lacks INT8 MMA; Win64 MSVC TMA staging).

### 3.2 Complete Migration Table of All Current `.cu` Files

As of 2026-12-17, Strassen spans **27 `.cu` translation units** across the two repositories (**25 core kernel units** plus 2 bridge/platform wrappers: `strassen_cozy_shim.cu` and `strassen_win_gemm_fp8.cu`), alongside 1 Apple Metal file (`crates/strassen/csrc/metal/strassen_kernels.metal`). Every single file is accounted for below:

#### A. Retire → Upstream Shim (`csrc/shims/`)

| # | Current Path | Lines | Current Role | Migration Action | Target Path |
| --- | --- | ---: | --- | --- | --- |
| 1 | `crates/strassen/csrc/strassen_cudnn.cu` | 3,421 | Runtime `dlopen`/`LoadLibraryA` cuDNN 9 Flash SDPA, NHWC Conv2d, NDHWC Conv3d | Move as pure vendor shim; keep zero compile-time cuDNN header dep & zero internal `cudaMalloc` | `csrc/shims/cudnn_shim.cu` |
| 2 | `crates/strassen/csrc/strassen_cozy_shim.cu` | 442 | Cross-repo `extern "C"` glue bridging legacy `cozy-runtime/kernels/csrc/` into Strassen | **Retire** once `cozy-runtime/kernels/csrc/` moves into `crates/strassen-kernels/`; export `STRASSEN_EXPORT` C-ABI directly from each `shims/`/`adapted/`/`custom/` TU | *(retired)* |
| 3 | `cozy-runtime/kernels/csrc/norm/rms_rope.cu` | 384 | Vendored verbatim copy of `comfy-kitchen` `v0.2.31` RMSNorm + split-half RoPE | **Retire forked copy** → compile unmodified pinned `comfy-kitchen` source via thin shim (and supersede hot paths with fused QKV+QK-RMSNorm+RoPE in §6a) | `csrc/shims/comfy_kitchen_rms_rope.cu` |
| 4 | `cozy-runtime/kernels/csrc/attn4/fwd.cu` | 88 | Thin launcher instantiating unmodified `comfy-kitchen` `qk_int_sv_i8_cuda.cuh` at `DataType::kInt4` (`sm_80`/`86`/`89`) | Move directly to `csrc/shims/` against pinned `comfy-kitchen` (`UPSTREAM-PINS.toml`) | `csrc/shims/comfy_kitchen_attn4.cu` |
| 5 | `cozy-runtime/kernels/csrc/sage3/fwd.cu` | 120 | Thin launcher wrapping unmodified `thu-ml/SageAttention` (`d1a57a5`) Blackwell FP4 forward (`sm_120a`/`121a`) | Move to `csrc/shims/` with zero-PyTorch `extern "C"` C-ABI; wire into `build_sidecar.sh` for `sm_120`/`121` | `csrc/shims/sage3_sm120_shim.cu` |
| 6 | `cozy-runtime/kernels/csrc/sage3/quant.cu` | 66 | Thin launcher wrapping `thu-ml/SageAttention` (`d1a57a5`) 4D FP4 quantizers (`int64_t` stride fix for >2³¹ elements) | Merge into `csrc/shims/sage3_sm120_shim.cu` (upstream the `int64_t` stride fix; verify cut SHA-256 in pin audit) | `csrc/shims/sage3_sm120_shim.cu` |

#### B. Keep in `csrc/adapted/` (Mandatory `UPSTREAM.md` + Rule 17 Gate)

| # | Current Path | Lines | Current Role | Upstream Provenance & Cozy Delta | Target Path |
| --- | --- | ---: | --- | --- | --- |
| 7 | `cozy-runtime/kernels/csrc/gemm/rotate.cu` | 470 | Hadamard-256 INT8 ConvRot quant, FP8 rowwise quant, fused `Prologue`, skinny-M INT8 GEMV | SGLang `convrot_int8` register layout + Cozy `Prologue` (RMSNorm/LayerNorm/AdaLN/SiLU/SwiGLU/SiTU/GELU) & GEMV | `csrc/adapted/int8_convrot/rotate.cu` |
| 8 | `cozy-runtime/kernels/csrc/gemm/gemm_sm80.cu` | 312 | CUTLASS 2.x `mma.sync` INT8 GEMM with EVT dequant epilogue (`sm_80`/`86`/`89`/`120`/`121`) | `comfy-kitchen` `cutlass_gemm_int8.cu` (`v0.2.37`) + vLLM `sm_89` 64×64 tile; retire if upstream CUTLASS 4.x shim reaches parity | `csrc/adapted/int8_convrot/gemm_sm80.cu` |
| 9 | `cozy-runtime/kernels/csrc/gemm/gemm_tma.cu` | 53 | CUTLASS 3.x TMA INT8 GEMM (`sm_90a` WGMMA, `sm_100a` `tcgen05`) | vLLM `scaled_mm_sm90_int8_dispatch.cuh` + SGLang `convrot_int8` + Cozy B200 2-SM tile tuning | `csrc/adapted/int8_convrot/gemm_tma.cu` |
| 10 | `cozy-runtime/kernels/csrc/gemm/gemm_fp8.cu` | 71 | CUTLASS 3.x TMA FP8 E4M3 rowwise GEMM (`sm_90a`/`100a`/`103a`/`120a`/`121a`) | CUTLASS 3.x/4.x TMA collective + Cozy tile table; extend with residual+gate EVT epilogue (§6c) | `csrc/adapted/int8_convrot/gemm_fp8.cu` |
| 11 | `crates/strassen/csrc/strassen_win_gemm_fp8.cu` | 343 | Windows MSVC C2719-safe CUTLASS TMA FP8 GEMM carrier (`.global` 128B ring + tensormap proxy fences) | Win64 MSVC ABI workaround for 128B-aligned `CUtensorMap` by-value kernel params; generalize for all TMA GEMMs on Win64 | `csrc/adapted/int8_convrot/win_tma_carrier.cu` |
| 12 | `cozy-runtime/kernels/csrc/gemm/svdq.cu` | 546 | `svdq.nvfp4` quantize + fused low-rank block-scaled FP4 `mma.sync.kind::mxf4nvf4` GEMM (`sm_120a`/`121a`) | Nunchaku `gemm_w4a4.cuh` (`302e0e9`) + Cozy deterministic `la` accumulation & layout contract | `csrc/adapted/svdq/svdq.cu` |
| 13 | `cozy-runtime/kernels/csrc/attn4/quant.cu` | 207 | Hadamard-rotated symmetric INT4 `[-7, 7]` Q/K quantizer matching `comfy-kitchen` `kInt4` thread scales (`sm_80`/`86`/`89`) | Paired with `comfy-kitchen` `qk_int_sv_i8_cuda.cuh` (`kInt4` fragment/scale layout) | `csrc/adapted/attn4_quant/quant.cu` |

#### C. Upgrade to Hardware MMA / CUTLASS 4.x

| # | Current Path | Lines | Current Implementation | Planned Upgrade | Target Path |
| --- | --- | ---: | --- | --- | --- |
| 14 | `crates/strassen/csrc/strassen_nvfp4.cu` | 446 | Software E2M1 + E4M3 dequant into BF16/FP16 smem + SM80 `mma.m16n8k16` (+ skinny-M `M <= 8` GEMV) | Keep SM80 software-dequant + GEMV for `FusedDequantBf16`; add native Blackwell hardware block-scaled FP4 MMA (`tcgen05` on `sm_100a`/`103a`, `mma.sync.kind::mxf4nvf4` on `sm_120a`/`121a`, plus cuBLASLt NVFP4 shim where faster) — see §6f | `csrc/custom/strassen_nvfp4.cu` + `csrc/shims/cutlass_gemm_shim.cu` |
| 15 | `crates/strassen/csrc/strassen_moe.cu` | 582 | GPU-native top-K routing + atomic-free permute + hand-written SM80 BF16 `mma.m16n8k16` Grouped GEMM | Keep route & permute in `csrc/custom/`; upgrade Grouped GEMM compute core to **CUTLASS 4.x Persistent Grouped GEMM + fused SwiGLU EVT** (`sm_90a`/`100a`/`103a`/`120a`, BF16/FP8/NVFP4) — see §6d | `csrc/custom/strassen_moe.cu` + `csrc/shims/cutlass_gemm_shim.cu` |

#### D. Keep & Audit in `csrc/custom/` (Full Rule 17 Gate)

| # | Current Path | Lines | Current Role | Why Custom & Audit Focus | Target Path |
| --- | --- | ---: | --- | --- | --- |
| 16 | `crates/strassen/csrc/attn/quant_prep.cu` | 1,016 | Deterministic int64 K-mean (`SUM_ONE = 2^20`), 1-pass INT8 Q/K + Sol pooling, pre-transposed INT8 V, chunked FP8 Hadamard-128 quant | Cozy attention quant & Sol pooling pipeline; zero-spill audit + fuse into QKV+Norm+RoPE (§6a) | `csrc/custom/attn/quant_prep.cu` |
| 17 | `crates/strassen/csrc/attn/sol_route.cu` | 504 | Single-pass cached-score 8-warp Sol exact FP32 threshold (`mu + tau * sigma`) + deterministic sorted compaction | Cozy-unique Sol block-sparse router; strict IEEE-754 (no `--use_fast_math`), zero-spill audit | `csrc/custom/attn/sol_route.cu` |
| 18 | `crates/strassen/csrc/attn/sol_approx_merge_tc.cu` | 1,096 | SM80+ BF16 Tensor Core `128x128` Sol approx-block & prefix-keys LSE merge (zero INT8 MMA; B300-safe) | Cozy-unique Sol approximate branch; zero-spill & ragged-tail parity audit | `csrc/custom/attn/sol_approx_merge_tc.cu` |
| 19 | `crates/strassen/csrc/attn/attn_int8_sm80.cu` | 1,179 | Class-A (`sm_80`/`86`/`89`/`120`/`121`) INT8 QK^T + INT8 PV dense & Sol sparse attention + unified `strassen_attn_fwd` dispatcher | Cozy-unique Sol + full-rate INT8 PV on GeForce; zero-spill audit across `sm_86`/`89`/`120` | `csrc/custom/attn/attn_int8_sm80.cu` |
| 20 | `crates/strassen-kernels/csrc/custom/attention_int8_fp8_wgmma.cu` | 799 | Class-B (`sm_90a`) Hopper WGMMA INT8 QK^T + FP8 PV (`Int8Fp8Wgmma` & `BlockSparseInt8Fp8Wgmma`) | Cozy-unique Hopper block-sparse attention; zero-spill & `cozy-eval bench` vs cuDNN 9 on H100 | `csrc/custom/attention_int8_fp8_wgmma.cu` |
| 21 | `crates/strassen-kernels/csrc/custom/attention_fp8_tcgen05.cu` | 675 | Class-C (`sm_100a`/`103a`) Blackwell `tcgen05` FP8 dense & `BlockSparseFp8Tcgen05` (zero INT8 MMA) | Cozy-unique Blackwell block-sparse attention; zero-spill & `cozy-eval bench` vs cuDNN 9 on B200 | `csrc/custom/attention_fp8_tcgen05.cu` |
| 22 | `cozy-runtime/kernels/csrc/gemm/w4a8.cu` | 315 | Group-16 W4A8 ConvRot-256 `mma.sync` GEMM + `w4a8_unpack` (`sm_80..121` excl. `sm_103`) | Cozy-specific `w4a8.convrot` format (`cozytensors` spec §6); zero-spill & unpack threshold audit | `csrc/custom/w4a8.cu` |
| 23 | `cozy-runtime/kernels/csrc/conv/conv8.cu` | 67 (+ `.cuh`) | NDHWC INT8 ConvRot 3D convolution + fused GroupNorm+SiLU+Hadamard-256 quantizer | Cozy-specific quantized video VAE conv; remove blanket `--use_fast_math`, keep only where `ARCH_SPECS.conv8_tile_config` beats cuDNN 9 | `csrc/custom/conv8.cu` |
| 24 | `crates/strassen/csrc/strassen_elementwise.cu` | 2,896 | Exact IEEE-754 BF16 norms, AdaLN, 4D RoPE, SwiGLU/GeGLU/SiTU, Euler step, MoE combine, fallback FA2 SDPA, `cozy_kernels_abi_version()` | Core zero-dependency elementwise suite; split oversized TU into focused files over time, zero-spill audit | `csrc/custom/strassen_elementwise.cu` |
| 25 | `crates/strassen/csrc/strassen_conv_vae.cu` | 2,811 | BF16 strip-tiled im2col Conv2d, GroupNorm+SiLU, GEGLU, Upsample2x, VAE `head_dim<=512` SDPA, FLUX.2 unpatchify | Core 2D VAE / SDXL / FLUX.2 ops; keep cuDNN 9 NHWC as primary Conv2d path, audit fallback tiles | `csrc/custom/strassen_conv_vae.cu` |
| 26 | `crates/strassen/csrc/strassen_vae_3d.cu` | 1,181 | MiniMax-H3 3D Video / 2D ViT VAE ops (causal reflect 3D pad, FP32 RMSNorm, LayerScale, partial ViT RoPE, dense Conv3d fallback) | Model-specific 3D/ViT VAE primitives; prefer cuDNN 9 NDHWC / `comfy-kitchen` `cutlass_conv3d_fp16` shim for hot Conv3d | `csrc/custom/strassen_vae_3d.cu` |
| 27 | `crates/strassen/csrc/strassen_audio_f32.cu` | 1,226 | Strict-FP32 Audio VAE / BigVGAN / DAC vocoder (Snake1d, SnakeBeta, asymmetric-pad Conv1d, atomic-free ConvTranspose1d, Kaiser-sinc) | Exact FP32 required (BF16 causes ~20 dB audio distortion); zero-spill & audio SNR parity audit | `csrc/custom/strassen_audio_f32.cu` |

*(Apple Silicon: `crates/strassen/csrc/metal/strassen_kernels.metal` — 1,238 lines — moves verbatim to `crates/strassen-kernels/csrc/metal/strassen_kernels.metal`, built by `crates/strassen-kernels/scripts/build_metallib.sh`.)*

---

## 4. The Strassen Native Kernel C-ABI Contract

Every function exported by a Strassen per-SM sidecar (`libstrassen_kernels_sm{arch}.so` / `strassen_kernels_sm{arch}.dll`) must obey this contract without exception.

### 4.1 Symbol Export, Versioning & Return Codes

- **Visibility:** Export solely through `STRASSEN_EXPORT` inside `extern "C"` (`__declspec(dllexport)` on Windows, `__attribute__((visibility("default")))` on Unix). All internal helpers and C++ templates stay in anonymous namespaces or hidden visibility (`-fvisibility=hidden`).
- **Naming:** All new symbols use `strassen_<domain>_<op>[_<dtype>][_<variant>]` (legacy `cozy_*` aliases remain frozen within `0.x.*` per `docs/VERSIONING.md`).
- **Return type:** Every launcher and workspace query returns `int` (`cudaError_t` / `CuResult`, where `0 == CUDA_SUCCESS`, negative/non-zero codes signal unsupported shape or CUDA error — never `abort()`, never throw a C++ exception across `extern "C"`).
- **ABI version guard:** Every sidecar exports:
  ```c
  STRASSEN_EXPORT uint32_t cozy_kernels_abi_version(void);
  ```
  On load, `probe_sidecar_abi_version()` (`crates/strassen/src/kernels/abi.rs`, moving to `crates/strassen-kernels/src/abi.rs`) verifies the returned value equals `SIDECAR_ABI_VERSION` (currently `1`) and fails loudly on mismatch. Any breaking change to an exported signature or `#[repr(C)]` struct layout requires bumping `SIDECAR_ABI_VERSION` on a minor release (`docs/VERSIONING.md`).

### 4.2 Pointer, Stride, Workspace & Stream Conventions

All new C-ABI entrypoints follow this canonical shape (either flat parameters for simple elementwise ops or a `#[repr(C)]` versioned descriptor like `StrassenAttnDesc` for complex ops):

```c
// 1. Deterministic, allocation-free scratch sizing (host-only, zero GPU sync, safe outside or before capture)
STRASSEN_EXPORT int strassen_<op>_workspace_bytes(
    const Strassen<Op>Desc* desc,  // raw shapes, modes, dtype flags (pointers may be NULL)
    int sm_arch,                   // e.g. 86, 89, 90, 100, 120
    size_t* out_bytes              // required 256B-aligned workspace bytes (0 if none)
);

// 2. Async GPU execution (100% CUDA Graph capturable)
STRASSEN_EXPORT int strassen_<op>_fwd(
    const Strassen<Op>Desc* desc,  // raw device pointers + explicit int64_t strides
    void* workspace_ptr,           // caller-owned varena / ScratchArena pointer (256B aligned)
    size_t workspace_bytes,        // verified >= *out_bytes
    cudaStream_t stream            // explicit compute stream (never default stream 0)
);
```

Mandatory rules on every parameter:
1. **Raw pointers + explicit `int64_t` strides:** Never pass PyTorch `Tensor`, `at::Tensor`, `std::vector`, or `std::string`. All tensor strides and linear element offsets use **signed 64-bit integers (`int64_t`)** — 32-bit `int` index arithmetic silently wraps past $2^{31}$ elements and causes GPU illegal memory access (`Xid 31`, as observed in upstream SageAttention3 at 320k tokens × 56 heads).
2. **Caller-supplied `varena` scratch (`workspace_ptr`, `workspace_bytes`):** Kernels needing temporary buffers (quantized Q/K/V staging, Sol routing bitmasks, CUTLASS split-K/TMA scratch, cuDNN workspaces, NHWC/NDHWC transpose buffers) **must** expose a `*_workspace_bytes(...)` query and consume caller-provided `varena`-backed memory. If `workspace_bytes < required`, return `cudaErrorInvalidValue` immediately without touching GPU memory.
3. **Zero `cudaMalloc` / `cudaFree`:** No `cudaMalloc`, `cudaMallocAsync`, `cudaFree`, `cuMemAlloc`, or hidden static device caches inside kernel libraries. (Checked in CI by `scripts/ci/check-no-raw-cuda-alloc.sh`.)
4. **Zero host synchronization:** Never call `cudaDeviceSynchronize()`, `cudaStreamSynchronize()`, `cudaEventSynchronize()`, or synchronous `cudaMemcpy()` inside a launcher. Host-side plan compilation (e.g., cuDNN 9 Graph execution plans via `strassen_cudnn_sdpa_prepare` / `strassen_cudnn_conv2d_prepare`) runs strictly outside capture and caches in `BoundedLruPlanCache`.
5. **100% CUDA Graph capturable by construction:**
   - All kernel arguments are passed by value (or staged via a graph-safe value-copy carrier like `MsvcSafeParams<Kernel>` + `fence.proxy.tensormap::generic.{release,acquire}.gpu` on Win64).
   - No pointers to host stack memory are dereferenced asynchronously.
   - Deterministic workspace layout guarantees identical virtual addresses across `StepGraph` warmup, capture, and replay.
   - Zero-size inputs (`m == 0 || n == 0 || k == 0`) return `cudaSuccess` immediately with no invalid zero-grid launch.

### 4.3 Mandatory Telemetry Registration (`strassen::v1::telemetry`)

No GPU kernel may execute as a silent black box. Every Rust wrapper in `crates/strassen-kernels` that invokes a C-ABI sidecar symbol, cuBLASLt GEMM, cuDNN 9 plan, or Metal pipeline automatically emits a lightweight dispatch record into **`strassen::v1::telemetry`** (extending `StepTelemetry` in `crates/strassen/src/v1/ctx.rs` into a dedicated `strassen::v1::telemetry` module):

- **What is recorded per dispatch:** canonical kernel symbol/ID, selected backend strategy (e.g., `Int8GemmStrategy::TmaTcgen05`, `Fp8GemmStrategy::CublasLtOnly`, `StrassenAttnDesc::MODE_SOL_FP8`, or fallback path), `SmArch`, logical tensor shape, `workspace_bytes` consumed, and execution phase (`Eager`, `GraphCapture`, `GraphReplay`).
- **Zero hot-path overhead:** During steady-state `StepGraph` replay, dispatch metadata is recorded once at capture time and re-emitted per replay via the graph's static kernel manifest — zero per-kernel host locks or atomics inside captured graphs.
- **Why it is mandatory:** Silent fallback to a slow BF16/scalar path (e.g., missing `libcudnn.so.9`, shape rejected by cuDNN, or missing `sm_120` NVFP4 symbol) is immediately visible in `StepTelemetry::to_timeline_json()` and caught automatically by `cozy-eval bench` and production diagnostics.

---

## 5. Mandatory Validation Gates, Spill Checks & RC Release Process

Every kernel in `csrc/adapted/` and `csrc/custom/` — and every change to an upstream pin in `csrc/shims/` — must clear all four Rule 17 validation gates before being enabled by default in `ARCH_SPECS`.

### 5.1 Gate (a): Numerical Parity Across Edge Shapes & Ragged Tails

Every kernel is validated against an exact reference (FP64/FP32 CPU or exact FP32 GPU reference) across:
- **Production shapes** from active Cozy model families (FLUX.2, SDXL, MiniMax-H3 video/image DiT & 3D/ViT VAE, Hunyuan Image 3 MoE, Audio VAE / BigVGAN / DAC).
- **Non-aligned & ragged tail shapes:** `M ∈ {1, 2, 7, 15, 16, 31, 33, 63, 64, 65, 127, 129, 257, 4096}`, non-divisible `N` and `K` edge tiles, `seq_q != seq_k`, non-contiguous row/sequence strides, asymmetric causal/reflect padding, and zero-element early-outs.
- **Precision tolerances:**
  - Strict FP32 audio & reduction kernels (`strassen_audio_f32.cu`, `strassen_vae_3d.cu` FP32 norms, `sol_route.cu` threshold): exact IEEE-754 parity (`max_abs <= 1e-5` FP32, bit-exact tie-breaking for top-K/Sol routing).
  - BF16 / FP16 kernels: exact FP32 accumulation rounded to BF16/FP16 (`__float2bfloat16_rn`), verified against reference max-abs and cosine similarity (`>= 0.9999`).
  - Quantized kernels (`int8.convrot`, `fp8.rowwise`, `w4a8.convrot`, `nvfp4`, `svdq.nvfp4`, `Sol` sparse attention): bit-exact agreement with `crates/tensorfs/src/format/decode/` dequantization laws and end-to-end visual/eval parity via `cozy-eval`.

### 5.2 Gate (b): Build-Time `nvcc --ptxas-options=-v` Zero-Spill Audit

Register spills to local memory (`lmem` / HBM) silently destroy Tensor Core and bandwidth-bound throughput — often costing 2–4× wall-clock time on `sm_86` and `sm_120` even when unit tests pass.

`build_sidecar.sh` enforces a build-time `ptxas` resource audit across every target SM (`sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`, plus `sm_80`/`sm_103`/`sm_121` in publish builds):

```sh
nvcc -arch=sm_${ARCH} -std=c++20 -O3 -Xcompiler -fPIC \
  --ptxas-options=-v \
  -c "${SRC}" -o "${OBJ}" 2>&1 | tee "${PTXAS_LOG}"
```

**Enforcement rules:**
- Every kernel function in `csrc/adapted/` and `csrc/custom/` must report **`0 bytes spill stores, 0 bytes spill loads`** and **`0 bytes stack frame`** across all compiled SM targets.
- Any non-zero spill fails the build gate unless explicitly listed in a reviewed per-SM allowlist with a measured Nsight Compute justification and owner sign-off.
- Every bandwidth-bound and attention kernel must declare explicit `__launch_bounds__(threads, min_blocks)` so register budgets remain deterministic across CUDA Toolkit upgrades.

### 5.3 Gate (c): CUDA Graph Capture & Replay Verification

Every kernel must pass live CUDA Graph verification under `StepGraph`:
1. Capture under `cudaStreamCaptureModeGlobal` succeeds with zero driver errors and zero raw CUDA allocations.
2. Replaying the captured `CUgraphExec` across $\ge 3$ steps with mutated input contents at identical `ScratchArena` addresses produces bit-identical outputs to eager execution.
3. Replaying across `StepGraph` geometry-hash changes cleanly invalidates and re-captures with updated `*_workspace_bytes` sizing.
4. On Windows (`sm_86`, `sm_89`, `sm_120`), TMA kernels using `win_tma_carrier.cu` pass repeated graph replay with zero `CUtensorMap` stale-cache artifacts.

### 5.4 Gate (d): Data-Driven SM Dispatch (`catalog.rs`) & 6-GPU `cozy-eval bench`

All SM hardware capabilities and kernel routing policies live in a single compile-time-checked table — **`ARCH_SPECS`** in `catalog.rs` (`SmArch`, `Int8GemmStrategy`, `Fp8GemmStrategy`, `Nvfp4Strategy`, `prefers_cudnn_sdpa`, `allows_auto_h3_sol`, `conv8_tile_config`, `w4a8_unpack_min_m`). Scattered per-model `if`/`match` SM ladders are forbidden.

Before any new kernel or dispatch change is enabled by default in `ARCH_SPECS`, it must be benchmarked head-to-head against upstream / ComfyUI through real end-to-end inference using **`cozy-eval bench`** (written in Rust under `crates/cozy-eval/`) across all **6 target GPUs**:

| Target GPU | SM Arch | VRAM | Primary Role in Matrix |
| --- | --- | ---: | --- |
| **NVIDIA B200** | `sm_100a` | 192 GB | Datacenter Blackwell `tcgen05` UMMA (FP8, INT8, NVFP4, `BlockSparseFp8Tcgen05`, cuDNN 9) |
| **NVIDIA H100** | `sm_90a` | 80 GB | Hopper WGMMA + TMA (FP8 hybrid cuBLASLt/CUTLASS, INT8 WGMMA, `BlockSparseInt8Fp8Wgmma`, cuDNN 9) |
| **NVIDIA RTX 5090** | `sm_120a` | 32 GB | Consumer Blackwell flagship (`svdq.nvfp4`, hardware NVFP4, TMA FP8, Sage3, `attn_int8_sm80`) |
| **NVIDIA RTX 4090** | `sm_89` | 24 GB | Ada flagship (cuBLASLt FP8, `int8.convrot`, cuDNN 9 SDPA, `attn_int8_sm80`, `attn4`) |
| **NVIDIA RTX 5070 Ti** | `sm_120a` | 16 GB | Tight-VRAM Blackwell consumer card (`StreamedBlocks` VMM + `StepGraph` overlap, NVFP4/SVDQ) |
| **NVIDIA RTX 3060** | `sm_86` | 12 GB | Tight-VRAM Ampere baseline (`int8.convrot`, `w4a8`, `attn_int8_sm80`, `StreamedBlocks` VMM) |

A kernel is enabled for an `SmArch` row in `ARCH_SPECS` **only** where `cozy-eval bench` proves it matches or beats the existing Strassen baseline and ComfyUI end-to-end with verified visual/numerical quality.

### 5.5 Mandatory RC Release Step 0: Upstream Pin Audit

Before cutting or freezing **any** release candidate (`rc/0.x.0` or `strassen-v*` via `.github/workflows/strassen-publish.yaml`), **Step 0** of the RC checklist is running:

```sh
./scripts/check-upstream-kernels.sh --strict
```

Implemented strictly in POSIX shell (`curl`/`git ls-remote`/`sha256sum`, zero Python), this script:
1. Reads `crates/strassen-kernels/UPSTREAM-PINS.toml` (covering `NVIDIA/cutlass`, `Comfy-Org/comfy-kitchen`, `Dao-AILab/flash-attention`, `thu-ml/SageAttention`, and CUDA/cuDNN redistrib versions).
2. Queries upstream latest tags and default-branch `HEAD` for each pinned repository and reports exact commit lag and release notes links.
3. Verifies the SHA-256 digest of every base file recorded in `csrc/adapted/*/UPSTREAM.md` and every extracted upstream slice (such as SageAttention3's quantizer header).
4. In `--strict` mode, fails non-zero if any pin has unacknowledged drift, a digest mismatch, or a missing `UPSTREAM.md` entry — forcing the release captain to either bump & re-benchmark the pin or record an explicit, dated deferral entry in the RC release checklist.

---

## 6. High-ROI Custom Fusion Roadmap (Beating ComfyUI Everywhere)

Once standard GEMMs, Conv3d, and dense attention are delegated to upstream shims (`cuBLASLt`, `cuDNN 9`, `CUTLASS 4.x`, `comfy-kitchen`, `FA3`, `Sage3`), Strassen beats ComfyUI across all 6 target GPUs by eliminating **cross-operator HBM round-trips**, **Python/eager launch overhead**, and **PCIe offload stalls** that PyTorch/ComfyUI cannot easily fuse across module boundaries.

Below are the six highest-ROI custom kernel and runtime investments, ordered by end-to-end impact:

### (a) Fused `QKV-Split + QK-RMSNorm + RoPE + Attention Quantize (+ Sol Pool)`

- **Current bottleneck:** After every QKV linear projection writes `[B, S, 3 * H * D]` BF16 to HBM, Strassen executes separate passes for QK-RMSNorm (`strassen_qk_rms_norm_bf16`), RoPE (`strassen_rope_4d_bf16` / `strassen_fused_qk_rmsnorm_rope_bf16`), and attention input preparation (`attn/quant_prep.cu`: deterministic int64 K-mean, INT8/FP8/Hadamard-128 quantization, and Sol 64-token `K_c`/`V_m` block pooling). On long video sequences (MiniMax-H3, Wan, FLUX.2 high-res), this incurs 2–3 redundant full-sequence HBM read/write passes and 3 extra launches per DiT block.
- **Target design (`csrc/custom/attn/qkv_prep_fused.cu`):**
  - Single grid launched over `(batch, head, tile_of_64_tokens)` reading packed QKV output (or separate Q/K/V pointers via explicit `int64_t` strides) once with 128-bit `uint4` loads.
  - **In registers (zero HBM spill):** compute exact FP32 per-head RMSNorm on Q and K, apply 2D/3D/4D RoPE (supporting both split-half and interleaved layouts), accumulate deterministic fixed-point int64 K-mean (`SUM_ONE = 2^20`), and immediately quantize Q/K/V for the active attention backend (`INT8` per-block, `FP8` Hadamard-128, or passthrough BF16 for cuDNN 9 SDPA).
  - When Sol sparse attention is enabled, cooperatively reduce each 64-token CTA tile in shared memory to emit `K_c` and `V_m` pooled descriptors in the exact same launch.
  - **Expected win:** Eliminates 2–3 full-sequence HBM passes and 2–3 launches per DiT block; directly cuts attention prologue time by ~50–65% on bandwidth-sensitive `RTX 3060`, `RTX 4090`, and `RTX 5070 Ti`, and removes launch bubbles on `H100`/`B200`.

### (b) Fused `Residual-Add + RMSNorm + AdaLN + FP8/NVFP4/INT8 Quantize` Prologue

- **Current bottleneck:** Between attention/MLP sub-layers, `strassen_gated_residual_bf16` reads `(x, sub, gate)` and writes `x_next = x + gate * sub` to HBM; the immediately following `rotate.cu` `Prologue` reads `x_next` back from HBM to run RMSNorm/LayerNorm + AdaLN `(1 + scale) * norm(x_next) + shift` + quantization (and NVFP4 still quantizes in a separate pass).
- **Target design (`csrc/adapted/int8_convrot/rotate.cu` + `csrc/custom/nvfp4_prologue.cu`):**
  - Extend `cozy_int8::Prologue` with optional residual-fusion pointers `(sub, gate, gate_rows_per_entry)` so one CTA reads `(x, sub, gate)`, writes the updated residual `x_next` once to HBM (keeping the residual stream intact for the next skip connection), and **retains `x_next` live in registers** to run exact FP32 RMSNorm/LayerNorm + AdaLN modulation + target-lane quantization:
    - `int8.convrot`: in-register Hadamard-256 + rowwise INT8 + `scales[m]`
    - `fp8.rowwise`: E4M3fn + rowwise `scales[m]`
    - `nvfp4` / `svdq.nvfp4`: group-16 E2M1 packed nibbles + E4M3 block scales (and optional low-rank `la = x * down^T`)
  - Pair with Hopper/Blackwell Programmatic Dependent Launch (`CUTLASS_ENABLE_GDC_FOR_SM90` / `CUTLASS_ENABLE_GDC_FOR_SM100`) so the consumer GEMM begins loading weights while the prologue finishes its tail warps.
  - **Expected win:** Eliminates 2 full `[M, D]` HBM round-trips per sub-layer (4 per DiT block) and brings `nvfp4` onto the same zero-extra-pass footing as `int8.convrot` and `fp8.rowwise`.

### (c) Native CUTLASS 4.x `sm_120a` GEMM with Residual+Gate EVT Epilogue

- **Current bottleneck:** On consumer Blackwell (`RTX 5090`, `RTX 5070 Ti`, `sm_120a`), `gemm_fp8.cu` (and `strassen_win_gemm_fp8.cu` on Windows) writes the GEMM result to HBM and relies on a separate `strassen_gated_residual_bf16` launch to apply `x += gate * (gemm_out + bias)`.
- **Target design (`csrc/adapted/int8_convrot/gemm_fp8.cu` + `win_tma_carrier.cu`):**
  - Upgrade the `sm_120a` TMA `mma.sync` mainloop to CUTLASS 4.x and fuse the post-projection gated residual add directly into the **Epilogue Visitor Tree (EVT)**:
    $$D_{m,n} = \operatorname{out}\!\Big(\big(\operatorname{acc}_{m,n} \cdot s_a[m] \cdot s_b[n] + \text{bias}[n]\big) \cdot \text{gate}[b(m), n] + \text{residual}[m, n]\Big)$$
  - Reuse the 8-byte-aligned `MsvcSafeParams<Kernel>` + 128B-aligned `.global` ring staging (`fence.proxy.tensormap::generic.{release,acquire}.gpu`) so Windows `sm_120a` ships the identical fused kernel with zero MSVC C2719 regressions.
  - **Expected win:** Eliminates an entire `[M, D]` read-modify-write pass per `o_proj` and `mlp_down` projection (2 per DiT block) with zero extra shared memory and 100% CUDA Graph capture safety.

### (d) CUTLASS 4.x Persistent Grouped MoE GEMM + SwiGLU for Hunyuan Image 3

- **Current bottleneck:** `crates/strassen/csrc/strassen_moe.cu` already solves GPU-native zero-sync top-K routing (`strassen_moe_route_topk_f32`) and deterministic atomic-free permutation (`strassen_moe_permute_indices_i32`), but its `strassen_moe_grouped_gemm_bf16` executes a hand-written SM80 BF16 `mma.sync.aligned.m16n8k16` loop followed by a separate `strassen_silu_mul_bf16` pass over the full `[T * K, 2 * FF]` intermediate activation buffer. On Hopper (`H100`), datacenter Blackwell (`B200`), and consumer Blackwell (`RTX 5090`), this leaves WGMMA/`tcgen05` and FP8/NVFP4 Tensor Core throughput largely untapped.
- **Target design (`csrc/custom/strassen_moe.cu` + `csrc/shims/cutlass_gemm_shim.cu`):**
  - Keep `strassen_moe_route_topk_f32` and `strassen_moe_permute_indices_i32` (zero host sync, reading `expert_offsets[0..E+1]` directly on device).
  - Replace the grouped GEMM engine with **CUTLASS 4.x Persistent Grouped GEMM** specialized per architecture (`sm_90a` WGMMA, `sm_100a`/`sm_103a` `tcgen05`, `sm_120a` TMA `mma.sync`) supporting BF16, FP8 rowwise, and NVFP4 weights, reading problem shapes directly from device `expert_offsets` (100% CUDA Graph capturable with dynamic per-expert token counts).
  - Fuse `SwiGLU` (`bf16(silu(gate) * up)`) into the W13 grouped GEMM EVT epilogue so `[T * K, 2 * FF]` is never materialized in HBM — only `[T * K, FF]` is written for W2.
  - **Expected win:** 2–3× MoE MLP speedup on Hunyuan Image 3 across `H100`, `B200`, and `RTX 5090`, plus 50% lower MoE intermediate HBM traffic and scratch footprint.

### (e) Async VMM `StreamedBlocks` Prefetch Overlapped with Step-0 CUDA Graph Replay on 12–16 GB Cards (`RTX 3060`, `RTX 5070 Ti`)

- **Current bottleneck:** On 12–16 GB consumer GPUs (`RTX 3060`, `RTX 5070 Ti`), large 12B–32B diffusion models exceed VRAM and stream block weights via `varena` `StreamedBlocks` (`crates/strassen/src/v1/weights.rs`). Today, Step 0 incurs eager warmup + capture overhead before steady-state `StepGraph` replay begins, and any suboptimal event placement between the copy stream and compute stream exposes PCIe transfer latency as compute bubbles.
- **Target design (`crates/strassen/src/v1/weights.rs` + `crates/strassen/src/v1/graph.rs` + `crates/varena`):**
  - Maintain fixed, pre-reserved `varena` virtual address slots (`DoubleBuffered` ping-pong VMM regions) so captured per-block `CUgraphExec` handles remain valid across every streaming iteration with zero re-capture.
  - Drive async prefetch of block `i + 1` on the dedicated `varena` copy stream (`cuMemcpyHtoDAsync` + VMM physical page remap) strictly overlapped behind compute of block `i`, synchronized solely via lightweight GPU `CUevent` dependencies (`cuStreamWaitEvent` at block boundaries, zero `cuStreamSynchronize` on the host thread).
  - Eliminate Step-0 stall by warming cuDNN/CUTLASS plans ahead of the denoising loop (`*_prepare`) and arming block `0` + block `1` prefetch before Step 0 begins, allowing `StepGraph` capture/replay to overlap cleanly with DMA from the very first denoising step.
  - **Expected win:** Hides PCIe Gen4/Gen5 block streaming behind Tensor Core compute whenever $t_{\text{compute}}(\text{block}_i) \ge t_{\text{DMA}}(\text{block}_{i+1})$, delivering near-full-resident step latency on 12–16 GB cards and decisively beating ComfyUI's eager PyTorch CPU offload.

### (f) Hardware Blackwell FP4 Upgrade for `strassen_nvfp4.cu`

- **Current bottleneck:** `crates/strassen/csrc/strassen_nvfp4.cu` currently decodes E2M1 nibbles and E4M3 group-16 block scales in software into BF16/FP16 shared memory and executes SM80 `mma.m16n8k16.f32.{bf16,f16}`. While portable and exact across SM80+, it runs at BF16 Tensor Core peak minus software dequant overhead on Blackwell GPUs (`B200`, `RTX 5090`, `RTX 5070 Ti`) instead of Blackwell's native 2×–4× faster FP4 Tensor Cores.
- **Target design (`csrc/custom/strassen_nvfp4.cu` + `csrc/shims/cutlass_gemm_shim.cu`):**
  - Retain the existing `M <= 8` warp GEMV and SM80 software-dequant path for `Nvfp4Strategy::FusedDequantBf16` (`sm_80`/`86`/`89`/`90`).
  - For **`sm_100a`/`sm_103a` (`Nvfp4Strategy::Tcgen05BlockScaled`)**: dispatch to CUTLASS 4.x `tcgen05` block-scaled FP4 (`kind::mxf4nvf4`) or runtime-loaded cuBLASLt NVFP4 (selecting whichever wins per `(M, N, K)` bucket in `cozy-eval bench`).
  - For **`sm_120a`/`sm_121a` (`Nvfp4Strategy::MmaSyncBlockScaled`)**: dispatch to native `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3` (CUTLASS 4.x `sm_120a` block-scaled FP4 mainloop, matching the exact `low_first` E2M1 nibble + E4M3 group-16 + global `w_scale_2` layout verified against `crates/tensorfs/src/format/decode/nvfp4.rs`), paired with fused activation NVFP4 quantization from §6b.
  - **Expected win:** Unlocks full Blackwell hardware FP4 Tensor Core throughput for plain `nvfp4` checkpoints (not just `svdq.nvfp4`), targeting 1.8–2.8× linear layer speedup on `RTX 5090`, `RTX 5070 Ti`, and `B200` over the current software-dequant fallback.

---

## 7. Turnkey `xs-257` `crates/strassen-kernels/` Consolidation Blueprint

> **Why deferred until after Wave 1–4 merge:** Twelve+ active kernel PRs across Waves 1–4 edit files directly under `crates/strassen/csrc/`. Moving translation units before those PRs merge onto `rc/0.29.0` would trigger unnecessary merge conflicts across every open branch. This section and the turnkey zero-Python migration script [`scripts/migrate-strassen-kernels-crate.sh`](../scripts/migrate-strassen-kernels-crate.sh) turn the post-Wave-4 consolidation into a deterministic, 10-minute mechanical PR.

### 7.1 Complete File-by-File Consolidation Map (`crates/strassen/csrc/` + `cozy-runtime/kernels/csrc/`)

Every `.cu`, `.cuh`, `.h`, `.cpp`, `.c`, and `.metal` file across `crates/strassen/csrc/` (including Wave 1–4 additions) and legacy `cozy-runtime/kernels/csrc/` maps into one of three explicit C++/CUDA tiers (`csrc/shims/`, `csrc/adapted/`, `csrc/custom/`), plus `csrc/include/` and `csrc/metal/`, or explicit retirement:

#### Tier 1 — `csrc/shims/` (Unmodified SHA-Pinned Upstream Wrappers)

| Source Path | Target Path in `crates/strassen-kernels/` | Upstream Dependency | Notes |
| --- | --- | --- | --- |
| `crates/strassen/csrc/strassen_cudnn.cu` | `csrc/shims/cudnn_shim.cu` | Runtime `dlopen`/`LoadLibraryA` `cuDNN 9` | Zero compile-time cuDNN header dep; caller-owned `varena` scratch only |
| `crates/strassen/csrc/strassen_comfy_kitchen_shim.cu` *(Wave 1/2)* | `csrc/shims/comfy_kitchen_shim.cu` | `Comfy-Org/comfy-kitchen` (`v0.2.44+`) | Unmodified upstream `na3d`, `sol_attn`, `adaln`, `group_norm_pad3d`, `cutlass_conv3d_fp16`, `cutlass_gemm_int8` behind zero-PyTorch C-ABI |
| `crates/strassen/csrc/strassen_nvfp4_sm100.cu` *(Wave 4)* | `csrc/shims/cutlass_nvfp4_sm100_shim.cu` | `NVIDIA/cutlass` (`v4.9.0`) | `sm_100a`/`sm_103a` `tcgen05` `KernelTmaWarpSpecialized1SmNvf4Sm100` + `Sm1xxBlkScaledConfig` `128x4` swizzle + zero-spill stub on non-SM100 |
| `cozy-runtime/kernels/csrc/attn4/fwd.cu` | `csrc/shims/comfy_kitchen_attn4_shim.cu` | `Comfy-Org/comfy-kitchen` (`qk_int_sv_i8_cuda.cuh`) | `sm_80`/`86`/`89` INT4 `QK^T` + INT8 `PV` launcher |
| `cozy-runtime/kernels/csrc/sage3/fwd.cu` | `csrc/shims/sage3_sm120_shim.cu` | `thu-ml/SageAttention` (`d1a57a5`) | Blackwell `sm_120a`/`sm_121a` FP4 attention forward |
| `cozy-runtime/kernels/csrc/sage3/quant.cu` | `csrc/shims/sage3_sm120_quant_shim.cu` | `thu-ml/SageAttention` (`d1a57a5`) | 4D FP4 quantizers with `int64_t` stride fix |
| `cozy-runtime/kernels/csrc/sage3/sage3.h` | `csrc/shims/sage3_sm120.h` | `thu-ml/SageAttention` | Internal C-ABI declarations for `sage3_sm120_shim.cu` |
| *(new thin wrapper replacing vendored fork)* | `csrc/shims/comfy_kitchen_rms_rope_shim.cu` | `Comfy-Org/comfy-kitchen` (`rms_rope.cu`) | Replaces retired `cozy-runtime/kernels/csrc/norm/rms_rope.cu` vendored copy |

#### Tier 2 — `csrc/adapted/` (Upstream-Derived with Mandatory `UPSTREAM.md` Base SHA + Delta Justification)

| Source Path | Target Path in `crates/strassen-kernels/` | Upstream Provenance (`UPSTREAM.md`) | Cozy Delta |
| --- | --- | --- | --- |
| `cozy-runtime/kernels/csrc/gemm/int8.h` | `csrc/adapted/int8_convrot/int8.h` | SGLang `convrot_int8` + Cozy `Prologue` | Unified C-ABI/struct declarations for `rotate`/`gemm_sm80`/`gemm_tma`/`gemm_fp8` |
| `cozy-runtime/kernels/csrc/gemm/rotate.cu` | `csrc/adapted/int8_convrot/rotate.cu` | SGLang `convrot_int8` | Fused `Prologue` (RMSNorm/LayerNorm/AdaLN/SiLU/SwiGLU/SiTU/GELU), FP8 quant, skinny-M GEMV |
| `cozy-runtime/kernels/csrc/gemm/gemm_sm80.cu` | `csrc/adapted/int8_convrot/gemm_sm80.cu` | `comfy-kitchen` `cutlass_gemm_int8.cu` + vLLM `sm_89` 64×64 | CUTLASS `mma.sync` INT8 GEMM (`sm_80`/`86`/`89`/`120`/`121`) |
| `cozy-runtime/kernels/csrc/gemm/gemm_tma.cu` | `csrc/adapted/int8_convrot/gemm_tma.cu` | vLLM `scaled_mm_sm90_int8_dispatch.cuh` + SGLang | Hopper `sm_90a` WGMMA & B200 `sm_100a` `tcgen05` 1SM/2SM INT8 TMA GEMM |
| `cozy-runtime/kernels/csrc/gemm/gemm_tma.cuh` | `csrc/adapted/int8_convrot/gemm_tma.cuh` | CUTLASS 3.x/4.x TMA collective header | Shared TMA INT8/FP8 tile dispatch definitions |
| `cozy-runtime/kernels/csrc/gemm/gemm_fp8.cu` | `csrc/adapted/int8_convrot/gemm_fp8.cu` | CUTLASS 3.x/4.x TMA FP8 rowwise collective | Rowwise FP8 E4M3 GEMM across `sm_90a`/`100a`/`103a`/`120a`/`121a` |
| `crates/strassen/csrc/strassen_win_gemm_fp8.cu` | `csrc/adapted/int8_convrot/win_tma_carrier.cu` | CUTLASS TMA `Kernel::Params` | Win64 MSVC C2719-safe 8B-aligned carrier + 128B `.global` ring + tensormap proxy fences |
| `cozy-runtime/kernels/csrc/gemm/svdq.cu` | `csrc/adapted/svdq/svdq.cu` | Nunchaku `gemm_w4a4.cuh` (`302e0e9`) | `svdq.nvfp4` quantize + fused low-rank `sm_120a`/`121a` block-scaled FP4 MMA |
| `cozy-runtime/kernels/csrc/gemm/svdq.h` | `csrc/adapted/svdq/svdq.h` | Nunchaku `302e0e9` | `svdq.nvfp4` C-ABI launcher declarations |
| `cozy-runtime/kernels/csrc/attn4/quant.cu` | `csrc/adapted/attn4_quant/quant.cu` | `comfy-kitchen` `DataType::kInt4` layout contract | Hadamard-rotated symmetric INT4 `[-7, 7]` Q/K quantizer (`sm_80`/`86`/`89`) |
| `cozy-runtime/kernels/csrc/attn4/attn4.h` | `csrc/adapted/attn4_quant/attn4.h` | `comfy-kitchen` `DataType::kInt4` | `attn4` C-ABI launcher declarations |

#### Tier 3 — `csrc/custom/` (Cozy-Owned Rule-17-Gated CUDA C++20 Kernels with Descriptive Filenames)

| Source Path | Target Path in `crates/strassen-kernels/` | Descriptive Rename Rationale |
| --- | --- | --- |
| `crates/strassen/csrc/strassen_fused_blocks.cu` *(Wave 2)* | `csrc/custom/qkv_norm_rope_quant.cu` **&** `csrc/custom/residual_rmsnorm_adaln_quant.cu` | Split single monolithic fusion TU into two focused, zero-spill prologues: QKV split+QK-RMSNorm+RoPE+quant vs Residual-add+RMSNorm+AdaLN+quant |
| `crates/strassen/csrc/strassen_cutlass_evt_sm120.cu` *(Wave 3)* | `csrc/custom/fp8_gemm_resgate_sm120.cu` | CUTLASS 4.x `sm_120a` FP8 GEMM with fused residual + optional `tanh(gate)` EVT epilogue |
| `crates/strassen/csrc/strassen_moe.cu` | `csrc/custom/moe_grouped_gemm_swiglu.cu` | GPU-native MoE top-K route, atomic-free permute, and 3-stage pipelined Grouped GEMM + fused SwiGLU |
| `crates/strassen/csrc/strassen_nvfp4.cu` | `csrc/custom/nvfp4_blockscaled_gemm.cu` | Plain block-scaled NVFP4 `sm_120a`/`121a` fused hardware `mma.sync.kind::mxf4nvf4` GEMM, `M<=8` GEMV, and SM80+ fallback |
| `crates/strassen/csrc/strassen_lora_bake.cu` *(optional Wave 4)* | `csrc/custom/lora_bake_quantized.cu` | On-GPU quantized LoRA delta merge/re-quantization (`int8.convrot`, `fp8.rowwise`, `nvfp4`) |
| `crates/strassen/csrc/strassen_elementwise.cu` | `csrc/custom/elementwise_ieee_bf16.cu` | Exact IEEE-754 BF16 norms, AdaLN, 4D RoPE, activations, Euler step, ABI version probe (no `--use_fast_math`) |
| `crates/strassen/csrc/strassen_conv_vae.cu` | `csrc/custom/vae_2d_conv_sdpa.cu` | BF16 im2col Conv2d fallback, GroupNorm+SiLU, GEGLU, Upsample2x, VAE `head_dim<=512` SDPA, FLUX.2 unpatchify |
| `crates/strassen/csrc/strassen_vae_3d.cu` | `csrc/custom/vae_3d_video_vit.cu` | 4-for-1 MiniMax-H3 3D Video / 2D ViT VAE ops (causal reflect 3D pad, FP32 RMSNorm, LayerScale, partial ViT RoPE) |
| `crates/strassen/csrc/strassen_audio_f32.cu` | `csrc/custom/audio_vocoder_f32.cu` | Strict-FP32 Audio VAE / BigVGAN / DAC vocoder kernels |
| `crates/strassen/csrc/attn/common.cuh` | `csrc/custom/attn/common.cuh` | Shared attention tile/LSE helpers |
| `crates/strassen/csrc/attn/quant_prep.cu` | `csrc/custom/attn/quant_prep.cu` | Deterministic int64 K-mean, INT8/FP8 Q/K/V quant + Sol pooling |
| `crates/strassen/csrc/attn/sol_route.cu` | `csrc/custom/attn/sol_route.cu` | Single-pass cached-score 8-warp Sol exact FP32 threshold (`mu + tau * sigma`) |
| `crates/strassen/csrc/attn/sol_approx_merge_tc.cu` | `csrc/custom/attn/sol_approx_merge_tc.cu` | SM80+ BF16 TC `128x128` Sol approx-block & prefix-keys LSE merge |
| `crates/strassen/csrc/attn/attn_int8_sm80.cu` | `csrc/custom/attn/attn_int8_sm80.cu` | Class-A (`sm_80..121`) INT8 dense & Sol sparse attention + `strassen_attn_fwd` dispatcher |
| `crates/strassen/csrc/attn/attn_wgmma_sm90.cu` | `csrc/custom/attention_int8_fp8_wgmma.cu` | Class-B (`sm_90a`) Hopper WGMMA `Int8Fp8Wgmma` & `BlockSparseInt8Fp8Wgmma` |
| `crates/strassen/csrc/attn/attn_tcgen05_sm100.cu` | `csrc/custom/attention_fp8_tcgen05.cu` | Class-C (`sm_100a`/`103a`) Blackwell `tcgen05` `Fp8Tcgen05` & `BlockSparseFp8Tcgen05` |
| `crates/strassen/csrc/attn/flash_sdpa_fp16acc.cu` *(Wave 3)* | `csrc/custom/attn/flash_sdpa_fp16acc.cu` | Consumer GeForce FP16-accumulate Flash SDPA fast path |
| `cozy-runtime/kernels/csrc/gemm/w4a8.cu` | `csrc/custom/w4a8_convrot_gemm.cu` | Group-16 W4A8 ConvRot-256 `mma.sync` GEMM + `w4a8_unpack` |
| `cozy-runtime/kernels/csrc/conv/conv8.cu` | `csrc/custom/conv8_ndhwc_int8.cu` | NDHWC INT8 ConvRot 3D convolution + fused quantizer |
| `cozy-runtime/kernels/csrc/conv/conv8.cuh` | `csrc/custom/conv8_ndhwc_int8.cuh` | Shared INT8 ConvRot 3D tile templates |

#### Shared Headers, Metal & Retired Files

| Source Path | Target / Disposition | Rationale |
| --- | --- | --- |
| `crates/strassen/csrc/attn/strassen_attn.h` | `csrc/include/strassen_attn.h` | Canonical `StrassenAttnDesc` C-ABI header |
| *(new)* | `csrc/include/strassen_export.h` | Unified `STRASSEN_EXPORT` + `STRASSEN_SIDECAR_ABI_VERSION` header |
| `crates/strassen/csrc/metal/strassen_kernels.metal` | `csrc/metal/strassen_kernels.metal` | Universal Apple Silicon MSL 3.1 kernels (`apple7`/`apple8`/`apple9+`) |
| `crates/strassen/csrc/strassen_cozy_shim.cu` | **RETIRED** | Eliminated once `cozy-runtime/kernels/csrc/` moves in-tree and exports `STRASSEN_EXPORT` directly |
| `cozy-runtime/kernels/csrc/norm/{rms_rope.cu,rope_device.cuh,dtype_dispatch.cuh,utils.cuh}` | **RETIRED** | Replaced by unmodified pinned `comfy-kitchen` via `csrc/shims/comfy_kitchen_rms_rope_shim.cu` |
| `cozy-runtime/kernels/csrc/{attn4,conv,fa3,gemm,norm,sage3}.cpp`, `crash.c`, `sage3/shim/ATen/*` | **RETIRED** | Legacy Python/nanobind/PyTorch bindings — zero PyTorch in `crates/strassen-kernels` |

### 7.2 Exact `crates/strassen-kernels/Cargo.toml` Design

```toml
[package]
name = "strassen-kernels"
description = "Precompiled per-SM CUDA/Metal C-ABI sidecar loader, ABI descriptors, SM dispatch catalog, spill gate, and pinned upstream kernel sources for Strassen"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish.workspace = true

[lib]
name = "strassen_kernels"
path = "src/lib.rs"

[features]
default = []
# Dynamic per-SM CUDA sidecar loading (`libstrassen_kernels_sm{80,86,89,90,100,103,120,121}.so` / `.dll`).
cuda = ["dep:libloading"]
# Dynamic Apple Silicon `.metallib` loading (`strassen_kernels_apple.metallib`).
metal = ["dep:libloading"]

[dependencies]
serde.workspace = true
thiserror.workspace = true
tracing.workspace = true

libloading = { workspace = true, optional = true }

[dev-dependencies]
tempfile.workspace = true

[lints]
workspace = true
```

Key architectural properties of this crate split:
1. **Zero `varena` / `tensorfs` dependency cycle:** `crates/strassen-kernels` owns pure C-ABI function pointers (`abi.rs`), the declarative SM capability & dispatch table (`catalog.rs`), the bounded execution-plan LRU cache (`plan_cache.rs`), sidecar discovery & `cozy_kernels_abi_version()` verification, and `UPSTREAM-PINS.toml` + `csrc/` + `scripts/build_sidecar.{sh,ps1}` + `scripts/check_ptxas_spills.sh`.
2. **Tightened `unsafe-boundaries.txt`:** `crates/strassen/src/kernels/abi.rs` moves to `crates/strassen-kernels/src/abi.rs`, isolating all `libloading` symbol resolution inside `strassen-kernels` while `crates/strassen` re-exports `pub use strassen_kernels::*;` under `crates/strassen/src/kernels/mod.rs`.
3. **Zero runtime env-var logic gates:** Neither `strassen-kernels` nor `strassen` uses `std::env::var` or `getenv` for kernel dispatch decisions; all SM routing is driven strictly by `ARCH_SPECS` in `catalog.rs` and hardware binary availability probes.
4. **Built-in `UPSTREAM-PINS.toml` manifest:** Embedded via `include_str!("../UPSTREAM-PINS.toml")` for unit-test schema verification and audited at RC Step 0 by `scripts/check-upstream-kernels.sh --strict`.

### 7.3 10-Minute Post-Wave-4 Migration Execution Runbook

Once Wave 1–4 PRs have merged onto `rc/0.29.0`:

```sh
# 1. Preview every move, copy, rename, and generated scaffold file (zero mutations):
./scripts/migrate-strassen-kernels-crate.sh --dry-run --cozy-runtime-dir ../cozy-runtime

# 2. Execute the mechanical consolidation:
./scripts/migrate-strassen-kernels-crate.sh --apply --cozy-runtime-dir ../cozy-runtime

# 3. Apply the printed 4-file mechanical wiring diff:
#    - Add `"crates/strassen-kernels"` to root `Cargo.toml` `[workspace.members]` & `[workspace.dependencies]`
#    - Add `strassen-kernels` dependency to `crates/strassen/Cargo.toml`
#    - Update `crates/strassen/src/kernels/mod.rs` to re-export `strassen_kernels`
#    - Move `crates/strassen/src/kernels/abi.rs` -> `crates/strassen-kernels/src/abi.rs` in `unsafe-boundaries.txt`

# 4. Verify zero-spill sidecar build + memory-safety guard + workspace tests:
./scripts/memory-safety.sh
./scripts/ci/check-no-raw-cuda-alloc.sh
```
