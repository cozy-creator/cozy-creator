# `strassen`

Pure-Rust, `#![forbid(unsafe_code)]` PyTorch-style inference runtime for native CPU, CUDA (Ada / Hopper / Blackwell), and Apple Metal execution.

`strassen` provides zero-copy strided tensors, deterministic bump scratch arenas, declarative weight loading (`.safetensors` and `.cozytensors`), neural network layers (`Linear`, `Conv1d`/`Conv2d`/`Conv3d`, `RMSNorm`, `LayerNorm`, `GroupNorm`, `RopeTable`, `Attention`), `CUgraphExec` capture/replay via `StepGraph`, and transparent `varena` CUDA VMM block streaming for tight-VRAM GPUs.

## Scope (`v0.1`)

- **Inference-first**: forward passes, quantized inference lanes (`BF16`, `FP16`, `FP8`, `INT8 ConvRot`, `W4A8`, `NVFP4`, `SVDQ`), runtime LoRA hot-swap, KV-caching, and multi-GPU Ulysses sequence parallelism.
- **No autograd / training yet**: there is no tape, backward pass, or optimizer in `v0.1`.
- **Safe public boundary**: the entire public API (`strassen::{tensor, engine, ctx, weights, nn, graph, adapter, model, scheduler, prelude}`) is `#![forbid(unsafe_code)]`. All dynamic CUDA Driver, `cuBLASLt`, NCCL, Metal, and per-SM kernel sidecar FFI is isolated under `#[doc(hidden)] strassen::internal`.

## Quickstart

### CPU (no GPU or CUDA toolkit required)

```rust
use std::sync::Arc;
use strassen::nn;
use strassen::prelude::*;

fn run() -> Result<()> {
    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let fc = loader.pinned_group("fc", |g| g.linear_bias("fc", 8, 4))?;

    let ctx = StepCtx::with_engine(engine, 1024 * 1024)?;
    ctx.begin_step();

    let x = ctx.from_host_f32_as_bf16(&[1.0; 16], [2, 8])?;
    let y = fc.with_pinned(&ctx, |layer| {
        let h = layer.forward(&ctx, &x)?;
        nn::silu(&ctx, &h)
    })?;
    let values = ctx.to_host_f32(&y)?;
    println!("shape={:?} values={values:?}", y.shape());
    Ok(())
}
```

### CUDA (`--features cuda`)

```rust
use strassen::prelude::*;

let engine = Engine::cuda(EngineConfig::new().with_device(0))?;
```

`Engine::cuda` initializes the CUDA primary context, `cuBLASLt`, precompiled per-SM kernel sidecars (`libstrassen_kernels_sm*.so`, validated against `cozy_kernels_abi_version()`), and optional `varena` VMM streaming.

### Runnable Examples

All bundled examples run out of the box on `Engine::cpu()`:

```bash
cargo run -p strassen --example mlp
cargo run -p strassen --example attention
cargo run -p strassen --example safetensors_load
```

## Weight Loading: `.safetensors` vs `.cozytensors`

`WeightLoader` uses a single declarative tree (`pp()`, `linear()`, `rms_norm()`, `pinned_group()`, `streamed_blocks()`) across all sources:

| Constructor | Backing format | Best for |
| --- | --- | --- |
| `WeightLoader::from_safetensors(engine, path)` | Single HuggingFace `.safetensors` file | Standalone models, quick prototyping, standard HF weights |
| `WeightLoader::from_safetensors_files(engine, paths)` | Sharded `.safetensors` files (`00001-of-N`, ...) | Multi-shard HuggingFace checkpoints |
| `WeightLoader::from_safetensors_bytes(engine, bytes)` | In-memory `.safetensors` bytes | Zero-filesystem tests, embedded small models |
| `WeightLoader::from_checkpoint(spec, policy)` | `tensorfs` `CheckpointSpec` metadata | Offline dry-runs, manifest verification, schedule planning |
| `WeightLoader::from_checkpoint_live(engine, ckpt, component, policy)` *(CUDA/Metal)* | Content-addressed `.cozytensors` (`tensorfs::store::Checkpoint`) | Production GPU inference: zero-copy `DirectChunkPlan` DMA, pre-quantized INT8/FP8/NVFP4/SVDQ lanes, chunk deduplication |
| `WeightLoader::synthetic_on(engine, lane, seed)` | Deterministic PRNG weights | Benchmarks, shape/graph verification without disk checkpoints |

For `.safetensors`, `WeightLoader` bounds-checks the header length (<= 100 MiB), UTF-8 JSON schema, non-overlapping `data_offsets`, and exact `numel * dtype.byte_size()` spans upfront. Floating-point weights (`F32`, `BF16`, `F16`) convert transparently to the layer's declared floating-point `DType`, while shape mismatches, missing keys, and non-float dtype mismatches fail with `Error::Weights`.

## `StepGraph` and `varena` VMM Streaming

- **Deterministic scratch (`StepCtx`)**: `ctx.begin_step()` resets the 256-byte-aligned bump arena to offset `0`. Lexical `ctx.scope(...)` and `ctx.scoped_out(...)` rewind inner allocations automatically and reject escaped scratch tensors via monotonic epoch tracking.
- **CUDA Graph capture/replay (`StepGraph`)**: runs a `Warmup -> Captured -> Replay` state machine per `(block_id, phase_id)` keyed by `geometry_hash`. Because `StepCtx` scratch offsets and `varena` virtual addresses are stable across steps, captured `CUgraphExec` handles replay without host launch overhead; host transfers (`from_host_*`, `to_host_*`), `PinnedModule::with_pinned`, and dynamic `ctx.no_graph(...)` thunks are guarded loudly during capture.
- **`varena` VMM streaming (`StreamedBlocks` / `ExpertBank`)**: `WeightLoader::streamed_blocks` automatically selects `FullResident`, `DoubleBuffered` (async prefetch/evict overlap via `varena::plan::Plan`), or `SingleSlot` demand streaming from the configured VRAM budget—enabling multi-gigabyte models on 6–12 GiB consumer GPUs while keeping stable virtual addresses for `StepGraph`.

## `Send`/`Sync` & `Drop` Safety Notes

- **`Engine` is `Send + Sync`** and intended to be shared via `Arc<Engine>`. On CUDA, `Engine` owns the primary context, `cuBLASLt` handle, sidecar libraries, and `varena` device.
- **Deterministic GPU teardown**: `Engine`'s `Drop` implementation deactivates active `varena` VMM plans, destroys every captured `CUgraphExec` before unloading dynamically loaded kernel sidecar fatbins, and synchronizes the async copy stream so in-flight DMA never outlives host or device buffers.
- **`StepCtx` is single-execution**: bind one `StepCtx` per active inference sequence; `ctx.begin_step()` invalidates scratch tensors from the previous step, so cross-step state must live in `ctx.alloc_persistent(...)` or `ctx.from_host_*`.
- **Keep `Engine` alive while tensors/regions are live**: `PinnedModule`, `StreamedBlocks`, and `StepCtx` retain `Arc<Engine>` internally so drop ordering cannot tear down the CUDA context before GPU buffers or weight regions are released.
