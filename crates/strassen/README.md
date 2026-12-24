# `strassen`

Rust inference runtime for CUDA (Ampere to Blackwell), with a CPU reference backend for tests. No autograd or training.

A model is a function over `Net` or `Ops`. Strassen records it into an `OpGraph`, plans its memory, checks the schedule, and runs it, streaming weights when they don't fit in VRAM. `docs/DESIGN.md` describes the engine.

- `author`: the API models are written with (`Net`, `Ops`, `Request`, `LocalComputeHost`, `HostNet`) and weight mounting (`CheckpointWeightStore`).
- `exec`: recording, planning, checking and running graphs.
- `engine`: `Engine`, which owns the device, kernel sidecars and process groups.
- `adapter`: LoRA parsing and stacking.
- `diffusion`, `noise`: schedules, solvers, guidance and seeded noise.

The public API is `#![forbid(unsafe_code)]`. CUDA, cuBLASLt, NCCL, Metal and kernel sidecar FFI stays under the `#[doc(hidden)]` `strassen::internal`.

## Running a network on host tensors

```rust
use std::sync::Arc;
use strassen::author::{
    AuthorResult, CheckpointWeightStore, HostNet, HostTensor, OperationId, SafetensorsMountOptions,
};
use strassen::{Engine, SmArch};

fn run(files: &[std::path::PathBuf]) -> AuthorResult<HostTensor> {
    let store = CheckpointWeightStore::new();
    store.mount_safetensors_files("model", files, SafetensorsMountOptions::default())?;
    let engine = Engine::cpu(SmArch::Sm89);
    let net = HostNet::new(engine, Arc::new(store), OperationId::new("example", "run"));

    let x = HostTensor::from_f32(&[1.0; 16], [2, 8])?;
    let (mut out, _) = net.run(&[("x", &x)], None, |net, xs| {
        Ok(vec![net.silu(net.linear_bias("fc", xs[0], 4)?)?])
    })?;
    Ok(out.remove(0))
}
```

On a GPU, build with `--features cuda` and open the engine with `Engine::cuda(EngineConfig::new().with_device(0))`.

## Weights

`CheckpointWeightStore` mounts TensorFS checkpoints (`mount_checkpoint`), `.safetensors` files or directories (`mount_safetensors_files`, `mount_safetensors_dir`) and GGUF files (`mount_gguf_file`). `author::contract` derives the weights a model needs from its `forward()` and reports whether a checkpoint fits.
