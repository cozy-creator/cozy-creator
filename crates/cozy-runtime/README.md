# Cozy machine

Engine is the Rust library crate embedded in the `cozy` binary (`cozy machine serve` on a pod,
and in-process inside `cozy calcifer` locally) that owns the machine API, execution journal,
scheduling and executor supervision. It uses embedded TensorFS (`StoreWriter`) to make selected
model weights and metadata available to Runtime and to coordinate durable read-only worker leases
and host memory budgets. Native Rust `gpu-worker` executors (`cozy __gpu_worker` for built-in
Strassen/LLM packages and sandboxed `.wasm` plugins via `cozy-wasm-host`) construct models,
manage GPU memory through `varena::GpuMemoryManager`, and open verified checkpoints read-only
through embedded TensorFS. TensorFS is a library on both sides, with no separate daemon.

- Architecture and module owners: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Links TensorFS from this workspace (`crates/tensorfs`).
- Linux 6.5+ (`SO_PEERPIDFD`). Engine has no CUDA context. It can retain GPU allocation
  handles exported by executors; Runtime performs the device operations. The CPU service
  does not load NVML; a configured GPU pool samples it on its GPU sampler threads.

## Build

```sh
cargo build -p cozy-runtime --locked
cargo clippy -p cozy-runtime --all-targets -- -D warnings
```

## Release

Engine ships inside the `cozy` binary (`cozy machine serve` on pods, and in-process inside
`cozy calcifer` locally). Use `dev-build.yaml` with `build=cozy` for dev builds.

## Run

```sh
cargo run -p cozy -- machine serve [--rental]
```
