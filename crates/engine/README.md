# Cozy machine

Engine is the Rust library crate embedded in the `cozy` binary (`cozy machine serve` on a pod,
and in-process inside `cozy calcifer` locally) that owns the machine API, execution journal,
scheduling and executor supervision. It uses embedded TensorFS to make selected
model weights and metadata available to Runtime and to fill, retain and release shared CPU weight buffers.
Python cozy-runtime executors run package code, construct models and use their own TensorFS
weight plane for GPU transfers and mappings. TensorFS is a library on both sides, with no
separate daemon.

- Architecture and module owners: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Links TensorFS from this workspace (`crates/tensorfs`).
- Linux 6.5+ (`SO_PEERPIDFD`). Engine has no CUDA context. It can retain GPU allocation
  handles exported by executors; Runtime performs the device operations. The CPU service
  does not load NVML; a configured GPU pool samples it on its GPU sampler threads.

## Build

```sh
cargo build -p engine --locked
cargo clippy -p engine --all-targets -- -D warnings
```

## Release

Engine ships inside the `cozy` binary (`cozy machine serve` on pods, and in-process inside
`cozy calcifer` locally). Use `dev-build.yaml` with `build=cozy` for dev builds.

## Run

```sh
cargo run -p cozy -- machine serve [--rental]
```
