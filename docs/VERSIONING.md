# Cozy Creator Pre-`v1.0` Versioning Policy

This document defines the repository-wide versioning and compatibility contract for Cozy Creator while the workspace is in `v0.x` (`0.y.z`).

## Release Semantics

### Patch Releases (`v0.x.0` -> `v0.x.1`)

Patch releases are **strictly non-breaking** across all eight locked API and format surfaces listed below. Patch releases contain bug fixes, performance improvements, security updates, and strictly additive backwards-compatible changes only.

1. **CLI `--json` / NDJSON output** (`crates/cli`): existing JSON keys, enum tags, exit codes, and NDJSON event schemas remain backwards-compatible; new fields are strictly additive.
2. **Calcifer HTTP / SSE API** (`crates/calcifer`, `crates/api`, `web/app/src/api/calcifer.ts`): routes, request/response JSON shapes, and SSE event payloads stay compatible within `0.x.*`.
3. **Engine OpenAPI / SSE API** (`crates/engine`, `crates/engine/api/openapi.yaml`): machine control-plane routes, status payloads, and streaming event envelopes stay compatible within `0.x.*`.
4. **Executor IPC protocol** (`crates/executor-api`): persistent GPU worker RPC framing, request/response schemas, and error codes remain wire-compatible within `0.x.*`.
5. **Project storage (`project.db` / Automerge)** (`crates/project-vault`, `crates/project-mount`): SQLite schemas and Automerge document structures remain readable and writable without breaking existing projects within `0.x.*`.
6. **TensorFS checkpoints (`.cozytensors` / `selection.json`)** (`crates/tensorfs`): CBOR header format, chunk layout, and `selection.json` manifests remain backwards-compatible within `0.x.*`.
7. **CUDA kernel sidecar C-ABI (`libstrassen_kernels_sm*.so`)** (`crates/strassen/src/kernels/abi.rs`; see [KERNEL-ARCHITECTURE.md](KERNEL-ARCHITECTURE.md)): exported symbol signatures and ABI semantics stay frozen within `0.x.*` and are runtime-guarded by `cozy_kernels_abi_version()`.
8. **`strassen` Rust crate API** (`crates/strassen`): the `#![forbid(unsafe_code)]` public crate-root surface (`tensor`, `engine`, `ctx`, `weights`, `nn`, `graph`, `adapter`, `model`, `scheduler`, `prelude`) follows SemVer-compatible patch stability (with `#[non_exhaustive]` on extensible enums/configs). Items under `#[doc(hidden)] strassen::internal` are explicitly excluded and may change at any time.

### Minor Releases (`v0.x` -> `v0.(x+1)`)

Minor releases **may introduce breaking changes** across internal and external APIs as Cozy Creator iterates toward `v1.0`, subject to the N±1 client/worker skew contract below.

Every breaking change in a minor release must:
- Be documented in the release notes / changelog.
- Bump the relevant protocol or ABI version constant (for example, `cozy_kernels_abi_version()` when changing sidecar C-ABI symbols or struct layouts).
- Preserve upgrade safety for persisted user data (`project.db` migrations are strictly additive and forward-versioned).

## Bidirectional N±1 Client ↔ Worker Version Skew

During rolling upgrades, a `calcifer` client on minor release `v0.x` may talk to a remote `engine` worker on `v0.(x+1)` or `v0.(x-1)` (and vice versa). Minor transitions maintain **bidirectional N±1 interoperability** through four mechanisms:

1. **Tolerant-reader JSON**: both `calcifer` and `engine` ignore unknown optional fields when deserializing peer payloads and treat newly introduced fields as optional with safe defaults during the N±1 window.
2. **Explicit `protocol_version` negotiation**: peers advertise their supported protocol version during handshake/status exchange rather than inferring wire behavior from binary semver strings.
3. **Explicit `capabilities` advertisement**: optional features (new model families, quantization lanes, streaming modes, or endpoints) are gated on advertised capability flags so older peers gracefully omit or refuse unsupported options without crashing.
4. **Structured `426 Upgrade Required` refusals**: when a request crosses an incompatible version boundary (for example, N±2 skew or a required capability unavailable on the peer), the server fails loudly with HTTP `426` and a structured JSON refusal naming the mismatched protocol/capability and the minimum required version.

## Development & RC Versions

- An active release-candidate branch (`rc/0.x.0`) carries `0.x.0-dev` in workspace `Cargo.toml` (builds report `0.x.0-dev+g<sha8>`).
- Release cuts stamp plain `0.x.z` tags; freezing an RC advances the branch to the next minor's `-dev` version.
