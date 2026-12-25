# Architecture

Engine (`cozy machine serve` on a pod, or in-process inside Calcifer locally) owns the API, execution journal,
node scheduling (`Engine::NodeScheduler`) and executor supervision. Built-in Strassen and native LLM models
plus sandboxed `.wasm` plugins (`cozy-wasm-host`) run in native Rust `cozy-runtime` executors
(`cozy __cozy_runtime`). TensorFS is a library embedded in Engine (`StoreWriter`, sole local store writer)
and opened read-only inside Runtime; it is not a separate daemon. Engine has no CUDA context: executors own
device contexts, digest-pinned Strassen kernel sidecars, and single-authority `varena::GpuMemoryManager`
allocators (weights, fixed-VA scratch arenas, persistent pools, and graph pools). Engine reads GPU availability
and ends an idle executor when a core's ask for memory went unanswered; it owns no GPU chunks, lease listener,
page-revocation policy or shared derived-weight cache.

Model loading spans storage, host memory budgets and executor GPU memory:

| Representation | Engine's responsibility | Runtime's responsibility |
| --- | --- | --- |
| Stored weight bytes and metadata | Use TensorFS `StoreWriter` to acquire/retain manifests, headers, assets and tensor objects; register durable read-only worker leases; bind available data to the selected model components | Open verified `.cozytensors` checkpoints read-only, inspect canonical `ExecLayout` headers, and construct native Rust Strassen / `qwen-lm` model sessions |
| Shared host memory & staging | Coordinate node-wide `HostMemoryBudget` across downloads, decompression, and worker pinned host staging | Read verified checkpoint chunks through TensorFS and manage pinned host staging within `PinnedHostBudget` |
| GPU-resident tensor storage | Schedule with `Engine::NodeScheduler` and GPU permits; offload whole idle executors; retain measurements and observe exact process exit | Allocate all GPU memory through `varena::GpuMemoryManager` (zero raw `cudaMalloc`), stream/dedup weight slabs via `ChunkSlabPool`, manage CUDA graphs, and trim via 4-rung `reclaim()` |

Separate executors never share raw GPU weight allocations across processes. Final Invoke figures update per-GPU
measurement books; they guide placement and host growth, not a second admission queue. A model source carries access to selected weight
bytes, metadata and assets, not just a repository name.

TensorFS `Store::ensure_owned` retains the store claim through live handles and read leases,
coordinates GC pins and excludes outside collectors. Cooperating ordinary processes can
still share its store for reads and writes. Its
[TensorFS storage guide](../../tensorfs/README.md#storage-and-ownership)
describes storage and retention. Engine retains the node-specific sealed memfd cache and
peer/process leases. [Recovery](RECOVERY.md) distinguishes
executor replacement, daemon restart and software activation guarantees.

Plan of record and workstream IDs (A–F):
`~/cozy_v2/outputs/cozy-machine-takeover-20261002/PLAN.md`.

## Process picture

```
Calcifer ──HTTPS (Cozy-Cap)──> api::http ─> runs::Runs
                                                        │
                                                        ▼
                                          service::Service (dispatch policy)
                                           │ journal + supervision: execution::Engine / journal::Journal
                                           │
                          gpu_service::Pool ─> device_executor::DeviceExecutor
                            (retained native `cozy __cozy_runtime` executors per plan:
                             deviceless, one GPU or a multi-GPU Option B gang)
                            memory::Gpu: observed figures + host-pressure events
                            answers model-source, read-grant and deposit requests
                          calls::Calls: child calls and each attempt's weights grant
```

A request is accepted durably (`Engine::submit_public`), then `Service::dispatch_ready` resolves
its immutable generation (`catalog`) and its plan, and starts it on the pool. Every run takes one
path (Start, Load, PrepareRequest, Invoke): a deviceless call (`accelerator=False`, or a
machine without GPUs) on a pooled deviceless executor within CPU room, a GPU call on the GPUs the
pool places it on. Progress, outputs and terminal state are written
by `Engine`; outputs are kept in native custody until the client acknowledges collection. A quiescent
invocation returns its executor and GPU permit before CPU output encoding; the existing managed
worker retains the output spool, codec and generation through durable result custody.

Tenancy: a pod has one owner, a package one publisher, and many users submit. A GPU plan (and so
its executor) is the package's generation, entrypoint, bound models and
group, never the submitter: every submitter of a construction is served by one executor, one
request at a time. Host-cache layouts are shared by every executor on the pod; GPU pages never are.
What belongs to a submitter is in the journal and the API: installations, preparations, runs,
inputs, outputs, triage and controls are read by actor; a run's spool lives only for its call,
and a failure quotes only the stderr its own request wrote.

The HTTPS machine API is the only way in; there is no local control socket. Same-UID package
code is still not sandboxed.

## Module map

| Module | Owns | Main types | Owner |
|---|---|---|---|
| `serve.rs` | `cozy machine serve` / `probe-gpus` commands, the state root's owner lock and store claim, wiring | — | D2 (rental config) |
| `api/server.rs` | The pinned-TLS listener (h2 and http/1.1) and the readiness self-probe | `MachineIdentity`, `serve` | D1 |
| `api/http.rs` | The machine API's Router (`MACHINE-API.md`): auth, refusals as the error envelope, SSE, ranged outputs, object parts | `router`, `Refusal` | H |
| `api/auth.rs` | Admitted keys (a rental's Hub lease) and each open stream's authority | `Authority`, `Keys`, `StreamAuthority` | D1 |
| `stored.rs` | What the journal stores as JSON: model choices, products, a finished run's log | `ModelChoice`, `RunProduct`, `LogPage` | APIM |
| `api/machine_runs.rs` | A run's log as a stream, and what an output-limited grant sees of it | `follow` | G |
| `api/machine_status.rs` | Status: identity and receipt to anyone, the whole machine to a machine cap as it changes | `frame`, `watch` | D2 |
| `api/machine_update.rs` | Runs of `kind: update`: native `cozy` binary (`engine`), Strassen kernel sidecars (`strassen`), dev source builds (`source`), or settings (`gpu_memory_limit`, `mode`); its log is the update's state history | `submit`, `events`, `owns` | D2 |
| `api/capability.rs` | `Cozy-Cap` grants (the Go agent's token) for run outputs and maintenance | `Grant`, `verify`, `mint` | G |
| `runs/sent.rs`, `runs/read.rs` | A run as sent made the machine's own and admitted; a run as its client reads it: state, log, outputs, and what the machine holds for a caller | `Runs::accept`, `Runs::read`, `Log` | D1 |
| `products.rs` | Run output log: `Outputs.publish` custody and `product` events (SET/APPEND, composite parts) | `publish`, `retain`, `document` | G |
| `triage.rs` | One bounded triage bundle per failed attempt, named by its outcome | `TriageRef`, `Facts` | G |
| `hub.rs` | Hub access (th-245): the package catalog read anonymously; models through TensorFS's distribution `Endpoint` under the signer's run capability (`Capability`: per signer and Hub, redeemed for DPoP-bound tokens with the in-memory workload key and renewed while its runs live; cl-675), else anonymously | `Source`, `Catalog`, `Capability`, `workload_key`, `Refusal` | D1 |
| `gateway.rs` | The Hub as executors reach it (cl-675): a loopback endpoint forwarding their reads under their signer's token and a fresh DPoP proof | `url` | D1 |
| `published.rs` | Package and model preparation: releases from the Hub, each model's commit chosen (choice or declared default: the Hub resolves name+release+lane or the hardware to a commit, or a `@sha256:` commit by id) and its header and landed as its structure only, provider-source models via TensorFS `source_model`, held per release and resolution | `Publisher`, `Request`, `Prepared` | D1 |
| `precision.rs` | A header's precision family and GPU names, by the lane rule's table | `Profile`, `Gpus` | D1 |
| `access.rs` | What a call's weights are fetched under: origins and their Hub access (the signer's newest capability, for a private checkpoint by hash), readers' waits (Now) and a warm member's `downloaded` ticket, all ended with the call or its run's cancel | `Fetch` | D1 |
| `adapter.rs` | Caller LoRA adapters as a zero-copy TensorFS component-writer composition | `compose` | D1 |
| `runs.rs` | Run sources and preparation inside a run: accepted at once, install/download as its progress, its capability kept as the signer's newest (`hub::Capability`). A warm run with no entrypoint installs and fetches its choices; one with no code makes provider sources and uploads to its weights destination | `Runs`, `Spec`, `Source` | D1 |
| `objects.rs` | Run objects in the TensorFS store: uploads through `Store::partial`, per signer; what the store must not evict (unfinished runs' objects, held outputs) | `Objects`, `Upload` | D1 |
| `native_executor.rs` | Native Rust executor discovery and dispatch (`cozy __cozy_runtime` for Strassen/LLM models and `.wasm` plugins, isolated `cozy __cozy_wasm_gpu_worker` for custom GPU kernels) | `NativeExecutor`, `ResolvedRuntime` | E |
| `registry.rs` | Runtime self-description registry (`cozy __cozy_runtime --describe` -> `GET /v1/packages`) | `Builtins` | D1 |
| `machine/` | Launch grant, lifetime identity, readiness receipt, idle lifecycle (a rental's release, this computer's exit), supervision, SSH, runtime/sidecar updates (`update.rs`, `local_sidecars.rs`), RC auto-update, peer pairing (`pair.rs`), and the direct player endpoint (`player.rs`) | `Grant`, `Readiness`, `Lifecycle` | D2 |
| `scheduler/` | Zero-CUDA deterministic Option B unified GPU scheduler (`allocate.rs`, `core.rs`, `shell.rs`), WAL event log (`cozy machine replay`), unified gang resize/pause (`W -> 0..K`), and host budget | `Core`, `Event`, `Command`, `plan_allocation` | D2 |
| `catalog.rs` | Immutable package environment generations and their holds | `Catalog`, `Generation`, `HeldGeneration` | D1 |
| `service.rs` | Sole dispatch policy (CPU parallelism, one GPU slot, startup GPU fences) | `Service` | B2 |
| `calls.rs` | Child calls (the seam broker): each call a run, canceled with its parent; each attempt's weights grant | `Calls`, `Caller` | G |
| `execution.rs` | Acceptance, attempt supervision, cancellation, progress coalescing, output custody, reconcile | `Engine` | E |
| `journal.rs` | One global SQLite scheduling/index journal, which alone says where a run stands; what a private run is and made (execution/source/log/product/call/terminal bodies) is rows in the verified workspace's own database (`private_journal.rs`) | `Journal`, `Execution`, `State`, `ProcessBirth` | E; xs-160 private persistence |
| `private_journal.rs` | Context-bound opaque references; payloads as rows of the project's own `objects.sqlite3`, written once and on disk before a durable commit of the journal names them, never with the journal held (`unit`); an earlier build's files move in (`adopt_files`); no plaintext fallback or storage-key handling | private payload codec | xs-160 |
| `private_io.rs` | Actor-bound verified local encrypted-view registry; current/historical read resolution and private input/object store selection | `LocalPrivateStorage` | xs-160 |
| `gpu_service.rs` | Executor pool (degree 0, 1 or n): published package/model mapping, executor retention, request callbacks; GPU groups (a degree-K plan on the first K GPUs, one memory decision per GPU), one call slot per GPU and one-GPU replicas and multi-slot plans | `Pool`, `GpuConfig`, `Plan`, `PlanSlot`, `PlanSource`, `ModelGrant` | B2 (admission, grants), E (spawn/fencing), D1 (published mapping), I (groups, slots) |
| `memory.rs` | Per-GPU measurement books and persisted maxima, inventory/driver observations, every rank's host-growth accounting | `Gpu`, `Figures`, `Peaks`, `Host` | xs-098 |
| `deposits.rs` | Sealed host layouts executors deposit, granted to the next executor of the same weights | `Deposits` | xs-046 B4 |
| `device_executor.rs` | Control seam to the Runtime device executor (its wire types are `executor_api`), per-request output encoding | `DeviceExecutor`, `ExecutorConfig`, `Services` | E |
| `launch_identity.rs` | Native executor command setup, the executor environment seal, the one credential-name rule | `Seal`, `native_command`, `credential_name` | E |
| `process.rs` | Exact process births, kill (scope and group), reaping (`reap_group`); no progress-based termination | `Exact`, `Reaped` | E, I |
| `scope.rs` | Each executor's own scope (cgroup-v2, else an inherited token): kill, count, end; sweep of unclaimed and earlier runs' scopes | `Scope` | E |
| `reclaim.rs` | Self-managing caches: TTL and storage pressure for spools, logs, collected results, generations | `Disk`, `Swept`, `sweep` | E |
| `child_launcher.rs` | Pool-owned spawn thread (PDEATHSIG follows the creating thread) | `ChildLauncher` | E |
| `os.rs` | memfd, seals, peer credentials (`SO_PEERPIDFD`, `pidfd_open` fallback), pidfd exit | — | E |
| `seam.rs` | Length-prefixed frames of the executor seam | `read_body`, `write_body` | E |
| `boundary_json.rs` | Strict JSON parse (no duplicate keys) for boundary records | — | D1 |


## Local encrypted project execution

Optional `Invocation.local_private` selects a verified encrypted project view for private run objects, staging, custody, triage and journal payloads. Public model weights remain in the machine store. Parent/child scope is immutable. Closed scopes defer/reject private work and never select the global store as a fallback; ordinary work continues unchanged.

The numeric execution IDs, root ordering, process births, GPU degree/width and waiting/state indexes stay in the one global journal, and only there (`journal::STANDS`): a change of them alone writes nothing to the project. An encrypted project's path is a digest in it. There is no per-project Engine, scheduler, pool or GPU admission queue. Full private Execution JSON and opaque body records are rows of the project's own `.vault-machine/objects.sqlite3`, each written once under a new name; those of one durable transition are on disk, by one flush, before its global SQLite reference commits, so a failed commit cannot overwrite the prior revision. A routine transition flushes neither, and where a power loss kept its row but not its payload, the run is read from its last payload, standing where its row says. Reference context is verified on read, and the filesystem provider authenticates encrypted backing bytes. No plaintext-content checksum is exposed in a private payload pointer.

Private local-source installation/preparation/cache metadata is namespaced so it cannot replace ordinary published-package state. Scope close first refuses unfinished work, reaps the scope's idle executor handles, releases scoped store retention and then revokes the verified registry entry. Historical descriptors resolve by stable project ID to the current verified view after move/rekey, while new admissions must prove the current mounted generation.

## Contracts

Runtime reads and writes weights directly through public TensorFS in the shared store
sealed as `TENSORFS_HOME`. Engine passes immutable source references, declared output byte
bounds, actor/operation identity and destination. Optional `tensorfs` connection settings
carry an endpoint, an already supplied token and optional CA data; Engine does not acquire
credentials. Supplied tokens remain in the request's memory context and diagnostics redact them.

Runtime owns keyed Writer replay, local checkpoint commit and ordinary upload. Engine has
no weights writer/source/fetch channel server or derived-output transaction journal. It records
the checkpoint reference Runtime reports; failed uploads leave Runtime's local commit available.

- [Durable execution](DURABLE-EXECUTION.md): journal states, acceptance, cancellation, custody.
- [Recovery](RECOVERY.md): executor and daemon lifetimes, update publication and rollback.
- [Front door](FRONT-DOOR.md): the listener, TLS identity, install.
- [GPU service](GPU-SERVICE.md): GPU pool, config, launch.

## Build

```sh
export CARGO_TARGET_DIR=~/cozy/.cargo-target/engine
L=~/cozy_v2/outputs/cozy-machine-takeover-20261002/locks
flock $L/rust-build.lock nice -n 19 cargo clippy --all-targets -j 2 -- -D warnings
```
