# Designing native inference for Cozy Creator

**Architecture review · 18 December 2026**

[Findings and reproductions](AUDIT.md) · [Greenfield design](DESIGN.md) · [General memory planner](PLANNING.md) · [Implementation order](MIGRATION.md) · [CPU evidence](RESULTS.md) · [Reproduce](reproduce.sh)

**Keep the native stack. Refactor who makes each decision.** A model author should be responsible for the math, input semantics, and the meaning of a completed step. Today a model can also be responsible for arranging graph lifetimes, predicting scratch, coordinating suspension and knowing when a weight plan can be reactivated. Every new model becomes another implementation of those protocols.

The strongest evidence is a real failure in the shared code. In a fresh build of the reviewed commit, Strassen's two-rank pause/resume test returned an unexpected cancellation in **84 of 100** isolated invocations. The last rank to resume can immediately end its loop, overwriting the successful round before a waking rank observes it. A second problem is visible without timing any threads. FLUX.3 Klein can budget **856 MiB** while just four overlapping scratch allocations require **931.5 MiB** for the audited 2048 × 2048 example. Neither result is a measured GPU failure rate.

## The memory planner should know no model names

At this revision, 16 model directories define activation estimates. My proposal removes that obligation. Every tensor operation supplies its shapes, layout and supported implementations. The same planner derives lifetimes, transfer overlap and per-device requirements for diffusion, video, language models and future architectures. See [the planning interface](PLANNING.md) and [the standalone Rust example](memory_example.rs). All five example tests passed.

## What should change

| Area | Current implementation | Proposed owner and invariant |
| --- | --- | --- |
| General Rust library | Strassen offers typed operations and streaming. Models also import hidden internals. | Strassen offers ordinary tensor operations plus a prepared step. Compiling an external model needs only public types. |
| Model crate | A FLUX model, a runtime app, a hand-written estimate, and worker capabilities all describe parts of the same request. | One typed model declaration and a Rust step. A shared driver handles the lifecycle. |
| Kernels | A hardware catalog, runtime policies and separate sidecar builds make different decisions. | One selected implementation determines layout, workspace, graph compatibility and execution telemetry. |
| Graphs and virtual addresses | Recorded blocks and CUDA executable slots live in different objects. | Each executable retains a lease on its bindings until retirement after the last launch. |
| TensorFS | Immutable chunks and explicit encoding metadata already solve the right storage problem. | TensorFS identifies and verifies bytes. One checked binding maps logical shapes to packed device layouts. |
| Memory | The model, loader and server estimate different quantities. Varena already handles difficult residency mechanics. | Strassen calculates live demand. Runtime grants physical capacity. Varena implements mapping, transfer and retirement within the grant. |
| Multi-GPU | Queue ordering, width estimation, allocation and worker lane arbitration can each affect placement. | Engine chooses a concrete device set. The worker accepts that set atomically or reports why it cannot. The same protocol covers background jobs, prewarm and interactive use. |

## What I would ship first

1. Repair the two-rank completion race. Make a committed round observable until every participant acknowledges it. Add a deterministic test that puts a peer to sleep across normal exit.
2. Isolate bad queue entries. Fix fairness at each placement and require a per-device grant before interactive borrowing. Exercise this through the normal machine and worker protocol.
3. Use FLUX.3 Klein to prove that a common model author can drop the manual estimate and scheduling code. Verify with a real allocation trace. Exercise H3 and LTX before making the interface permanent.
4. Move physical binding, graph retirement and kernel provenance behind that interface. Switch one model family at a time. Delete the old decision path at each cutover.

**One design limit matters.** Weight streaming cannot make an arbitrary request fit arbitrary hardware. For the reviewed 15-second H3 geometry, five full-sequence tensors occupy 6.925 GiB before weights or workspace. The goal should be completion at the requested quality whenever there is a viable execution plan, a clear explanation when there is none, and no unhandled allocation failure. Neither lower quality nor fewer frames is an implicit memory policy.

## Review scope

Owner of the review is the Creator inference architecture audit, on branch `codex/inference-design-20261218` based on master `722a51185f833724fecc1eda2f309d38c38ec819`. The implementation reviewed is [rc/0.29.0 at 5d5257e21de467b649a029dffe9e72dfb62d23f1](https://github.com/cozy-creator/cozy-creator/tree/5d5257e21de467b649a029dffe9e72dfb62d23f1). The master documentation base and [release PR 4248](https://github.com/cozy-creator/cozy-creator/pull/4248) have different source trees. All source links below pin the reviewed revision.

The review covers the seven paths above, with detailed examples from FLUX.3 Klein, H3 and LTX. It includes CPU tests and targeted probes. CUDA execution, model quality, sidecar binaries, and throughput on consumer and datacenter hardware remain separate validation work. No production source changes, GPU rentals or private media were involved.
