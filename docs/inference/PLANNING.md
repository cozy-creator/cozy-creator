# One memory planner for every model

[Overview](README.md) · [System design](DESIGN.md) · [Executable Rust example](memory_example.rs)

**The memory planner must work even if every model is renamed.** It should have no family identifier, model enum, file name, image resolution heuristic, or hand-entered `estimated_vram` field in its decision interface. Architecture-specific code describes the actual math. Operation implementations describe the memory needed to execute that math. A common planner derives where the resulting allocations live and how long each must be kept.

## What to remove

Today [`DitArchitecture`](https://github.com/cozy-creator/cozy-creator/blob/5d5257e21de467b649a029dffe9e72dfb62d23f1/crates/strassen/src/models.rs#L154-L176) effectively asks a model to describe its weights, estimate activation bytes and specify a block graph in addition to implementing the forward pass. At the reviewed revision **16 model directories** contain Rust definitions of `estimate_activation_bytes`. The issue is the obligation to keep a second description of the forward pass correct. Moving 16 formulas to a shared file would preserve that obligation.

```sh
git grep -l 'fn estimate_activation_bytes(' 5d5257e21d -- 'crates/models/*/*.rs' | cut -d/ -f3 | sort -u
```

Keep the existing [scoped allocations](https://github.com/cozy-creator/cozy-creator/blob/5d5257e21de467b649a029dffe9e72dfb62d23f1/crates/strassen/src/v1/ctx.rs#L698-L755), [stream scheduling verification](https://github.com/cozy-creator/cozy-creator/blob/5d5257e21de467b649a029dffe9e72dfb62d23f1/crates/strassen/src/graph.rs#L533-L568), [Varena physical floor](https://github.com/cozy-creator/cozy-creator/blob/5d5257e21de467b649a029dffe9e72dfb62d23f1/crates/varena/src/cuda_vmm/declarative.rs#L25-L74) and [adaptive operation concept](https://github.com/cozy-creator/cozy-creator/blob/5d5257e21de467b649a029dffe9e72dfb62d23f1/crates/varena/src/cuda_vmm/declarative.rs#L768-L786). Make the only source of allocation facts the operations that will actually execute. Once each model migrates, delete its peak formula, fixed scratch allowance, manual paging decisions and duplicated block graph. A temporary estimate during migration must have a separate field from a bound requirement.

## The interface

| Input to the planner | Produced by | Examples |
| --- | --- | --- |
| Operation DAG with repeatable regions | Strassen while preparing ordinary Rust tensor code | Linear, attention, concat, sample, copy, gather, decode, KV append |
| Logical values and state | Tensor operations and the model's input semantics | Shape, dtype, strides, storage aliases, recurrence, final use, mutation, replay and checkpoint requirements |
| Equivalent implementations | Registered operations and backends | Exact tiled attention, streamed projection, fused or unfused implementation, supported device and alignment, scratch query, copy dependencies, legal splitting axis |
| Physical sources | TensorFS and the binder | Packed bytes, scales, transformed extent, pinned/copy needs, immutable source for eviction |
| Resource limits | Runtime | Per-device budget, host cap, pinned sublimit, other assignments, workspace and driver reserve, topology |
| User constraints | Request and policy | Resolution and length fixed, precision choices, allowed approximation, latency class, deterministic replay |

The output is a feasible set of **complete** candidate schedules, each with specific operations, layouts, event dependencies, address intervals, phase peaks by resource, predicted exposed copy time and legal pause points. A diagnostic names the largest simultaneously live allocations, their producers and their last consumers. An opaque plan fingerprint supports caching without inspecting model identity. Different models with the same lowered work and compatible bindings should produce the same memory requirements.

### How to derive memory without running a large request first

1. **Prepare shapes on CPU.** Execute the same region builder with descriptor tensors. Infer logical shapes using operation rules. Assign stable storage identities and alias constraints. No device allocations, file materialization, random draws or model-specific VRAM formulas. A branch that reads data becomes a phase boundary.
2. **Bind physical layouts.** Query the selected kernel for the real workspace, choose packed or converted weights, align and round sizes to device constraints. Introduce explicit copy, conversion, collective and graph-storage uses. An opaque vendor implementation must report a defensible bound or use an isolated measured preparation budget. Unknown bytes are never free.
3. **Calculate lifetimes from dependencies.** Start each physical extent at allocation or transfer destination creation. End after the last consuming stream's fence. A view extends its parent's lifetime without adding storage. Two streams with unordered uses must be treated as overlapping unless a wait serializes them. Count a rank-local replica on each GPU. Account for the source and destination during conversion. Pinned host allocations consume the pinned sublimit and the host total.
4. **Pack and verify.** Assign nonoverlapping lifetimes compatible reusable offsets. Keep addresses stable for graph-bound operands. Charge actual physical backing, page rounding, fragmentation, padding and non-reusable extents. A simple live-byte peak is a lower bound until a concrete layout exists. Verify every range and lifetime against that layout. A new alias must never overwrite a later read.
5. **Search bounded alternatives.** Start from the fastest compatible schedule. At the limiting event rank choices by bytes relieved relative to extra transfer or compute. Shrink prefetch, serialize independent phases, change kernel workspace, legally tile, stream immutable weights, rematerialize pure work or place data on host when supported. Re-evaluate the full schedule after each change. Cache successful plans by operation shape, device capabilities, layout and budget class. Validate every cached plan against today's actual grant.
6. **Execute under that grant.** The executor consumes the same bound schedule. Compare planned and observed allocation events. An unplanned growth request exits the region before mutation, requests capacity or replans at a safe boundary. It cannot privately draw from another run's grant. Unexpected allocation failures follow the [recovery rules](DESIGN.md).
7. **Avoid unbounded compilation.** Plan a representative repeated block and its transition states. Reuse the steady-state plan across timesteps or tokens. Resolve real text and reference lengths once ready. For dynamic growth use shape buckets, guaranteed upper bounds per interval or a new phase before growth. A bounded search with no candidate returns `NoPlanFound`. Only a proven minimum exceeding available physical capacity justifies `Impossible`. Distinguish both from `TemporarilyBusy`.

### Same mechanism, different work

| Work | Semantic input | What the planner derives |
| --- | --- | --- |
| Image diffusion | Joint image, text and reference operations plus sampler state | A residual stays live while an intermediate is allocated. The program's actual token counts determine all four sizes. |
| Audio/video diffusion | A repeated region with partitioned axes, synchronized collectives and a later gather | Each rank has different live ranges. Rank zero retains gathered tensors into decode. Replicas, staging and the gather do not automatically shrink with sequence length. |
| Autoregressive inference | Token batches append to a persistent KV structure | Charge physical pages once across views and reserve incremental growth before each batch. Shared prefix pages remain immutable. A write needs a private page. |
| MoE | Routing produces an active set before the expert region | Plan after routing or reserve a verified maximum. Bound concurrent expert copies, count transition overlap, retire after last consumer. |
| VAE or upscaler | An operation declares legal spatial or temporal subdivision and required overlap | Choose tile size and concurrency using the same search. A model with global dependencies cannot be tiled by merely slicing its input. |

For a new custom operation the author supplies the shape rule, workspace query, legal aliases and supported execution variants **once for that operation**. If an opaque fused operation hides memory, it must contribute a conservative resource contract before admission. It cannot introduce a family-specific exemption. For an external executor such as a separate LLM process, the adapter must expose reservations and a runtime-enforced upper bound or receive dedicated capacity. Do not assume Strassen can inspect allocations in an opaque process.

## Executable example

The [standalone Rust example](memory_example.rs) implements the accounting core after lowering. It accepts only physical uses and candidate costs. Five tests cover the Klein buffer overlap, video gather and decode, KV views and growth, asymmetric rank feasibility, and invalid or overflowing inputs. All five passed on CPU.

```sh
rustc --edition 2021 --test docs/inference/memory_example.rs -o ./memory-example-test
./memory-example-test
```

The example consumes explicit conservative event intervals. A production binder must derive them from actual operations and stream dependencies, validate alias writes, assign offsets, and enforce physical reservations. The example does not implement CUDA, kernel selection, graph capture, or the full scheduler. It demonstrates that the accounting logic can have zero model-specific branches.

**Acceptance rule.** Add a new model built exclusively from supported operations without editing the planner, the allocation authority or the scheduler. Rename the model and verify the same plan. Change the shape, physical layout or overlap and verify the peak changes for the right reason. Reject new per-family memory tables in review.
