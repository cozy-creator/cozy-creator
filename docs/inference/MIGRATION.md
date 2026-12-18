# Implementation order and proof

[Overview](README.md) · [Audit](AUDIT.md) · [Design](DESIGN.md) · [CPU results](RESULTS.md)

Keep the current node daemon, Rust model crates, existing release flow and supported precision choices. The stages below describe proposed engineering work. Each stage should remove one source of disagreement before broadening its scope. Coordinate with current owners of cl-1413, cl-1414, cl-1415, cr-368, cr-396, var-042, xs-262 and xs-269. Recheck which changes have already landed before starting.

## First changes, in order

| Order | Owner and change | Required proof before moving on |
| --- | --- | --- |
| 1 | Strassen. Separate gang outcome from loop membership. Retain explicit abort on a missing rank. Repair the stale symbol assertion and replace the comment scan. | Existing tests pass. Force last-resumer exit while another rank wakes. Force early drop, cancellation, nested request withdrawal, restore error and an immediate second pause. A failed peer always wakes the rest. |
| 2 | Engine. Isolate missing accepted preparation to its run. Consume one assignment at a time against a fairness snapshot. | Two scopes with identical run IDs, one invalid preparation and healthy work behind it. Repeat with normal and cancelled runs. After three overtakes two free devices produce one more overtake and a background start. |
| 3 | Engine, executor protocol and Runtime. Bind pause epoch, affected attempt, rank set, per-GPU reclamation and a separate borrower grant. | Wrong generation, delayed replies, cancelled borrower, zero bytes returned on highest GPU, growing KV and OOM during restore cannot start a second tenant or lose a render. Verify an actual interactive call during two-device H3. |
| 4 | Runtime and models. Unify capabilities, validate linear dimensions and replace subtraction-based gang floors. Correct Klein geometry and scratch estimates now. | Supported degrees agree across app, worker and dispatch under probe success and failure. Real packed layout sizes and high-water usage are covered per rank. Exact-shape and explicit conversion fixtures pass. |
| 5 | Strassen and Varena. Make graph retirement an explicit event-backed operation. | A slot table with two entries sustains many distinct sequential owners. Two simultaneous owners cannot collide. Measure CUDA handle counts and memory after retirement, pressure and repeated remapping. |

Do these targeted repairs independently of the larger restructure. A production fix should include a failing test of intended behavior. The attached investigative probes deliberately describe the old behavior. Reverse those expectations when promoting them into the relevant upstream suites.

## Structural changes

**A. Introduce the public step driver in Strassen.** Use only public Rust types for a small external consumer. A model package owns its typed request, input roles, weight declaration and steps. Keep memory planning [independent of model families](PLANNING.md). First wrap the existing math in an adapter. Run the same model eagerly with and without the driver. Remove the duplicate yield hooks, manual graph IDs and estimates from the migrated model once proven. Leave models still using the old driver untouched.

**B. Prove the vertical slice with Klein.** Include text-only, two ordered references, long padded conditioning, CFG and base/distilled, different prompt lengths, adapter A → B → A, eager → replay → eviction → replay. Compare logical bindings, masks, schedules, random draws and selected intermediate tensors including first divergent layer. Reuse existing TensorFS fixtures. Test images must be authorized public or local fixtures. Preserve identity/pose attribution and reference order through retries.

**C. Add one very different program before freezing the interface.** Use H3's dense/sparse transition, text and audio/video lengths and rank-zero output gathering. Then use LTX's masked and conditioned stages, unequal audio/video sequences, retake and LoRA switching. Prove a token-batch adapter with KV growth and a one-shot encoder. A model that needs a queue handle or raw graph pointer exposes a missing operation on the public interface.

**D. Replace placement calculation.** Introduce one pure function over an immutable machine snapshot. It returns a ranked list of exact assignments and why others were rejected. Use it for quotes, queue simulation and real placement. First compare predicted assignments offline against sanitized recorded sequences. Run shadow decisions without launching duplicate work. Commit through the existing allocation table and worker memory authority. Then remove independent lane re-ranking and worker-level policy choices. Retain local exclusion and cancellation checks.

**E. Consolidate binding and kernels.** Emit one schema describing each kernel entrypoint, signature, precision, layout, capability, workspace function, graph restrictions and provenance. Derive the C and Rust tables and platform build lists. Migrate one attention family through planning, launch, telemetry, parity, memory pressure and replay. Delete its old parallel selection logic before expanding.

**Rollout and rollback.** Route a supported model family to exactly one driver for the lifetime of a project run. Compare to a pinned earlier build under identical inputs before changing the default. Revert a family to the prior validated driver for future attempts if correctness regresses. Never mix two admission owners or transfer a live executable across builds. Negotiate protocol capabilities. Older workers can still run baseline requests and must decline new suspension operations they cannot identify safely.

## Tests that would have caught these failures

| Trigger | Small deterministic check | Required integration evidence |
| --- | --- | --- |
| Scheduler or protocol diff | Replay multi-scope event traces with clock and topology supplied as input. Assert disjoint execution, no partial claims, fairness after each start and no stale acknowledgements. | Real Engine/worker transport. Kill or cancel a borrower in each phase. Surviving work drains exactly once. |
| Weight or model diff | Exact dimensions, legal permutations, normalized metadata, stored vs packed bytes, assigned lifetimes. Include 512 and 1,280 text tokens and odd reference grids. | True cold read, OS-cache warm, retained host and GPU-resident runs. Measure crossing a phase, and admission immediately above and below a known minimum. |
| Device memory or replay diff | Simulate allocation timelines through the public planning interface. Check alias uniqueness, last-use order, overflow, rollback and slot reuse. | Real CUDA maps and last-use events, pinned-host pressure, low VRAM, capture failure, repeated shape changes, exact output after demotion and resume. |
| Kernel or ABI diff | Check types and slot offsets, accepted shapes, current include paths and build flags. Explicitly test both sides of dispatch thresholds such as 2,047/2,048. | Build per supported family. Run executable parity, tail cases, synchronization checks, capture and replay, register/spill review and matched end-to-end measurements. |
| New model or interface diff | Compile an out-of-tree Rust consumer. Check the dependency graph and visibility. No importing hidden modules. | Ordinary local and worker invocation from identical inputs with a real model. Verify output and receipts. |

Run a deterministic affected subset on the **combined merge candidate**. Include the gang, queue, byte accounting, slot and interface checks. Existing full post-merge checks can cover more, including routine Strassen, Varena, model and Runtime CPU suites. Use scheduled hardware and pre-release tests for cases that depend on drivers or topology. Repeating a flaky test until one pass erases a real signal. Record and fix the cause.

## Hardware evidence for a decision

- **Single device.** Include real low-memory consumer cards, 16–32 GiB cards and an 80 GiB or larger reference. Include supported Ampere, Ada and Blackwell variants. Separately label software VRAM caps, Windows builds and Metal coverage. A simulated cap cannot reproduce the physical bus or device.
- **Multiple devices.** Test two and four GPUs on PCIe and a fast interconnect where available, asymmetric free capacity, mixed devices and a busy display GPU. Qualify advertised seven- and eight-rank strategies separately. Include missing NCCL capabilities, ragged partitions and rank failure before and after gather.
- **Inputs.** For H3 use 15 seconds, 362 frames, 1344 × 768, 30 steps and audio. Use short clips only for diagnosis. Match sampler, guidance, conditioning, model revision, dtype, adapter, exact inputs and random state. Include full-length LTX and actual interactive Qwen requests.
- **Throughput.** Compare FIFO, the pinned policy and the proposed scheduler on identical arrival traces. Include alternating models, bursty interactive work, a long waiting gang and partial capacity. Report makespan, useful completions per GPU-hour, time to first foreground token, p50/p95 queue and end-to-end latency, maximum waiting age, missed reservations, cold loads, bytes reloaded, replay ratio and per-device idle reasons. A busy GPU reloading discarded work is wasted capacity.
- **Reproducibility.** Record source and sidecar revision, GPU identity, link type, driver, effective limits, cold/warm distinctions and failures. Start with five interleaved pairs per workload and repeat noisy cases. Report individual samples and uncertainty. Estimate tail latency from large replay traces or realistic traffic. Do not infer p95 reliability from five renders.
- **Correctness.** Require unchanged semantic inputs, reference roles and schedules. For identical deterministic paths compare exact outputs. When changing a numerical implementation, agree on per-operation and end-to-end tolerances before testing. Compare intermediate values and final media against the previous validated path and an appropriate stock implementation. Investigate any missing, duplicated or misordered frame, audio drift or adapter bleed.

## Operational record

A private project keeps the full run record. The scheduler needs only scope-safe identifiers and aggregate metrics. Persist request revision, attempt, placement generation, devices and roles, effective shapes, resource estimates and observed peaks, kernel variants and fallback reasons, graph lifecycle counts, bytes transferred by tier, committed steps, yield epochs and outcomes, and terminal publication state. Reconstruct the decision offline without prompts, paths, keys or user media. Instrumentation itself needs a measured cost budget.

**Definition of success.** No incorrect or duplicate completion, no lease overlap outside an explicit permitted loan, no indefinite starvation with feasible work, no silent quality change, and a recoverable result or a precise capacity failure for every tested pressure case. Require demonstrated improvement on matched workloads before claiming higher throughput or lower latency.
