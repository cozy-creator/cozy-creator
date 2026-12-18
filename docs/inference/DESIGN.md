# Greenfield design

[Overview](README.md) · [Evidence](AUDIT.md) · [General memory planner](PLANNING.md) · [Migration](MIGRATION.md)

## Start with the promise to a model author

A model must run from an ordinary Rust application using Strassen. It should also run unchanged on a Cozy worker. No Python interpreter, Torch runtime, CUDA pointer, scheduler lock, or executor IPC type should appear in a model crate. Keep native Rust control flow and allow an application to use tensors eagerly without a queue.

I compared three interfaces against Klein generation, audio and video denoising, and interactive decoding.

| Interface | What the author writes | Leverage and locality | Cost |
| --- | --- | --- | --- |
| Whole program | `lower(inputs) -> Program` | Very deep compiler interface. Whole-program liveness and capture decisions stay together. | Requires expressing samplers, data-dependent routing, and changing shapes in a new language. An opaque escape hatch loses the planning advantage. |
| Explicit execution intervals | `options(caps)` and `advance(state, lease)` | Highly flexible for irregular models, staged execution and token batches. | Authors can again disagree about resources and when an interval is safe to pause. |
| Typed steps | `prepare`, `step` and `finish` in Rust | A shared driver handles cancellation, replay and transfers. Model changes stay near the math. | Requires a deliberate representation of dynamic work and safe points. |

**Choose typed steps with a small internal plan for each repeatable region.** Use the explicit interval approach inside the driver for dynamic phases. Restrict graph lowering to repeatable tensor operations. A whole-program compiler is unnecessary for a queue, an image encoder or a video sampler.

## Proposed modules

```text
Client / project owner     input semantics, credentials, outputs, durable project run
        │ accepted request, scoped attempt, immutable data references
        ▼
Engine, CPU only           one machine queue, concrete device choices, fairness
        │ prepare / commit / release a particular placement
        ▼
Runtime, one node daemon   GPU workers, device and host budgets, attempt lifecycle
        │ runs a model using the same interface as an embedded Rust caller
        ▼
Model crate ──► Strassen   tensor ops, typed steps, liveness, collectives, replay
                    ├──► TensorFS     verified immutable sources and selected ranges
                    ├──► Varena       addresses, mappings, pins, transfers, fences
                    └──► kernels      capability, workspace, preparation and launch
```

Arrows show calls or requests. Engine never calls CUDA. Strassen never imports Engine, a project format, or model family names. Runtime registers compiled model factories and adapts wire messages. The same Strassen program can run with a local grant provided by an embedded caller. The grant accounts for only that caller's resources. A local invocation inside Creator still goes through machine admission.

| Single writer | Owns | Must never have to infer |
| --- | --- | --- |
| Model | Semantics, accepted inputs, math, reference roles, schedule, legal quality choices | Free VRAM, volunteer GPUs, eviction order |
| Strassen | Physical operation plan, tensor lifetimes, rank partition, replay bindings | Project policy, whether an idle GPU may be borrowed |
| Engine | Which project run goes next and which exact GPU identities it can use | Free bytes from process names, warm state from a prior plan |
| Runtime memory authority | Effective capacity, committed grants, donor ordering, budgeted opportunistic cache | Intent from a filename, shapes from a family slug |
| Varena | Mapping and safe reuse within the grant | Queue priority, which job to evict |
| TensorFS | Content identity, encoding and availability | Performance policy, what counts as a completed step |
| Kernel module | Feasible implementations and resource requirements for a typed operation | Which numerical changes the user permits |

Rust math, planner and queue policy are in-process modules. Test through their interfaces. Exercise the local TensorFS store with real small files. Local sockets and remote Cozy workers are owned transport adapters. Vendor libraries and GPU drivers are external dependencies. Only real device tests qualify them. Keep these seams where implementations actually vary.

## 1 · Writing FLUX.3 Klein

The following is interface pseudocode. It illustrates an ordinary author path, including where dynamic text length becomes known.

```rust
impl Diffusion for Klein {
    type Inputs = KleinInputs;
    type State = KleinState;
    type Output = Latents;

    fn load(w: &mut Weights, cfg: &Config) -> Result<Self> {
        Ok(Self {
            embed: w.shared("embed", Embed::load)?,
            modes: Modes::load(w, cfg)?,
            joint: w.blocks("single_transformer_blocks", cfg.joint, Block::load)?,
            out: w.shared("out", OutputProjection::load)?,
        })
    }

    fn prepare(&self, p: &mut Prepare, x: KleinInputs) -> Result<Schedule<KleinState>> {
        let seq = x.image.rows() + x.references.rows() + x.text.rows();
        let state = KleinState::allocate(p, x, seq)?;
        p.repeat(state, self.sampler.steps())
    }

    fn step(&self, s: &mut Step, x: &mut KleinState) -> Result<()> {
        self.modes.condition(s, x)?;
        s.blocks(&self.joint, x.joint_inputs(), |cx, layer, inputs| {
            layer.forward(cx, inputs)
        })?;
        self.sampler.update(s, &self.out, x)
    }

    fn finish(&self, x: KleinState) -> Result<Latents> { Ok(x.latents) }
}
```

A block uses ordinary typed tensor views, layers, attention, and shape-checked operations. `Diffusion` is a convenience adapter over a general phase driver. Single-pass models use a single phase. Autoregressive models advance by a bounded token batch with KV state carried between intervals. Video uses conditioning, repeated denoising, gather and decode phases. Kernels can be registered through the native extension interface. Authors should never reimplement a stream barrier to add a model.

**One description of work.** Operations have a shape/layout rule, allowed aliases, precision, workspace and implementation choices. When a repeatable region is prepared, the driver runs its tensor-building code against descriptors, records operations and derives sizes and lifetimes. Execution consumes that prepared region directly. For data-dependent branches, author explicit alternatives or end the region, resolve the value and prepare the next region. Keep side effects, random draws and host reads out of planning. Use explicit state and random counters at the step interface. Unsupported dynamic regions run eagerly with bounded allocations.

**Two points in time.** Before tokenization, Engine can quote a range and prepare immutable weights. After actual text, references, padding, geometry, adapters and effective precision are known, Runtime binds an exact plan before committing the expensive phase. A changed request revision invalidates the quote. A bound shape outside the quote triggers a new placement or a queue wait. Never truncate conditioning to make a quote true.

**The deletion test.** A new model adds a crate and one registration. Deleting its registration removes its entrypoints, capability advertisement, schema and input interpretation together. The runtime may keep small transport adapters. Remove per-family yield plumbing, graph-slot numbers, estimated activation formulas, and matching family lists from the common worker.

## 2 · Plan, bind and execute

Separate three kinds of state.

| Object | Can be shared | Contains |
| --- | --- | --- |
| Prepared region | Across compatible invocations | Shape-specialized operations, legal variants, collective schedule, relative lifetimes and safe boundaries. No live addresses. |
| Bound region | Only while the owning device set, context and leases are valid | Selected implementation, packed weight ranges, address bindings, scratch offsets, streams, events and optional graph executables. |
| Attempt | Within one project run attempt | Inputs, output staging, seed and random counter, committed step, cancellation, admission ticket, mutable latents or KV, adapter state. |

Make the immutable plan inspectable. A dry inspection can return candidates and unknowns. A bound inspection returns the selected kernel, exact layout and resource requirements by phase and rank. A completion receipt records what launched, including fallback and replay. Changing a kernel variant that changes storage or workspace requires rebinding before execution.

## 3 · Kernel implementation and build

Keep per-architecture native sidecars and the existing measured selection by hardware, geometry and precision. Retain vendor libraries and pinned upstream kernels when they are the best compatible implementation. Default new custom device code to CUDA C++20. Keep isolated toolchain exceptions for upstream code with a recorded reason. Limit inline PTX to wrappers for specific instructions with an inspected code-generation or measured performance benefit and a portable implementation of the same operation.

A single versioned schema generates C declarations, Rust function types, slot names and per-platform build inputs. Check slot order, calling convention, type widths, version, optional capabilities and sidecar identity. A missing optional implementation is a plan choice. A missing explicitly pinned implementation returns a typed error. A missing required ABI fails loading before any operation.

1. **Enumerate** implementations using the actual architecture, device features, precision contract, layout, alignment, dimensions, rank partition and installed capabilities. Include a reference implementation where supported.
2. **Select** among compatible implementations by measured shape bands and available workspace. Reuse today's catalog. Never benchmark competing kernels during a user render. Keep an exact path. Approximate paths require explicit permission under the selected quality policy.
3. **Prepare** the selected operation with a bounded workspace. Resolve symbols, allocate plans, establish numerical mode and warm libraries before capture. Vendor internal allocations need measured reserve and attribution. Custom launches receive the stream and explicit scratch.
4. **Launch** with matching typed bindings. Record requested, chosen and actual implementation plus a fallback reason. On replay emit the recorded launch identities. Mark a fallback that changes workspace as a replan. An uncertain partially executed launch cannot be blindly retried.

Maintain a portable baseline per supported device class. Promote a specialization only after parity, odd shapes, tails, alignment, workspace, capture/replay and end-to-end time are measured. Keep Linux and Windows build coverage separate. Preserve Metal and CPU implementations for the operations they already support. Capability discovery determines available plans.

## 4 · TensorFS and weight residency

Keep `.cozytensors` and its content-addressed chunk store. Replacing it would discard working validation and deduplication. A file copied twice outside the store has no deduplication guarantee. Measure bytes at the store and at the device separately.

A TensorFS selection pins a snapshot, resolves the transitive set of required chunks and encoding metadata, and returns immutable locations for the phase. The binder validates logical dimensions, dtype, encoding, quantization axes, scales and explicit transformations before packing. It can use encoded bytes directly when the selected kernel accepts them. For conversions, charge source, staging, transformed destination and temporary overlap. A reshape or permutation is named and checked. Keys for derived weights include source digest, transform version, selected layout, quantization and any baked adapter.

Use an asynchronous pipeline with bounded credits for disk reads, host staging, pinned memory and device copies. Coalesce adjacent required ranges. Deduplicate in-flight reads by content plus access scope. Start with one resident block and add lookahead while the next copy can overlap compute and stay within the grant. Shrink lookahead when it displaces the active working set. A consumer waits on its fill event. Eviction joins all last-use events. Failed fills withdraw the mapping and wake every waiter with the same error.

Keep hot immutable weights on a GPU when another request can reuse them. Retain a pinned host copy when its expected reload saving warrants the RAM, then fall back to the verified local store. A private adapter, conditioning, latent, prompt or output stays within its project. TensorFS garbage collection respects retained projects, active reads, resumable transfers and accepted attempts. Bound rebuildable packed caches separately from durable checkpoints. Surface their sizes and reasons for retention.

## 5 · A memory budget that corresponds to executable work

The [general memory planner](PLANNING.md) is independent of model identity. Its inputs are operations, physical layouts, lifetimes and available resources.

Use **one memory authority per node**. Its per-device ledger holds immutable physical capacity, a configurable cap, conservative external-use and driver reserves, committed leases, and revocable cache. Track pageable host memory, pinned host memory, spill space, I/O and copy bandwidth separately. Reconcile against live device readings without subtracting an allocation twice. An active job's own grant stays visible to that job. Unknown capacity calls for a measurement or a wait.

For each permissible strategy, lay out allocations on a timeline of stream dependencies. Count the union of live storage once per physical allocation. Include both sides of copies until their fences complete. Round allocations to actual page and alignment requirements. Find the high-water mark per rank over overlapping intervals. The smallest feasible plan for the **whole set of ranks together** is the capacity requirement. Taking independent minima from incompatible plans can approve a combination that cannot run.

```text
At event e on device d
  live(d,e) = resident weight window + persistent state + scratch and staging
            + collective buffers + active graph and library costs
  peak(d)   = max over e of live(d,e)
  grant(d)  = peak(d) + measured uncertainty reserve

Test all rank grants, pinned and pageable host peaks, and spill capacity together.
Charge shared allocations only once. Keep revocable lookahead separate.
```

Separate three outcomes. A **minimum** comes from simultaneous indivisible operations in a legal plan. A **target** includes additional residency and overlap that improve performance. An **observation** is a measured peak for this configuration. A past high observation can guide a target. Only a defensible lower bound can rule out every permitted plan. A plan that fits the estimate can still encounter device pressure.

**Use Varena as the mechanism.** Retain its stable address reservations, mappings, pins, fences, working pool and checked physical-floor arithmetic. Give each phase a budget and ordered use list. Hide register, fill, reclaim, retry and release behind a scoped use. No model may choose a different family's victim. The worker owns the policy for cross-model donors. Priority for eviction is unstarted prefetch, disposable scratch or graphs that can retire, then unpinned weights with the lowest expected cost to reload. Protect active uses, reserved upcoming work and the only valid copy of mutable state.

**If memory is tight**, follow a bounded, monotone sequence. Every change recomputes the live set.

1. Drop speculative lookahead, reclaim inactive allocations, and reduce the resident window to the smallest workable group. Serialize copies if useful.
2. Select a compatible smaller-workspace implementation. Retire unnecessary graph sets and use eager execution if capture retention costs too much.
3. Select a validated smaller tile or exact attention strategy. Stream KV tiles with a running softmax normalization, or stripe queries and outputs where supported. Check masks, full context, padding, positional encodings, dense/sparse decisions and halo rules. A naive independent attention window changes the output.
4. Consider an eligible wider group, a different worker or explicitly supported CPU/offload implementation. A device with only a few GiB may need real activation partitioning. Weight paging alone can never meet every request.
5. If another job owns the needed capacity, wait with a visible reason. If no permitted plan fits, return the limiting rank, phase, required bytes, available bytes and smallest missing capability. Preserve the original request. Do not silently change precision, model, resolution, frames, references or step count.

On allocation failure before launch, roll back every reservation and retry only a previously untried, smaller feasible plan. On a partial step, resume from the last committed immutable state or restart a clean deterministic attempt if allowed. Preserve sampler history, latents, conditioning identity, adapter, random counter and stage index. Use double buffering only where it fits and account for it. An in-place step with no restorable copy cannot be retried in place. A failed GPU context is poisoned, then drained and replaced. Do not promise recovery from OS process death through an in-process error handler.

## 6 · Capture and replay as a resource lifetime

Reserve a stable address range for weights and persistent buffers. Map physical pages, grant device access, populate, record fill completion and bind a use. Verify visibility again on every remap. CUDA separates mapping from [access control](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html).

| Transition | Required proof |
| --- | --- |
| Eager warmup → capturable | Kernel plans prepared, scratch bounded, rank decisions compatible, no untracked host effects |
| Capture → ready | Every instantiated segment has an owner, valid bindings and a launch dependency. Abort incomplete capture on all affected ranks. |
| Ready → launch | Same device context and executable, validated pointers, layouts, aliases, dynamic slots and contents, current communicator and live pins |
| Launch → reusable | Last consumer on each stream has completed or handed off an explicit event. Never overlap two mutable uses of a bound region. |
| Retire → free | Block new launches, await completion, destroy executable handles, release table indices and then release backing address reservations. |

Build the key from the prepared region and the selected implementation. Include device/context generation, kernel and ABI version, specialization and precision, shape/stride, scratch and binding layout, captured adapter choices, rank ordering and communicator generation. Compare actual binding descriptors on hits. Keep dynamic timesteps, seeds and mutable scalar values in stable buffers with explicit updates. Changing compatible contents at an unchanged address can preserve replay after validation. Remapping a physical page behind the same valid address should avoid needless recapture. A new address, incompatible interpretation or changed collective schedule requires a fresh binding.

A separate generation counter for the physical mapping protects in-flight uses. A graph lease retains the **address contract**. Its active launch retains the **mapped data** through the last-use fence. Where a backend requires lifetime-long physical registration, charge those pins for the entire executable lifetime and retire the graph before reclaim. This distinction makes streaming possible.

Start with eager islands around unsupported operations, host work and collectives. Use [CUDA graph capture](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) only when replay amortizes preparation. Enable captured NCCL after every participant agrees on capture and launch order. NVIDIA requires [consistent collective capture and replay across participants](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html). A single rank cannot privately switch to eager mode halfway through a collective sequence.

## 7 · One machine queue and one committed placement

Keep the CPU-only Engine and one node-wide Runtime with independent per-GPU workers. This preserves the existing owner decision, shared host cache, fast in-process transfers and warm communicators. It also makes process death a common failure domain. Preserve per-device poison latching and drain healthy siblings before planned recycling. A real process crash requires recovery from the project journal. Revisit process isolation only with measured failure cost and a working shared-cache alternative.

**Scheduling identity.** Key a project run by scope and run ID. Key each dispatch by a unique opaque attempt ID, worker incarnation and placement generation. Bind ordered GPU UUIDs to worker-local ordinals on admission. An engine restart reconciles live attempts before reissuing work. Private prompts and inputs remain in project data. The queue sees handles, resource estimates and compatible cache identities.

**Placement protocol.**

1. Engine takes a versioned snapshot of healthy devices, topology, free and reserved capacity, active work, predicted release, compatible warm bytes and measured load rates. It computes concrete alternatives for each eligible run. A single assignment includes devices, rank order, degree, expected start and finish, phase, minimum grant, desired cache and the observations that justified them.
2. Runtime prepares the assignment against live budgets. Acquire the exact set atomically in deterministic order or return a typed reason and refreshed snapshot. Never hold a partial gang while waiting for a different rank. Reserve host requirements in the same transaction. Use one application of the capacity rules for load, prewarm, text encoding, render and interactive borrowing.
3. Engine records and commits the selected attempt. A second commit of the same attempt returns its existing outcome. Release uncommitted preparations on cancellation, explicit revocation or confirmed worker loss. Device leases remain fenced while use is uncertain. The worker validates ownership locally and never silently picks a different range or starts its own competing queue.
4. Charge fairness on actual starts. Recompute after every start, cancellation, release, change of residency or invalid quote. Disjoint prepared assignments can commit concurrently if joint resource and fairness checks hold. Collect a reason for every blocked job. A job-local error cannot stop the rest of the pass.

**Choosing work.** Start with the oldest eight ready candidates per scheduling pass, plus aged, reserved and interactive requests. The window is a tuning parameter. Include an oldest compatible candidate for any device left idle by the window. Preserve existing age and overtake limits initially. A gang reaching a fairness limit reserves its earliest feasible set. Only backfill overlapping devices when a conservative completion and drain estimate fits before the reservation. If estimates are unreliable, avoid such backfill. This adapts [Slurm's backfill scheduling](https://slurm.schedmd.com/sched_config.html) to systems where the duration is estimated and a running generation must finish safely.

For feasible work, predict start plus critical-path loading, compute, communication, gather, decode, and any displaced reload on a protected job. Model overlap with dependencies. Use measured rates by GPU, connection, shape and bytes already in VRAM, host RAM, local storage or absent. Prefer the assignment with the lowest predicted weighted completion time for the window. Penalize missed interactive deadlines and unnecessary GPU-seconds when throughput matters. Hard constraints and reserved turns always win. Use arrival order as the deterministic tie-breaker. With no trustworthy history, choose the oldest feasible job, prefer compatible warm devices and use the existing supported-width policy. Record prediction error. Never hold an idle GPU for an unbounded warm-cache guess.

**Concrete traces** below use illustrative times.

| Situation | Decision |
| --- | --- |
| H3 runs on GPUs 1 and 2. Another ordinary render arrives. | Use compatible idle GPU 0 or 3. Otherwise queue. No interleaving on 1 or 2. |
| GPU 0 is warm in 3 s. A cold GPU 3 needs 11 s of exposed loading. Both compute in 20 s. | Wait for GPU 0 if safe for fairness and the prediction is credible. Expected finish is 23 s on GPU 0 and 31 s on GPU 3. Backfill 3 independently. |
| A four-rank job has a reservation in 12 s. A single-GPU task takes 8 s with a 2 s guard. | It can use a needed GPU for 10 s. A task requiring 14 s waits. A late prediction never authorizes killing active work. |
| Only GPUs 1 and 3 are free. | A contiguous-pair worker cannot place a width-two job. An explicit-set worker can choose them only if supported and worthwhile. |
| Three interactive overtakes have occurred. Two GPUs become free and two more requests arrive. | Start the fourth interactive request, then place the waiting eligible background job. Recheck the cap for the second GPU. |
| Long queue alternates A, B, A, B. Only A is resident. | Group compatible A runs when the saved reload outweighs delay and there is no reserved turn. Explicitly reserve B on reaching the cap. |

**Ulysses.** Generate legal widths per entrypoint from one registration intersected with the actual worker capabilities and device topology. Respect requested degree and current supported widths, including the existing four-card and dedicated text-encoder rules. Start with contiguous sets. Allow arbitrary subsets only after engine, worker and topology tests agree on rank order. Try one wide job and multiple narrower jobs in the same comparison. Replicated weights can dominate a slow link, so the widest job may lose on throughput.

Partition tokens, exchange sequence partitions for head partitions during attention and reverse the exchange afterward, as in [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509). Preserve balanced ragged partitions where supported. Validate video, audio and text masks, offsets, rotary positions, padding and unequal query/key lengths before scheduling. Count replicated weights per rank. The GPUs do not form one pooled memory device. Account separately for rank-zero conditioning and decode, all-to-all staging, gathered outputs and temporary overlap. Release follower devices only once the final needed collective and its stream dependencies have completed. For a later denoise phase, keep or reacquire the group explicitly.

**Interactive admission in priority order**

1. Use a free compatible GPU.
2. For eligible, allowlisted interactive LLM/VLM work, preserve the existing single-render sharing rule on qualifying cards. Require a phase-specific dual grant covering KV growth, both live peaks and a reserve. Do not share a running gang rank or cross an impending decode peak. Use bounded token batches to limit interference. A [CUDA stream priority](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html) is a hint and gives no hard interruption latency or fixed SM quota.
3. Otherwise request cooperative suspension at a declared safe boundary. For a gang, every rank pauses together. Lend a single device only after a fresh grant for that device. When the foreground request finishes, fails or is cancelled, drain it and remove its transient state, reclaim its grant, restore every background mapping and resume together.
4. If no safe point or fit is available, queue with the reason and estimated next opportunity. Never hide reduced quality in an interactive policy.

### The suspension protocol

```text
Running → PauseRequested(epoch) → Draining(step) → Parked(per-device grant)
        → Borrowed → Restoring → Resumed(round committed) → Running
Any state → Cancelling or Failed → Drained → Released
```

Each control and acknowledgement carries the exact attempt, pause epoch and committed step. Require every rank to agree on the same next collective before draining. Keep an immutable outcome for that round until every participant observes it. A normal exit after a completed round cannot change its outcome. An early exit before agreement must wake peers and abort. Preserve the first causal error. Cancellation releases waiters and makes later resumes stale. A lost waiter causes explicit withdrawal and idempotent resume. Reconcile timeouts by checking ownership and progress. Elapsed time alone is not proof of failure.

A parked reply includes the individual device IDs, retained bytes, reusable bytes, fences and resume requirements. If GPU 0 gave up 10 GiB and GPU 1 gave up zero, GPU 1 gets no extra credit. Preserve all non-loaned gang claims. Admit a borrower only when it fits, its grant can be recalled and the original group can recover. A failed restore aborts or replans the group from a valid checkpoint before another collective. Keep the engine responsive during drain by using event-driven transitions.

### Failure and recovery

Journal acceptance, immutable input identities, transitions, ownership and output publication within the project. A lost prepared record is recoverable only from the exact accepted snapshot. Otherwise fail that attempt clearly and continue scanning. A lost or delayed worker reply triggers reconciliation keyed by attempt and incarnation. Never issue competing launches against an unconfirmed lease. Publish completed outputs exactly once using an idempotent project transaction. Retain existing cancellation, private-scope isolation and artifact ownership across retries.
