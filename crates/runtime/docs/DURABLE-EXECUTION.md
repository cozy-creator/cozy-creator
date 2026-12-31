# Durable execution

`journal.rs` is the machine's single SQLite acceptance and transition authority. `execution.rs`
(`Engine`) supervises the pool's attempts over it. Neither schedules, installs or authenticates:
the owner (`service.rs`) admits work and resolves an immutable environment before dispatch.

[Process replacement and recovery](RECOVERY.md) distinguishes retained executor weights from
durable daemon state, and describes the software activation transaction.

## Journal

- `executions.sqlite3` in the state root, in WAL mode. A successful accept is a
  committed receipt. The same file holds installations, preparations, public terminal
  projections, native outputs and submission closures.
- `workspace_id()` is a v4 UUID created once and persisted.
- What waits for the disk (cl-1481): SQLite flushes no commit itself (`platform::durable::sealed::flushed_by`). A mutation someone acts on waits for one flush, made with the journal free and shared with every commit before it (`Engine::with_journal`, `platform::durable::Durable`): a run accepted, authorized to start, canceled or ended, and its public terminal. One that wrote nothing waits only for what isn't on the disk yet. The rest (`with_journal_coalesced`: claim, executor, products, logs, measurements, progress; `with_journal_unwaited`: prepared, a result's data, whose bytes are flushed before the row that names them) is seen at once and kept through any end of the process, and reaches the disk with the next flush. On an ephemeral disk (a pod's overlay) nothing is flushed.
- While the disk refuses the journal (cl-1659), it still takes writes, but for one that begins its log anew, so a stop reaches its run and a project can be locked. But whoever waits for the disk gets an error, until all that it refused is written once more and flushed: until then no run starts, and no end or outcome is told (`Engine::kept_outcome`). What has left memory can't be written again. Then no write is taken before Cozy starts again.
- A top-level run's log lines, calls and measurements are written a moment after they're asked for (`run_table::Records`), so no caller waits for them. `Journal::update_with`, through which every change of a run goes, writes what the run still has there first, so its end can't go ahead of them. While another program holds the journal or its disk is full, they wait in memory, as much of each run as its log takes, and the run's end waits with them. If the machine stops meanwhile, both are gone, and the next start ends the run as one whose machine stopped. What is never written is said in the machine's log.
- After a power loss a run stands at its last flushed transition, or a later one: never accepted and forgotten, never started a second time once it was authorized. `reopened` puts its next revision past every cursor its observers may hold.
- States: `queued`, `starting`, `running`, `completed`, `failed`, `canceled`.
- `Invocation`: `package`, `generation`, `module`, `entrypoint`, `input` (JSON).

## Acceptance

- `accept(key, invocation)`: key 1..512 bytes. Equal retry returns the record. A different
  invocation under the same key is `AlreadyExists`.
- `accept_public(SubmissionContext, invocation)`: context is the verified `actor`, `request_id`,
  `submission_id`, `expected_workspace_id`, authored digests, `publication_authorization_id`
  and optional `preparation_id`. (actor, request) and (actor, submission) are unique. Changed
  bindings fail and never replace accepted work. A `preparation_id` must name a preparation
  whose installation generation equals `invocation.generation`.
- `AdmissionError` (inside `io::Error`): `WorkspaceMismatch`, `BindingConflict`.
- Credentials and grant secrets never enter the context, journal or input. A capture's
  `record_owner` label never selects authority.

## Engine

```rust
let engine = Engine::open(state_root)?;
let record = engine.submit(key, invocation)?;   // committed receipt
engine.cancel(&record.id, actor)?;              // durable actor first, then cooperative Cancel
let open = engine.reconcile()?;                 // no adoption, no replay
let file = engine.open_result(&record.id, 0)?;  // the held file; its length is checked
```

- Every run executes on a pool executor (`gpu_service.rs`, [GPU service](GPU-SERVICE.md)),
  deviceless ones included. `dispatch_managed` claims the record and runs the pool's attempt
  on its own thread; `register_managed` records the executor birth and its stop.
- Scheduler hooks: `ready`, `active`, `nonterminal` (partial indexes). `activity_epoch()` +
  `wait_activity(epoch, wait)` is a process-local wake. The wait bounds observation only.
- `waiting_reason` excludes a queued record from `ready`. `wait_for_environment` sets or clears it.

## Lifecycle

1. `claim`: `queued` -> `starting`, `attempt += 1`.
2. The pool picks or starts an executor and records its birth `(pid, boot_id, start_ticks)`.
3. Commit `running`, then send `Invoke`. A cancel recorded earlier ends the attempt canceled with
   no authored code run.
4. A successful quiescent reply transfers the referenced host output files to the managed
   worker. Its invocation-specific cancellation gate closes, the live process reference is
   cleared, and the session returns to the pool before the GPU permit is released.
5. The same managed worker encodes and takes output custody without a GPU permit, then commits
   one outcome. No extra daemon or postprocessing queue is created.

- Only explicit `cancel` cancels. Disconnect, EOF and submission closure never do. No time-based
  kill: the executor's cooperative cancel is the meter (via the executor control seam in `device_executor.rs`).
- An attempt that stops without a durable `cancel_actor` is `failed`.
- A launch failure or an executor that ends mid-call is `failed` with the reason (and stderr tail).
- Every run ends completed or failed: a queued run this machine cannot start (its environment not
  held, or GPU execution not configured) fails with that reason at once. Nothing is parked to
  wait, and nothing returns to the queue to fail again.

`reconcile` (records not supervised by this process):
- birth alive, or liveness unknown: stays nonterminal;
- `starting` with ended or no recorded birth: back to `queued` with a reason;
- `running` with ended birth: `canceled` if a cancel was journaled, else `failed`, never replayed;
- `running` with a detached process: unfinished CPU output ownership was lost. It becomes
  `canceled` when cancellation was journaled, otherwise `failed` with `output_owner_lost`.
  The historical executor may still live or serve another request; it is not waited on or
  stopped for this old invocation. Neither GPU work nor CPU output work is replayed.

It returns at most 1,024 nonterminal records.

## Progress and revisions

- One in-memory snapshot per supervised execution. Detail is capped at 2 KiB.
  `completed_units` is the attempt's monotone position (Runtime `Telemetry.advance`);
  non-increasing values are dropped. Reads overlay it without writes. Cancel and settlement
  persist it.
- Durable transitions jump past `revision_ceiling`. `running` reserves 2^32 revisions for volatile
  progress and renews on exhaustion. A new owner reports the old ceiling, so cursors never regress.

## Output log (products)

- `run_products(execution, sequence, at_ms, product)` holds each published `RunProduct`.
  Appending is a durable transition: the product's event sequence is that revision, so products
  interleave with state and keep their sequence in the terminal page.
- Only a starting/running execution appends. The terminal page lists the log's products, then
  the result's products the log does not already show, then the outcome.

## Output custody

Host output ownership is separate from a returned executor. The postprocessing object retains
the machine-owned staging spool directly. Returning an executor does not copy or flush output
files: the existing CPU postprocessing validates them and takes durable custody before terminal
commit. A crash before that custody remains an owner-loss failure, with no replay.
The reusable codec retains its generation and an open stderr handle before session return,
so idle executor shutdown cannot invalidate its runtime handles, log or input files.

`output_cancelled` and `output_finished` are machine journal log phases in the same transactions as
accepted cancellation and terminal commit; `gpu_returned` is written once the row says that the process
is detached, by the thread that writes the project's history. Each has a machine `at_ns` timestamp; its log cursor precedes the state snapshot cursor. Remote observers
must compare these machine times, not controller/Hub settlement clocks. `output_finished`
includes custody and the serialized terminal decision, including early cancellation and failure.

Detached output work counts against the service's existing CPU parallelism. Admission checks
fresh occupancy for each offer and again after acquiring a GPU slot. At capacity the current
GPU wave may finish, but no later GPU work is admitted while CPU occupancy exceeds capacity;
there is no unbounded list of waiting encoder threads/spools. Existing family GPU allocations
and child-wait exclusion remain intact.

After the handoff, cancellation can no longer write the old executor's cancel file or mark its
new command's watch. An already-running CPU encoder completes safely; the journal atomically
chooses cancellation instead of publishing success when a cancel was recorded before terminal
commit. This does not promise a fixed cancellation latency for opaque CPU encoders.

After the executor's result, each declared file is opened with `openat(O_NOFOLLOW)` per
component (no absolute, `..` or symlink), checked as a regular file via `O_PATH`, copied to
`results/<id>/`, SHA-256 hashed, made 0400, fsynced and renamed. Every `asset_binding` must name
one held artifact of equal length. This copy is the one read of an output's bytes: nothing before
it re-reads them (the encoders bind lengths) and nothing after re-hashes them (reads, collection).

Reclamation: the postprocessing owner releases its spool (`staging/<id>`)
after encoding/custody and terminal handling. Crash leftovers of settled runs are swept. `results/<id>` is removed when the client releases
retention and the store holds the public products. The caches manage themselves (`reclaim.rs`, at
start and every 10 minutes; no purge verb): crash-leftover spools of settled runs go at once;
logs, collected results, update downloads, generations (last use: `.hold` mtime), compiled kernels
(last read or write), and cached models expire after `TTL` when reclaiming space. A disk is low when no more than
TensorFS's reserve is free (2% of the filesystem within 1 to 10 GiB; `reclaim::Disk`). A low disk
drops a plan that lifts it back above the reserve, or only the store's garbage when nothing
covers that: collected results, settled logs, memoized stages, update downloads, generations idle
for a sweep period, then the fewest least recently used cached models, and compiled kernels last
only if they alone cover what is still missing. Only bytes an unlink frees count: single-link files this
process does not hold open, on the measured filesystem. Never evicted: uncollected results,
journal rows, a generation any run or executor holds (its `.hold` lock) or an installation,
unfinished run or configured package names, a model a live executor, unfinished run or
preparation names, or a kernel namespace a live executor or kernel boot holds (`kernels/.u<uid>.hold`,
shared; the sweep takes it exclusively). On a low disk an executor's compiled kernels go to its
run-scoped JIT directory instead of the persistent store, and a download the disk cannot fit
fails as `machine_disk_full`, one it refuses a write of as `machine_disk_failed`.

Write objects: each verified object gets a TensorFS object root (`roots/objects/<sha>.json`)
before its Write is acknowledged, and a run's references (`run_objects`: its inputs, tree members
and local source; a parent's adopted child results) commit with its acceptance. A project's run
keeps this bookkeeping (uploads, uses, run objects, held memos) and its journal payloads (what a run is and
made, not where it stands: that is in its row of the machine journal alone, `journal::STANDS`) in `<view>/.vault-machine/objects.sqlite3`,
opened once, under its verified scope, and closed with it; the machine journal holds only unscoped runs'. Any program may read that file at any time. While
the project has an unfinished run here, the machine keeps SQLite's lock on writing to it (`sealed::keep`), so that no program comes between
a run and its records; others may write again once the last run has ended and its outcome is written. If one writes as a run is sent, or as a project with
unfinished runs is opened, that is refused as `file_held`, for this project only, and asked again. Earlier builds kept
each payload in a file, `.vault-machine/journal/<id>.blob`: those move in when the engine is first asked for
something of the project (a run, not an unlock), before that request takes the machine journal's lock, and an earlier build can't read
them after that. One that can't be read or decoded stays where it is, named in the engine's log, and costs only the record that names it. `Objects::sweep`
releases a root once no unfinished run (any state but completed, failed or canceled) names it and
nothing used it for the 7-day TTL, or for 10 minutes while the store's disk is low; the store's GC
then takes the bytes. A root written just before a crash ages from its own mtime.

Triage: every run whose executor ended, failed to start or was killed
without writing its own terminal, keeps a bundle (`triage.rs`) before it settles: the reason, which
carries any kill measurement, the process id and the end of its stderr. The outcome's
`reason.detail` is read from it.

Journal: `machine_metadata.journal_format` records the layout (2). A newer journal still opens;
a row this machine cannot decode is skipped (logged) instead of failing every list, and a state
it does not know is `unknown`: listed, never dispatched, settled or overwritten.

Not implemented: same-UID isolation (reads detect mutation), cleanup of orphan `*.pending` files.

## Cancel and submit again

There is no pause. A canceled or failed run is submitted again as a new run. A memoized call's
success is held when that call completes, whatever its root then does, so the new run's finished
calls are answered from the memo and only the rest run. A derivation (weights output) is never
memoized; it replays the committed transaction of the same code and declaration instead.
