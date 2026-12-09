# Varena: one authority for a process's GPU memory

Varena ships inside the TensorFS wheel and has no release of its own. It is an original
implementation against the CUDA Driver API. Using it: [PUBLIC-API.md](PUBLIC-API.md) for C, Rust
and Python, [TORCH-OFFLOAD.md](TORCH-OFFLOAD.md) for Diffusers.

## Who decides

One `Device` per GPU holds one table of every byte this process has on the card: weight regions,
working blocks, graph pools and owner caches. Only `reclaim`'s one sequence gives bytes up.

Everyone else allocates, pins for use, declares intent (`plan`, `phase`, legal splits) and reads
stats. The two exceptions act only when the core asks: the owner of a rebuildable cache releases
what it is asked for (`CacheOwner`), and TensorD may end an idle process.

## Rules that never bend

- Never unmap memory a kernel may still use.
- No driver call during capture: allocation and free are metadata on prepared backing.
- Nothing waits on the GIL or a lock its caller holds; no lock is held across a GPU wait.

## Reclaim

`reclaim::acquire(device, need, wait, protect, try_map)` retries `try_map` and walks one order:

1. completed free working pages
2. contentless regions
3. idle graph pools (a remap, no re-read)
4. working frees still running: wait
5. idle peer processes, in no request (physical shortage only)
6. completed idle weights in eviction rank, passing over ones still in use; short of those, waiting for the first of them to finish
7. a context join, for releases with unknown consumers
8. owner caches
9. peer processes (physical shortage only, one last retry on their final answer)
10. idle high-priority regions, once `Yes` has asked owners and peers

`Wait::No` takes completed memory only, `Local` also waits for submitted GPU work, and `Yes` adds
owners and peers under a 2 s budget of last resort. Eviction rank: contentless, prefetched and
unused, unplanned, later phases furthest first, then this phase's used regions most recent first
(those this pass filled before those that stayed through it, so a loop streams the same regions
each pass), then its next use. A planned loop keeps a prefix of its plan: a region it refilled
inside the prefix counts as kept, and the kept go from the prefix's end. A fill ahead takes only
the streamed regions. A plan phase that
ran through last time with no region coming back is a single pass: its used regions rank with the
unplanned, and other phases' loops go after every single pass's.

## The driver's room

The driver allocates on its own: a kernel's code at its first launch, local memory, a library's handle.
Its refusal fails that launch, not an allocation of ours, so no reclaim can answer it. Every map leaves
the room it is still expected to take for this process free, read from the driver at the map: the most
a process running the same model set (its plan's phase shapes) on this card held outside its books,
learned on this machine (`/var/tmp/cozy-varena-<uid>`, kept across boots), less what this process
holds there now. That is NVML's figure for the process less varena's books, or, where NVML can't name
it (a container's nested PID namespace), read from the card: its context and what lies outside its
books now past the least it did. A set this card never ran leaves its context's measured cost. It is
measured as the process comes up, as a plan becomes active and at each request's boundaries, and
learned as each request ends. Between those, what the driver takes beyond our books, read at each map,
comes out of the room: growth is not counted twice. A process coming up asks its peers for it once its context is up,
before Torch's runtime and first stream, where a refusal reaches no one.

Growth follows the code a process runs, not its weights: one model set runs several functions, and a
path's first run loads libraries the others never did. The Runtime names a request's path as it
begins: its function and the names of the inputs it gave (a Qwen Image 2 edit's references reach an
FFT its plain generate never runs). While a request runs a path no request completed in this
process, the room is at least what that path's first completed run grew outside the books on this
card, learned like the set's figure, or the context's cost where none did. Only a completed request teaches that growth. An
LTX-2.5 retake after a text-to-video in one process began with room 0 and its first cuFFT plan was
refused on a full 4090 (var-040). A request's begin makes its room at once, from what is idle and
finished, since a library's first use can come before the request's first map.

Libraries' workspaces are already ours: Torch takes cuFFT's work area (auto-allocation off), cuBLAS's
and cuBLASLt's workspaces and cuDNN's from the current allocator. What is outside is each library's own
data and code at its first use.

When the driver or a library still refuses its own allocation by its out-of-memory code, with varena
having refused nothing, the Runtime asks for the room again (`make_driver_room`: at least the context's
cost, from what is idle and finished) and runs a Runtime-owned pure op once more if anything came free.

The room is soft: it is kept only by evicting what is idle and finished, with no wait, and never fails a
demand. Pages that fit, but not beside it, take what is idle and finished for it (no wait on our own
work, no owner), an idle peer's before our weights, and short of that take the room. One the driver
still refuses goes through the whole order.

A fixed 800 MiB was left before (2x the 391 MiB a cold H3 15 s grew on a 4090, cr-293): 10-13% of
an 8 GB card, kept free by evicting weights. A cold H3 15 s's process held 937-939 MiB outside its books
at its peak on a 5090, of which 552 MiB at its start (context and kernel checks); a warm request grows
nothing.

## Fills

A Region has a `Source`, and only the core calls it. `use` on an absent Region runs it on the caller's
thread, with no lock held and never during capture. One worker per GPU runs it ahead of demand, one
Region at a time: what comes next in the observed order, else the Plan's. Past the one Region a use asked
for, it fills only room already free. Demand stops it, and so does a shortfall, before anything real gives
way. A Source that needs its caller, for the GIL or a GPU kernel, says so in `ahead()` and never runs there.

TensorFS implements `Source`: a Region's page in host RAM, else the store, then its derive. It owns reads
and the page tier. Its decode scratch still comes from here.

## Completion

A free, unpin or replay stamps `(stream, sequence)` with no driver call. Outside capture, `poll`
seals one pooled event per dirty stream and queries them in order. Events are never destroyed, so
a waiter outside every lock holds a valid handle. A stream's owner calls `retire_stream` after
draining it; a release whose consumers are unknown takes a join mark instead.

A per-device gate excludes capture entry. It is held across short driver calls, never a GPU wait.
Lock order: gate, device table, fences, region waits. A producer guard held through a wait keeps
capture out; replay does not block reclaim, because pins and references protect what it uses.

## Working memory

Up to 1 MiB, one-class slabs, every block 512 B aligned. Above that, runs, cut best-fit and merged
when free; up to 64 MiB they share 64 MiB segments. A segment has one VMM handle per 16 MiB, since a
handle comes back only whole: free pages stay mapped until something needs them, and then only those
handles go. Own-stream reuse does no driver work. A run with no room for new pages takes free handles
already mapped, done or freed on its own stream, at a fresh address: the old address keeps mapping
them until its work completes, and `poll` unmaps it then. So a stream never waits on its own frees,
and handles go back to the driver only for room elsewhere (weights, peers, the cap); a split counts
them as room. A plan phase seen looping keeps every segment its
working phases touched: its weights and its own allocations take weights first, and it never waits on
its own frees, so a step makes no driver call for working memory.

A split (`split_select`, `split_begin`) picks the first level that fits
`min(max(C − W, C/4), C − live − pinned)`, whatever is free right now. `C` is the card or its cap,
`W` the phase's weights, `live` the live working bytes and `pinned` the most weights held at once
this request. A level's size is what it was measured asking for, or its nearest measured sibling's
ratio at 125%; a level more than one coarser than every measured one keeps its declaration, unless
a measure scales it higher, so a split goes coarser one measured level at a time. Once a level has measured, one call runs the next coarser one if it never ran and the
card could hold it, since an estimate can stand well over a level that fits. That is once per site
and level per process, whatever comes of it; then the same request picks the same level.

## Graph pools

`vt.graph` prepares a pool, arms a small eager slab for auxiliary streams, and refuses a capture it
did not prepare. Torch's cached library workspaces live in no pool. An owner that keeps nothing in
a pool between replays declares that with `vt.pool_scratch(pool, held)`, which refuses an escaped
alias, and brackets each use with `vt.prepare_pool(pool, 0)` .. `vt.record_pool_stream(pool, stream)`.
Idle declared pools are then unmapped, keeping their addresses and graphs. Undeclared pools stay.
An owner done with a pool, every graph of it reset, says so with `vt.pool_close(pool)`: its pages go
at the next trim once its blocks are free, even after a capture whose end failed.

## Prefetch

A phase with a measure admits a prefetch when `free >= bytes + (last peak - what it already holds)`,
mapped reusable pages covering the gap first. It takes only idle completed memory, and what it
filled and nobody used is evicted first. A phase with no measure yet prefetches only into room
already free beside the `C/4` floor, and evicts nothing.

## Sharing a GPU

Each process takes a row in the GPU's ledger (`crates/varena-ledger`, Linux): one page of atomics.
An asker publishes `want`, each donor thread works out its own share and trims, and the asker
retries the driver. Rows are advisory: a table that cannot open costs donations, never an
allocation. Every participant donates in every mode.

Shared mode also yields to foreign programs. A process holding idle bytes samples the card every
500 ms: `free < H` asks for `2H - free`, where `H` is `max(total/16, 512 MiB)`, and a new foreign
process crossing 256 MiB asks for everything. Prefetch stops until a pass boundary with `2H` free.

## Caps

`vt.set_limit(device, bytes)` makes the card read as a smaller one, the driver's own charge
included.

## One process

Varena state and its CUDA objects belong to one host process. Threads are fine. A fork child is
refused before inherited locks, including raw forks, through a read-only `MADV_WIPEONFORK` page
armed before CUDA. A spawn helper sharing the parent's address space must exec or exit before
calling varena; the default guard doesn't catch one that copies authenticated TLS. The
`strict-pid-guard` Cargo feature checks the real PID on every call instead, and non-Linux targets
and a failed page setup do too.

## Tests

Real runs only: `release-gate/suites/varena/core` through `cozy run`, the model cells in
`release-gate/suites/varena/cells.sh`, and the deliberate faults in `faults.sh`.
