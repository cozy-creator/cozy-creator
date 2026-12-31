# Process replacement and recovery

Engine owns the persistent execution journal and the live node resource decisions. TensorFS
is a library in Engine and in Runtime. Engine can retain stored artifacts, shared CPU weight
buffers and exported GPU allocation handles; Runtime must still construct the model and create
its own CUDA mappings. Replacing an executor, restarting the service, and replacing a rental
have different recovery guarantees.

| Event | Retained state | State that must be reconstructed |
| --- | --- | --- |
| Executor replacement while the service lives | Verified TensorFS disk objects/metadata, Engine-owned store leases, journal and collected outputs | Runtime's Strassen / `qwen-lm` model sessions, `varena::GpuMemoryManager` VMM mappings, CUDA/Metal context, streams, activations and interrupted computation |
| Service or supervisor restart with the same machine root | Machine identity, journal, verified disk objects, package generations, collected outputs and held memos | Host memory cache, GPU residency, leases, executor contexts and in-memory credentials |
| Replacement rental without the same durable storage | Only artifacts and records acknowledged by external custody | Local journal, disk cache, model residency and unfinished computation |

A cached artifact's presence does not mean a model is built or its execution completed. A
replacement Runtime executor can reuse retained buffers/allocations only through their ordinary
validated descriptor and lease protocol, constructing its own model and device mappings.
No interrupted copy, kernel, or inference result is declared complete to make recovery possible.
The control service remains CUDA-free. A service's stop flag is a shutdown request, not proof
that dispatch threads, their store references, or executors have ended. Full process-restart
recovery applies after the old process has actually exited.

After a service restart, reconciliation observes exact process births. A live or unobservably dead
executor leaves its obligation nonterminal; it is not adopted. A starting attempt whose process
has ended is dispatched again at once because no authored work was authorized; if it cannot
start, it fails. A running attempt whose
process has ended fails (canceled, when a cancel was journaled). A quiescent invocation that
returned its executor for CPU output work has no live process obligation. If its CPU owner is
lost before durable output custody, it fails with `output_owner_lost` (or is canceled); the old
executor can be alive and reused, and is neither awaited nor stopped for that invocation.
The interrupted CPU output work is not replayed. Completed outcomes, collected
outputs and held memos remain durable: the same run submitted again finds its finished memoized
calls answered, which is distinct from replaying an interrupted inference. See [durable execution](DURABLE-EXECUTION.md).

## Software updates

An update first prepares its native `cozy` executable (and optional Strassen kernel sidecars) in a
fresh candidate directory. Caller operation IDs identify receipts; they never select filesystem
paths or replace an older candidate's bytes. Activation closes admission, drains accepted work, and
records the rollback target before publishing the new active link. Only after publication is durable
does the update enter `starting`. Readiness of that new service commits `succeeded`. An interrupted
publication rolls back before service startup; an ordinary publication error rolls back while
admission is still closed. A candidate that exits twice before readiness is rolled back by the
stable supervisor. Healthy work is not killed by an update timer. A selected executable or sidecar
that has disappeared is rolled back while activation is pending; it never silently falls back to the
image and reports success.

If readiness succeeds but committing its outcome cannot write durable state, the service remains
available and the update stays nonterminal. Its observer receives `FailedPrecondition` with
`update_commit_blocked` instead of retrying forever or receiving a fabricated failure. Once the
filesystem is repaired, a service restart retries the pending commit. If success was already
durable and only pending-record cleanup failed, observers still see success; cleanup is retried
before the next update or startup.

The stable parent is deliberately not replaced during activation. A later full launch must use
an installed supervisor that supports handing the new boot's readiness key to an activated
service. Updating a service does not repair an already running older supervisor, or make its
original installed executable newer. Launcher maintenance belongs to the launcher owner.

CPU tests cover the filesystem transaction, actual service process replacement, readiness and
rollback. They do not qualify GPU residency recovery or a provider's container restart behavior.
