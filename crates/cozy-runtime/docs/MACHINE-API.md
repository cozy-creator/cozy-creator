# Machine API

Every client of a machine uses it: Calcifer and the CLI, the Hub (readiness), the browser player
and a run's own child runs. A laptop's machine and a rental's are the same.

**HTTP + JSON** on the machine's one pinned-TLS listener (`api/server.rs`, `api/http.rs`):
control and SSE over HTTP/2, bulk bytes over HTTP/1.1. The routes, bodies and events are
`crates/cozy-runtime/api/openapi.yaml`, written by hand and changed in the same PR as the server
; how each former gRPC call maps
onto them is `~/cozy_v2/tracker/design/machine-http-api.md` §2. In short:

- `GET /v1/status` (identity and readiness receipt without a cap; the whole picture, as SSE on
  change, with one), `POST /v1/keepalive`;
- `POST /v1/runs/batch` (work, admitted as one, each run idempotent on its id per signer),
  `POST /v1/runs` (a machine update only: the one request a controller of another release sends),
  `GET /v1/runs/{id}/events` (SSE after
  `Last-Event-ID`; closing it never cancels), `POST /v1/runs/{id}/cancel`;
- `PUT /v1/upcoming` and `PUT /v1/prepare` (cl-967): the jobs a caller expects to send, nearest first, and what to have ready with
  no job, the likeliest asked next first (cl-1278: a prepare list's items download in its order); each item a function's warm run
  of the machine's own, behind every run, never listed, and in memory only: a caller sends its lists again once a machine is back.
  On a dedicated machine, once its
  weights are here and no call wants a GPU, it loads as its call would (cl-1123), into room no one else's model holds, and yields
  to any call of another model; Status' `ahead[].readiness` says `loading`, `loaded` or `evicted`;
- `GET /v1/runs/{id}/outputs/{output}` (ranged, `ETag` = revision, readable while it grows),
  `GET /v1/logs/{name}`;
- `GET /v1/gpus` (cl-1100, cl-1191): its NVIDIA GPUs' busy share, memory, power against its limit, temperature, clock and what holds
  that back, as SSE, read each second only while someone watches;
- `PUT /v1/objects/sha256:<hex>`: content-addressed parts in any order, side by side, resumable
  from what `POST /v1/objects/held` says is held; verified once whole.

**One browser channel**: WebRTC `cozy/1` (ICE-lite, passive ICE-TCP, DTLS on its own ephemeral cert,
the cap in its hello) serves a run's output log and bytes, live or finished. **One credential**:
`Cozy-Cap` in `authorization`, an authorized key's FIPS 204 ML-DSA-65 grant naming the machine, a scope
(`machine` = every call; `object:<digest>` = selective object download; or `run:<id>`, optionally limited to some outputs) and an expiry.
Refusals are `{"error":{kind, code, message}}`; a run's outcome carries the same typed reasons.
Unknown fields are ignored.

**The machine owns GPU width** (cl-816). A root sent with no count takes, as it starts, its width in
the packing of the whole queue (`api::estimate`) that Calcifer quotes from (cl-967): a lone job runs wide,
several queued jobs one GPU each. Each completed root keeps its compute
(its time running less its waits for a GPU lane, for its calls' weights to download and their executors
to start, and building weights onto GPUs, while no call computed) and its load (executor starts and
builds). Status pushes what a quote needs: the queue with each root's function, size, widths and bytes
still to come, each function's newest 40 runs, idle executors' loaded models, the measured link
(`queue` and `times` only when they changed). A quote is compute, plus its download after those ahead of
it at that link, its install after those ahead of it, and its load unless an idle executor holds it; a
machine with no GPU is quoted for a GPU function, which it runs on its CPU. One whose weights the disk
can't hold has `fits: false`. Jobs a caller places together it sends together, as one batch: every new
run of a batch is journaled in one transaction before any prepares, so the scheduler packs them as the
quote did. A quote reserves nothing; separate callers are settled by the queue.

`RunSpec.gpus` is optional (`run-gpus/1`). Zero lets the machine choose among the GPU groups supported by
all package-code model slots on the machine. A positive value requests exactly that many
GPUs; unsupported operations fail instead of reducing the count. This includes GPU child
calls of a deviceless root, whose explicit count reserves one subset while it runs. Checkpoint identity and weight
lanes never select parallelism. Busy GPUs cause queuing, not a smaller group.

`RunSpec.lane` and `WarmItem.lane` name the main model's lane (a label); children inherit it. The main model is the slot its
package marks `primary`, of alternatives the one the request loads; with none marked, the first that always loads. Empty: the
Hub resolves each slot's commit for its GPU group's compute capabilities and free VRAM (plain lanes only for
a slot whose class takes no encoded leaves, or raw weights), and says why it passed a better lane over (one run
warning each). A model-only upload's lane labels the commit it makes.


## What disappears

- **Prepare and warm-up** are runs (`kind: warm`); uninstall is `kind: remove`.
- **Acknowledge** is deleted. A run's outputs are held, whether or not anything read them, and bound to
  their signer, so a later run may name one by its hash. They go after 7 days unused, or on a disk still low
  after every cache, least recently used first; a run using one, or a read within 10 min, keeps it.
- **Hub access**: released content is read anonymously. A run that names private commits by hash
  or publishes carries a run capability (`tensorfs.token`, with the Hub's `endpoint`, `ca_der`
  and `expires_unix_ms`), never the account's sign-in: see
  [What a machine and a package can reach](#what-a-machine-and-a-package-can-reach). The machine
  keeps the newest per signer and Hub, in memory only, and reads models through TensorFS's
  distribution `Endpoint` under it: runs, warm-set members, prefetches and calls alike. Each
  executor given it on a Load or Invoke hears of every newer one (`capability` over the
  executor control seam), so a call that outlives one still reads and uploads. It presents it only to that Hub's origin. A refused capability ends the run
  `hub_credential_refused`, naming its expiry. If the machine restarts before
  preparation completes, the run prepares again from its spec, which the machine keeps less its
  access; one that came with access waits as `needs_access` (no job to the idle clock) until its
  sender submits the same id and spec again. Started work is never re-run.
- **Names** (th-245): the machine resolves them at the run's Hub. A release (`org/name`, its
  release, or none for the newest this signer holds, else the Hub's newest) installs from the card and locked requirements it reads there
  by name. A model slot is the run's choice, else its declared `default` release (a callee's
  too): `repository` at `release` (none: the newest) in its `lane`, else the commit the Hub picks for
  the hardware (`GET /v1/models/{org}/{name}/resolve`); the commit's tree names its one header.
  `manifest` names a commit (or a header) by hash: one the capability reads, or one the machine
  holds. A weights output the Runtime writes, the machine uploads itself as a commit of the run's
  `weights_destination` in the output's lane. Name
  resolutions and held preparations are kept, so a warm run never waits on a Hub; one older than
  10 minutes is read again in the background by the run that uses it, and an answer that moved
  (a publish, yank or new lane) makes the preparations held under the old one again. There is no
  forget verb.
- **List** is deleted. Status shows live runs; history is the CLI's own records plus a run's events.
- **Update** is a run of `kind: update`. It stages and verifies a software update, activates it at
  measured idle and keeps the known-good install for rollback. The rental keeps its downloaded
  weights; progress and outcome come with the run. The payload carries `{engine, strassen, source,
  cozy, gpu_memory_limit, mode}`: a published `cozy` release version/tag, a staged dev `cozy` binary
  or Strassen kernel sidecar bundle uploaded as an input object, a dev source archive (on dev engines),
  or machine settings. A client that loses the stream across the restart follows the events again
  after its cursor. A target the machine already runs succeeds unchanged at once. An update submitted
  while another runs is queued (`queued`), never refused: it starts when that one ends, after its
  restart too. Artifacts stage at any time. Cancel ends an update before it activates (`canceled`,
  candidate removed, admission reopened); once activating it is refused `cancel_unavailable`.
  Published releases land through the store with stillness detection.
- **Memo, derived retention, forget and prune** become one self-managing cache: TTL plus low-disk
  eviction, delivered entries first, and no verbs.
- **Memo** is the machine's own: a memoized function's success, run directly or as a call, is
  held per signer and answers the same computation (its code, environment with its Runtime build,
  request with files by content, attention choice and models) while the machine holds every file it
  names, so a Runtime update runs it again; the answered run starts
  nothing and its Outcome says `memoized`. A package's own function's code is its closure (its module
  and the modules of its package it imports, as the machine's Runtime reads them), else the
  package's whole source; another package's is its declared operation identity (`memo_basis`). `memo_requires` (its optional `Seed` fields) names parameters a request
  must give to be memoizable; one that omits them runs, is not held, and says why (`unmemoized`).
  The client carries no results; a memo answers where its results are (measured 2026-10-06: no
  cross-machine hit ever in the owner's runs).
- **Jobs** are ordinary calls: any function may write weights outputs, and with a weights
  destination (the requester's repository) the machine pushes them to the Hub and settles the
  publication itself. A writer is never memoized.
- **Child runs** are submitted and canceled by a run through its executor seam, scoped to the
  parent: same records, no number, canceled with the parent, outputs granted to the parent's
  spool. Child outputs reach the parent by the seam, not by output reads.

**Pause/resume** are deleted (Paul, 2026-10-14). A canceled or failed run is submitted again; its
finished memoized calls are answered from the memo (`DURABLE-EXECUTION.md`).

**Activity** (a rental's idle release, `rental-lifetime.md`) is a run queued or running (warm-ups
included), and an explicit keepalive restarts the clock once. An output read or an object upload
restarts it as its bytes move, so a stalled one never holds a rental. Open streams, status and every
other call are not activity: a Calcifer that holds a stream must not bill forever.

## A rental's credential

A pod's environment is public: its provider shows it to any holder of the account's API key, and
RunPod puts one in every pod (xs-157). So it carries only public facts (worker id, ports, Hub origin
and CA, object hosts), never a token, a key or the renter's keys. The machine's credential is its TLS
leaf's key, minted at its first boot under its root (`run/cozy/bootstrap/tls.key`, 0400) and kept
across restarts: a self-signed NIST FIPS 204 ML-DSA-65 X.509 v3 leaf served over pure post-quantum
TLS 1.3 (`MLKEM1024` / `MLKEM768`, zero ECC). Browser WebRTC DTLS (`cozy/1`) uses its own separate
ephemeral DTLS certificate.

- **The Hub pins it** at the address the provider's API reports, never one the pod names: the leaf
  that answers `GET /v1/status` there is the attempt's. Status's `receipt` is the boot's readiness
  facts, unsigned (`readiness.json`), read over that connection.
- **Worker requests are signed** with that key (`X-Cozy-Worker-ID`, `-Time`, `-Signature`; Tensorhub
  `internal/workerauth`): the lease, release and speed report. Nothing is handed over.
- **Whom it admits** comes only from the lease (`GET /v1/worker/rental/authorized-keys`), asked each
  second until the Hub has pinned the machine; the Hub makes the rental ready once it has been read.
  The last answer is kept in `var/lib/cozy/machine/lease.json` (0600), so a restart admits at once.

## What a machine and a package can reach

A machine (a rented pod or this computer's own) never holds the account's sign-in. At the run's
Hub it holds, per signer, one **run capability** (cl-675, AuthKit's workload grant): a JWT the
computer that sent the runs signs offline with its device key at each send (`HubAccess.capability`)
for the machine's **workload key**, a FIPS 204 ML-DSA-65 key Engine makes at its start and holds in memory only
(its thumbprint is `StatusFrame.workload_key`; a capability bound to another key is refused 409
`workload_key_changed`, and Calcifer signs again).

- **Reads**: the closures of the commits this computer's unsettled runs on that machine name by
  hash, where the account may read them (its own, or released). Public releases need none.
- **Writes**: the repositories those runs publish into (their `weights_destination`): blob uploads
  and `POST /v1/models/{org}/{name}/commits` there, nothing else.
- **Refused**: everything else: other commits and repositories, publishing a release, deleting,
  packages, rentals, billing. The Hub answers 403 `capability.operation_forbidden`.
- **Renewal**: Engine redeems it at the Hub's token endpoint (RFC 7523 jwt-bearer, client
  `engine`, with a DPoP proof of the key) for a 15-minute token bound to the key, and again two
  thirds into each while a run it serves is not over, with no further word from the computer. The
  Hub decides every redemption: it refuses once the rental the capability names has ended, and a
  revoked device key ends it too. A capability lasts a day at most.

A package's code runs in an executor, which never holds the key or a Hub token: Engine gives it a
loopback endpoint (GET and HEAD only, with a secret per signer) that forwards its reads to the Hub
with the token and a fresh proof, the Hub's redirects to storage passing straight through. Code
reaches what the machine's runs already reach, no more, and only while Engine runs. A rental's
provider holds what the machine holds.
