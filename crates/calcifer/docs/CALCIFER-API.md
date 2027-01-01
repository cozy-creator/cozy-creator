# Calcifer API

Calcifer is the daemon on every computer that runs cozy. Its HTTP surface is the product: the `cozy` CLI and a
web UI are equal clients of it, and the CLI only parses arguments and prints (cl-716). No client shares a disk with it
(cl-819): a client's files, folders and local code go by content (`PUT /v1/files`), a project is named by its id or name,
and a run's outputs are fetched by their URL. A path a client sends is always one of Calcifer's own computer. Every behaviour a verb
offers is one or more of the calls below. Written by hand and changed in the same PR as the routes
(`crates/calcifer/src/api.rs`, `machines.rs`, `project/mod.rs`); the records are `api::calcifer` (`crates/api`). The CLI
uses them as Rust types; the page uses the same records as TypeScript, `web/app/src/api/calcifer.ts`, which ts-rs writes from
them (`scripts/web-types.sh`, checked in build).

## Clients and discovery

Calcifer listens on `127.0.0.1` only: on `calcifer.port` from `~/.cozy/config.toml` and no other if it's set, else
on 8818 or the next free port, so a page's origin outlives a restart. It holds `$XDG_RUNTIME_DIR/cozy/calcifer.lock` (falling back to `~/.cozy/run/calcifer.lock` when `XDG_RUNTIME_DIR` is unset, on macOS/Windows, or under explicit `COZY_HOME`) and publishes a lock record beside it at `calcifer.lock.holder` (owner-only): `{address, token,
pid, version, started_at_ms}`. A client reads the record for the address and the bearer. The CLI starts Calcifer when none
answers, and restarts it when it runs another cozy than the installed one.

Calcifer's own state is one SQLite file, `~/.cozy/calcifer/state.db` (WAL, owner-only), each change one transaction: runs,
machines and asks, and beside them the projects it opened, your tool list, Render here, what model
headers said, an ask's step after its run (cl-818) and the takes you haven't looked at (cl-928). The JSON files an earlier Calcifer kept these in (`projects.json`,
`sessions.json`, `tools.json`, `here.json`, `checkpoints.json`, `after/`) are imported at its first start and deleted. Blobs stay
files: `files/`, `inputs/`, `machine-logs/`.

Calcifer and the CLI are one binary, but a running Calcifer can be older than a freshly updated CLI. The CLI
reads an answer that shows this as a version skew and never shows it as a bare 404 (`calcifer_client.rs`,
`Client::exchange` and `Client::opened`, behind every `get`, `post`, `delete`, `text` and `watch`):
- from a Calcifer of another version, a route it does not serve (`404 unknown_route`), a request body it cannot
  read (`400 body_invalid`, the CLI's newer shape), or a read's answer without fields the CLI reads: the CLI says
  so, restarts Calcifer on the installed cozy and asks once more. From a Calcifer of the CLI's own version these are
  refused as they are: a restart could not help. If the restarted Calcifer is the same version,
  it refuses with `calcifer_outdated` and the remedy (`cozy update`).
- request fields Calcifer did not read: Calcifer names them in `Cozy-Ignored-Fields`. The ask was carried out
  without them, so it is never sent again; the CLI says so and restarts Calcifer for the next command.
- a write's `2xx` whose answer the CLI can't read: it was carried out, so it is never sent again either
  (`answer_unreadable`); the CLI restarts Calcifer for the next command.

## Security

Who may talk to Calcifer, and why: `tracker/design/calcifer-access.md`. There are no sessions, sign-in links or page tokens;
each request is judged alone (`crates/calcifer/src/loopback.rs`). Every request passes, in order:
1. **Loopback peer** (`not_loopback`).
2. **`Host`** is exactly the listener it reached: `127.0.0.1:<port>`, or `[::1]:<port>` (`host_not_allowed`). `localhost:<port>`
   counts only while Calcifer holds `[::1]:<port>` too, so no other account can answer `localhost` there. A DNS-rebinding page's
   `Host` is its own name, and it's turned away before anything else.
3. **`Origin`**, when present, is `http://<Host>` (`origin_not_allowed`); a WebSocket upgrade must send it. No CORS header is
   ever sent.
4. On `/v1` (media, streams and the dev page's hot reload too): **the peer's OS account** is Calcifer's (`other_user`), by the
   kernel's word for its established socket, read as the connection is accepted (Linux `/proc/net/tcp{,6}`, macOS libproc,
   Windows `GetExtendedTcpTable` and the owning process's token). Then **who sent it**:
   - a browser on Calcifer's own page: `Sec-Fetch-Site: same-origin`. `same-site` (another port), `cross-site` and `none` (a
     URL typed or opened by another program, an agent's browser told to go there, an extension) are refused (`not_own_page`):
     such a URL opens the page's own files, never `/v1`;
   - the hot reload socket (`GET /__cozy_hmr`, dev mode) with its exact `Origin`, for a browser that labels no upgrade;
   - anything that isn't a browser sends no `Sec-Fetch-Site`, and must send the lock record's `Authorization: Bearer <token>`
     (`unauthenticated`). The token is new at every start, lives only in the 0600 lock record, never in argv or the
     environment, and no file route serves it.
5. **Admission**: a stopping Calcifer refuses new mutations (`503 calcifer_stopping`); `POST /v1/down` and reads
   pass.

Every `/v1` answer carries `Content-Security-Policy: sandbox`, so nothing under it (a
package's preview, a project's file) runs script on Calcifer's origin; a run's preview is a raster picture or nothing (no SVG: the page shows previews as blob URLs, which carry its own CSP). There are no
cookies, and nothing of Calcifer's is kept in the browser: a tab outlives a restart. Every `/v1` request is checked against the
kernel's word for its socket's account (`other_user` otherwise). A passphrase or recovery secret leaves the CLI or the page only after
`GET /v1/status`'s `os_user` names their own account (the page's: the one it opened on); otherwise `secret_other_account`, and nothing
is sent. Calcifer runs with umask 077: what it makes is its
account's alone. A result linked from the engine's store has that file's mode (0444), in a project folder that's shut to others.

## Conventions

These hold for every resource. A route that cannot follow one says why in its section.

**Naming.** Paths are `/v1/<resources>[/{id}[/<sub-resource>]]`, plural and kebab-case (`/v1/rental-quotes`).
An action on a resource is a POST to a sub-resource named for it (`/v1/runs/{id}/cancel`,
`/v1/projects/{id}/approve`). JSON fields are snake_case. Ids are strings with a kind prefix (`run-…`,
`project-…`); a run's `number` is its project's, 1 for its first (cl-1075), and is accepted wherever its id is, in that project. A run's `name` is
`KEY-N` (cl-987), its project's key and its number there; it is accepted wherever its id is, in any scope, as is a key the
project had. Every run is a project's (cl-1028): Calcifer's jobs ("Jobs") are no project's runs, have no name, and their id names them. A locked project's keys are in no index of Calcifer's, only its `project.db`, and are
registered again as it opens: its runs' names are unknown here until then (`404 run_not_found`). Times are Unix milliseconds in
fields ending `_ms`, in records and queries alike (`since_ms`); durations end `_s` or `_ms`. Request bodies
ignore unknown fields and name them in `Cozy-Ignored-Fields`.

**Hub.** A call that reads or writes the Hub names it with `hub` in the body, or `?hub=` on GET and DELETE;
absent, Calcifer's configured Hub.

**Creating and long work.** A POST that creates a resource or starts work carries an `Idempotency-Key` header:
one key is one ask, however often it is sent (`409 idempotency_conflict` when a key is reused for another ask).
It answers `202` with the resource as it stands, or `200` when the key had already made it. Work that goes on
after the answer is followed on the resource's events stream; a POST never answers with a stream. Content that
names itself (files by `sha256:`) is written with an idempotent PUT instead.

**Every project write can be sent again.** A POST, PATCH, PUT or DELETE under `/v1/projects/` that carries an
`Idempotency-Key` is done once: the same key and the same ask (method, path and body) again is answered what it was
the first time, with `Idempotent-Replayed: true`, across a restart too, and one still going is waited for. A project's
write keeps its key in its `project.db`, committed in the transaction of its effect, and its answer there or just after
(`PATCH /v1/projects/{id}/view` keeps neither: said twice, it says the same); one whose answer was lost there (Calcifer stopped between) is answered `200 {}`, replayed: it was done once. `POST
/v1/projects` keeps its answer in `state.db`. Each is kept a day. The same key for another ask is `409
idempotency_conflict`. The CLI makes one key per call and the page one per outbox action and ask, so a resent undo steps
once and a resent discard is no `404`.

**Lists.** A list answers an object holding the plural field (`{"runs": [...]}`), newest first, with `limit`
(default 50, at most 1000) and `before` (the last id or number seen) for the next page, and how many more match
(`older`).

**Errors.** Every refusal is one envelope, with the HTTP status its `kind` names:
```json
{"error": {"kind": "not_found", "code": "run_not_found", "message": "…", "remedy": "…", "next": ["cozy run ls"], "cause": "…"}}
```
`kind` is `usage` or `validation` (400), `credential` (401), `forbidden` (403), `not_found` (404), `conflict`
(409), `capacity` (507), `unavailable` (503, but a peer's rate limit stays 429) or `internal` (500). A stated wait,
`retry_after_s`, is also `Retry-After`. `code` is stable and snake_case; `message` is
for people; `remedy`, `next` (commands to run), `cause` (a peer's own code, such as the Hub's) and `metadata`
(that peer's details of its refusal, verbatim) are optional.
A run's or machine's outcome carries the same typed reason.

**Events.** A stream is `GET …/events` (`text/event-stream`). Each event's `data:` is one JSON object tagged by
`"type"` (snake_case), with no `event:` field. A browser reads a stream from `fetch`'s body, as `EventSource` can't send
`Authorization`. A
resumable stream gives each durable event an `id:` and resumes after `Last-Event-ID` or `?starting_after=`
(the same cursor). Durable events come in the order of their numbers, each at most once, so the last `id:` covers all before it. A number can be missing: a newer state of the same thing took its place. A comment keeps the connection alive every 15 s. A stream ends when what it follows has
ended, or when Calcifer stops; a client reconnects from its last `id:`.

**Files.** A file a resource serves answers `GET` and `HEAD` with `Content-Length`, `Content-Type`,
`Accept-Ranges: bytes` and an `ETag`, a single `Range: bytes=…` with `206` and `Content-Range` (`416` when
unsatisfiable, and `200` with the whole file when `If-Range` names anything but its ETag), and `If-None-Match`
naming its ETag with `304`, so a `<video>` seeks it and a browser caches it (`files.rs`, one responder for every
route). `?pieces=true`, a player's request (the page's `Transport.media`), answers each range a megabyte at most, with the true
total in `Content-Range`: a `<video>` asks on from where it ends, so no answer stays open while it plays or pauses. Without it, as
a download resuming, a range comes whole. Each answers `Content-Security-Policy: sandbox`, and `Content-Disposition: inline` for `image/`, `video/`
and `audio/`, else `attachment`: what a run wrote never runs as script in Calcifer's origin. A project's file and a run's
output take `?download=<name>`, the page's right-click Download: `attachment` named `<name>`, with the file's extension when it
ends otherwise (`hei.2` saves `hei.2.png`), and what a file system refuses (`/\:*?"<>|`, control characters) as `_`. What's named by its
own hash (a project's `files/{sha256}.{ext}` and `thumbs/{sha256}`, the page's `/assets/*`) answers `Cache-Control:
private, max-age=31536000, immutable`; everything else, `outputs/{name}` included, `no-store`.

## Resources

### The event stream
`GET /v1/events`: what a client keeps on screen, on one stream. Runs and machines go to every connection. Project changes, canvas rows, history and the render board go to connections holding that project through `PUT /v1/events/{stream}`. There is no backlog: subscribe, confirm the projects held, then read their state. It ends only when Calcifer stops, and a type a client doesn't know is for it to skip.

- `hello {version, stream}`, first. `stream` names this stream for `PUT /v1/events/{stream}`.
- `run.updated {run}`: a run's change, as `GET /v1/runs/{id}` answers it.
- `machine.updated {machine}`: a machine as `GET /v1/machines` lists it, each time it changes. `machine.removed {name}`: it left the list.
- `machine.gpus {name, reading}` (cl-1191): a machine's `GpuUse` that second, only to a stream whose page says `gpus` (`PUT
  /v1/events/{stream}`). While any does, every machine not ended is read once a second; otherwise none is. Nothing of it is kept.
- `project.changed {id, rev, assets?, gone?, head?}`: `assets` names those whose row is another now, all of them read at once by `POST /v1/projects/{id}/read`, and `gone` those no longer there; `head` says something else `GET /v1/projects/{id}?assets=false` holds changed. No `assets`: read the whole project, as a client does at the start and after `resync`. What it costs a client is what changed, whatever the project holds. `rev` is opaque, and changes with each transaction its `project.db` commits, when a file comes to or goes from `files/`. Nothing outside Calcifer writes a project.
- `project.gone {id, path}`: its folder can't be found (deleted, moved, on a drive that's away), told in place of `project.changed` to a stream holding it: `path` is where it was. Nothing of it reads now, so a client asks it nothing more (cl-980). Deleted here (`DELETE /v1/projects/{id}`), every stream hears it.
- `projects.changed`: the index changed, a project renamed or deleted (cl-1097): `GET /v1/projects` again.
- `appearance {appearance}`: how the page looks everywhere changed (`PUT /v1/appearance`, cl-1097).
- `canvas {id, seq, cards: {name: {x, y, w?} | null}}`: the rows of a project's canvas that changed, in the transaction of revision `seq`. A row written with its asset goes with it, so a client that reads the name has its place.
- `board.updated {project, board}`: a project's render, whole (`GET /v1/projects/{id}`'s `board`, below), when more than one job changed: it began or ended, said something, failed of no asset, or a machine or a shot joined it. A client keeps the board with the highest `seq`.
- `job.updated {project, job, seq}`: one job of a project's render, whole, each time it changes; `id` names it for as long as the render goes, and the board has them all. A client reads the board, then keeps what's newer than its `seq`.
- `ahead.updated {project, ahead}`: what a machine is fetching ahead of a project's queued jobs, as it stands now: `{function, machine, run, stage?, done, total, ready?, held_back?}`. The board's `ahead` has them all.
- `history {id, undo?, redo?}`: a project's history moved, an edit, an undo or a redo, and the entries undo and redo would take now, as `GET /v1/projects/{id}/history` lists them.
- `project.vault {id, state}`: a project's protection changed, to every stream: `unlocked`, `locking`, `locked`, `plain`.
- `project.saving {id}`: before a lock, encrypt, decrypt, rotate or a stop closes it, to each page showing it: send what's typed of it
  now, then answer `saved` (below). Not past a deadline: a lapsed view takes no write.
- `resync`: this stream fell behind and goes on: read again what you hold.

Newer services add optional `project.changed.cursor {generation, sequence}` and full project-state `covered` with the same shape.
The opaque generation is fresh per controller process; the sequence is assigned by its project-event publisher, not a database revision.
`covered` is captured before any state read/validation supplying that full response. It never comes from a later cursor and is absent on
head-only, failed or partial/error-derived snapshots. A client can avoid a whole project-state reload only when every whole cause is at
or before its cached full snapshot's covered sequence in the same generation. Named/head deltas still apply; non-project
invalidations, newer/unknown/legacy/generation-mismatched causes, hello/resync and count fallbacks still refresh. A summary or partial
merge cannot promote full-snapshot coverage. Older peers omit or ignore these additive fields and retain ordinary refresh behavior.

`PUT /v1/events/{stream}` `{projects: [id], machines?, gpus?}`: `200 {held: [id], refused: {id: {status, error}}}`, the projects the page on this stream shows now,
each held open while the stream lasts or until a later `PUT` names it no more. At most 64 sorted, distinct IDs are attempted; an ID outside
that bound is not acknowledged. One that can't open keeps its own refusal without dropping the healthy IDs. The reply comes after Reader
installation; a page orders its first project-state GET after its own held acknowledgement. Older services answer `204`, confirming completion
without an authoritative per-ID result. `404
stream_unknown` once the stream has ended: the next stream's `hello` names it. The page sends what all its tabs show, from the tab that
holds the stream, each time that changes.

`POST /v1/events/{stream}/saved` `{project}`: `204`, the page on this stream sent what it typed of `project` after `project.saving`, from
every tab showing it. Calcifer waits for each stream showing the project to say so, or to end, up to 10 s, then closes it anyway.

ACK-capable pages share the stable `cozy-events-presence-v1` Web Lock and BroadcastChannel. An older open page retains its older
coordination cohort during an upgrade, so it cannot strand a new page waiting for an acknowledgement it does not implement. This is a
coordination protocol boundary, not a build/version pin; tab liveness, media/log locks and ordinary browser storage remain shared.

### The page
The web UI, embedded when cozy is built (`crates/calcifer/build.rs`, from `web/app/dist`). It holds no secret, so its files need
only the guard's first three checks, and a link from another app opens it. With `dev = true` and `[calcifer] development_web`,
Calcifer fetches the page's code and hot reload from that local Vite and serves them as its own, for its own account only; the
browser talks to Calcifer alone.
- `GET /`: its `index.html`.
- `GET /assets/{file}`: a file named by its hash, `immutable`; `404 asset_not_found` for any other.

Each answers `Content-Security-Policy: default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' blob: data:;
media-src 'self' blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'` and
`Referrer-Policy: no-referrer`. A build without the page answers `503 page_not_built`, with how to build it.

### Status
- `GET /v1/status`: `{version, os, local_usable, signed_in, heap_bytes, home, os_user}`. `os_user` is the OS account Calcifer runs as (uid, or SID on Windows). `home` is this person's home folder, where the page suggests a first project's folder. `heap_bytes` is what Calcifer's code has allocated and not freed: what it holds, without what its allocator keeps of what was freed, which its resident memory counts too. `os` is `linux`, `macos` or `windows`; `local_usable` is
  whether this computer runs models itself; `signed_in` is whether it holds a valid ML-DSA-65 device key for its Hub, which it answers
  without asking the Hub (`GET /v1/account` does).
- `GET /v1/settings`: `{dev, use_ssh, prompt_enhancer, entries}`, this computer's settings Calcifer holds (`config.toml`). `PATCH` `{key, value}` sets one, or removes it with no `value`; it's written to `config.toml` first.

### Runs
A run is asked for unbound (`RunRequest`); Calcifer resolves its target, binds it against the function's
interface, cuts and stages its files and builds the machine's spec (`crates/calcifer/src/runs`). No client builds
a spec.

- `POST /v1/runs` (`Idempotency-Key`): a `RunRequest`. A run needs a `project`, its id or name, or the folder on this computer holding one: without it `400 not_in_a_project` ("Run this from inside a project folder, or create a project first.", next `cozy new <directory>`), before anything else is done, an unknown one `404 project_unknown`, and its outputs land in that project's `files/`, listed as its runs'; a file it's given joins `files/` at submit, so it can be asked again once what held it is gone. Answers `202` (`200` when the key had made it) with
  `Submitted {run, replay, notes, preparing}`:
  - `target`: one of Calcifer's jobs, `cozy/…` ("Jobs"), which is no project's run; else `[org/]pkg/fn[@release]` (no `@`: the newest release its machine holds that isn't yanked, else the
    Hub's newest, which it installs; a yanked one moves to the newest with a warning; `x/y` is root package x's function y, else account x's package y, but the name of a built-in, or of an earlier package of Cozy's own, is only that package's). A built-in is its machine's own, whatever version that is and
    whatever `@release` says: the run's `target` names the Cozy release it began on, and a refusal by a machine of another version names both (cl-1615).
    With `code`, local code by content (Local code), `target` is the function of it, empty for none named. A target written as a path is `400 target_by_path`.
  - `on` (a list: `local`, a machine, several machines, `any`, `new:<sku>`; `new` naming no card is `400 rental_card_unnamed` everywhere (cl-1548); of several, whichever quotes the soonest finish ("Placement"), and what's named is binding (cl-1861): when none of them can take it, it's refused with why, before anything is sent, `503 machines_unavailable`, `503 machine_no_gpu` (it needs a GPU and the machine has none, cr-760; `503 machine_gpu_unusable`: it has one that Cozy can't use), or for an encrypted project `503 machine_swaps` (a machine that may write its memory to its disk) and `403 encrypted_project_peer_forbidden`, its remedy naming the person's own machines that could; it never goes to another unasked; empty, Calcifer's to say, and no client picks a default: the project's machines (`PUT /v1/projects/{id}/machines`), else where a render's job would go, the set the browser sends for automatic placement, on whichever quotes the soonest finish ("Placement")), `hub`, `gpus` (a count the machine honours; absent, the machine chooses), `lane`, `attention_kernel`, `attention_capture` (dev-only: the Runtime's attention capture spec, JSON), `project`, `warm`
    (a level, instead of running), `agreed` (a `new` run's quote).
  - The payload: `input` (an object) or `input_text` (the same as JSON or YAML text); then `terms` override it (`key=value` typed as declared, `key:=<json>`, `model.<slot>=<ref>`, one
    positional value, input files), `loras` (`[slot=]ref[,strength]`), `files` (`{name?, file}`: an input's
    field path, a label, or none for the declared files) and `fidelities`. A file is a held
    `sha256:<hex>` (`404 file_not_held` when neither Calcifer nor the project holds it), six or more hex digits that start the hash of a file of the
    project, or a path its client sent: `paths` maps each path the request names, as written (`@` before it is allowed), to `{file: "sha256:<hex>"}`, or for a
    folder at a tree input `{tree: "sha256:<hex>"}`, its tree document (`api::tree`), each sent first by `PUT /v1/files`. A tree input also takes a held
    tree document by its `sha256:`. Calcifer reads no client's disk: a path not in `paths` is `404 input_file_absent`. The CLI sends every file a term, `--file` or
    `--input` names that it has, and a folder written as a path; `--input`'s file it reads and sends as `input`, its names relative to it. In a project, a value that mentions a box (`<coast.2>`, `<take3:48-336>`)
    goes through the project's binder, as Render's does: a prompt's references, a slot's file, a range cut here; and `pickup.take=<shot_1.3>`,
    `pickup.out_frame=240`, `pickup.beats_from=7` are Pick up from here.
  - An omitted integer `seed` derives from the key, so a retried key rebuilds the same request. The same key
    again answers the recorded run without binding anything; another request under it is `409`.
  - A value over a limit is no refusal: Runtime clamps a number and cuts text or a list, each in the run's
    `adjustments`. A list of files is: `too_many_files`, or `request_payload_invalid`, says how many it takes, before a file goes.
  - `notes` are what binding said, in order (`info`: a clip cut; `warning`: fields dropped,
    a machine with no GPU). `preparing`: the run is local package preparation; follow it, then send the same request under the same key.
  - A prompt that is rewritten (`rewriter`, else Settings) is rewritten after the answer, which says so in `notes`: the run is recorded with the words as asked and stays queued, `waiting` says so once its machine takes runs, and it's sent when they are rewritten (cl-1578). Its log says by whom, or warns why it goes as asked.
  - A package of one public function runs it when the request gives it something to run with. Refusals name
    the field: `function_unnamed` (with the commands that name one), `callable_unknown`,
    `callable_recipe`, `request_payload_invalid`, `asset_media_type`, `input_segment_invalid`, …. `local_unavailable`
    (`on: local` where this OS runs no models) comes once the target names a function, or at once for local code.
    `machine_unreachable` records nothing: ask again under the same key (the CLI does, five times with backoff, saying
    each); `machine_ending` and `machine_ended` are the Hub's word, and asking again won't help.
- `POST /v1/run-quotes`: a `RunRequest` whose `on` is `new:<sku>`: the price of that card at `gpus` of it (none: one)
  (`RunQuote`), or `null` for one that rents nothing, as Calcifer's own work does. Nothing is rented or recorded.
- `POST /v1/run-estimates?count=` (`Idempotency-Key`): a `RunRequest`, bound as a run is: `RunEstimate {machines, soonest?, notes}`,
  each machine it may go to (its `on`, else the render set) as it quotes it now, soonest finish first, for each of `count` copies
  (1 to 32, default 1) sent at once: `{machine, job, fits, refusal?, width, start_ms?, finish_ms?, prepare_ms, queue_position, basis, ready_ms?}`,
  ms from the answer, `job` the copy; one that can't run there (`fits: false`) says why in `refusal` and has no times. `soonest` is where the run would go, absent when no machine it may go to can run it. A machine on another minor than this cozy quotes nothing
  (a note says so). Nothing is sent, reserved, installed or updated: local code is read as a quote reads it (cl-1115).
- `GET /v1/tools?q=&hub=&project=`: `{tools: [{id, package, function, release, name, label, package_title, makes, description?, local?, fields, workflows?, hidden_in_palette?, pickup?, model?: {slot, default?, family?}}]}`: a model is one with no `function`: its `fields` are what any function takes that its boxes' words lead to, and `workflows` those words; its functions are listed too, `hidden_in_palette`. Installed tools only — `cozy/edit` (Video Timeline, rendered locally with no machine), project local code (when `project` is specified), dev-home checkout overrides (when configured), embedded built-in Strassen and native LLM packages (`api::builtins`), and locally installed `.wasm` packages from `~/.cozy/packages/<sha256>/`. Uninstalled TensorHub catalog packages are never merged here (browse them separately via `GET /v1/tools/browse`). Each tool is a public entrypoint declared in a package's `cozy.package/1` interface (never `quantize`). With `q`, filters installed tools by package name, title, or label.
- `POST /v1/tools/list`: retired (`410 tool_list_retired`); use `POST /v1/packages/install` and `DELETE /v1/packages/installed/{org}/{name}` instead.
- `GET /v1/tools/browse?q=&limit=&hub=` (1–200, 50): `{packages: [{package, release?, summary?, tools, installed?, builtin?, wasm?}], older}`: TensorHub packages that make media, for the separate Browse & Install menu.
- `GET /v1/packages/installed`: `{packages: [{package, name, title, summary?, source: "builtin"|"wasm", runtime?, version, sha256?, size_bytes?, wit_version?, installed_at_ms?, tools, removable}]}`: lists all embedded built-in Strassen/LLM packages and locally installed `.wasm` packages. One whose name has become a package of Cozy's own since is listed without tools and with that as its `summary`: it's only there to be uninstalled.
- `POST /v1/packages/install`: refuses a package whose manifest's `cozy` this cozy doesn't meet (`409 cozy_version_incompatible`, naming what's needed); one that's installed already runs, its tools say it in `lacks_cozy`, and a run of it says so if its module fails, with the host's own words in the reason's `detail`. Otherwise it installs a `.wasm` package from a local `path`, inline `wasm_base64`, or a TensorHub release carrying a `.wasm` artifact into `~/.cozy/packages/<sha256>/` (verifying 64-hex SHA-256, `\0asm` magic, 32 MiB cap, `open_nofollow`, atomic writes), emits `tools.changed`, and returns `InstalledPackage`. Refuses legacy Python-only Hub releases loudly (`422 wasm_artifact_required`) and built-in overwrites (`409 builtin_package_cannot_overwrite`).
- `DELETE /v1/packages/installed/{org}/{name}`: uninstalls a `.wasm` package, garbage-collects `<sha256>/` when unreferenced, and emits `tools.changed`. Loudly refuses built-in packages (`409 builtin_package_cannot_uninstall`).
- `GET /v1/targets?target=&hub=&on=&tree=&at=`: what a run of `target` on that machine calls, resolved as `POST /v1/runs` resolves it; with `tree` and `at`, local code's `code`, `target` its function:
  `{package, function?, release, release_from: asked|installed|latest|local, summary, interface, functions, contract?, request?, rewrites?, next?}`:
  `interface` is the package's `cozy.package/1` interface document. For a local `cozy.package/1` directory, it is read directly from `manifest.json` without executing package code (legacy Python `pyproject.toml`/`uv.lock` sources are refused with `legacy_python_local_code_retired`); `functions` `[{function, description}]` is what a
  person runs of it, with no internal function or recipe. A named function is checked as a run checks it, and `contract` is its contract as people
  read it, `request` its schema; `rewrites` that its prompt is rewritten first, unless Settings or the run say otherwise. `next` names the functions to describe.
- `PUT /v1/files/sha256:<hex>`: the one way a client's file reaches Calcifer, for a run, an import, a model or a machine update to name by its digest. Its
  bytes, which must hash to its name: `201`, or `200` when held, with
  `{digest, length, media_type}`. With `Content-Range: bytes a-b/len`, one part: `204` with `Cozy-Held: a-b,c-d` until it is whole and
  verified, then as above. Parts land in any order, side by side, and what a body carried before it broke is held. A whole `PUT` carries
  its `Content-Length` (`400 file_length_required`); `400 file_digest_mismatch` drops the bytes; `409 file_length_conflict` when it is
  being written at another length. `HEAD`: `200` held whole, else `404`, with `Cozy-Held` either way; a client sends only what it lacks. A held file or part unused for a day
  is dropped, and a `HEAD` that finds it is a use.
- `POST /v1/files/held` `{digests}`: `{held: [{digest, ranges}]}`, what Calcifer holds of each, in the order asked; `ranges` are `[start, end)`,
  `[[0, length]]` once it's held whole and verified (an upload with every byte is verified first). An answer whatever is held, so the page
  asks before each file it sends with nothing in a browser's console; asking is a use, as a `HEAD` is. `POST /v1/project-files/held?project=`
  asks a project's own content store, as `/v1/project-files/{digest}` sends to it. A file is held in one place for a project: its own store,
  else what's held for anyone (`PUT /v1/files`). An import, an apply, a run's inputs and both probes find it the same way.
- `GET /v1/projects/{id}/runs` (`status`, `package`, `machine`, `before`, `limit`): `{runs, older, machine?, unreadable?}`, that project's runs.
  Each run names its `project`, the project's name, and `project_id`. `GET /v1/runs` lists nothing: `400 not_in_a_project` (next
  `cozy run ls --all`), as every run is a project's (cl-1028); Calcifer's jobs are on their machines (`GET /v1/machines`, `jobs`).
- `GET /v1/runs/{id}`: the run. While it waits, `queue_position` (1 is next); while it runs, `progress` with
  `done_fraction`, `bytes_per_s`, `step_steady_ms`, and its time left: `eta_s`, `eta_confidence`, `eta_basis` ("Time left").
  `progress.unit` is empty when it counts steps, and only steps give a first run its time left. `tokens` is a decode's count: its
  `total` is only its cap, so it is no share of the run. Any other, as `slices`, is the share of its stage. A stage in
  a part its scope counts up front (`Segment 2 of 3 / denoise`) is that part's share of the whole in `done_fraction`. Once it ended, its
  results coming here are its `arriving` (bytes, rate, `eta_s`), said each second as `run.arriving`, until they land. While it goes, a warning in its
  log is one of its `warnings` too (`code: log`), and `run.updated` says it. `output_unstored`: this computer's disk refused a
  result, which is fetched again until it's saved. Each output, once it landed, has `url`, the API path that serves it, and `sha256`, and `width`, `height`, `duration_ms` as measured when it landed, where they apply and ffprobe is here. `?detail=full` adds `measurements`, `calls`, `report` (each
  executor's stages, with the time none of them covers if any was measured, its models, kernels, and the most memory in use on each GPU,
  other programs' too) and `request {target, input, seed?, prompt?}`: what it was asked, read-only, each file by its `sha256:` and the models and LoRAs it chose as `models`. `prompt {typed?, rewriter?}` is what `input` doesn't say of its prompt: `typed` the words the person wrote, by field, where `input` holds a rewriter's, and `rewriter` the one they chose for this run (`off`: none). To ask it again, send `target` and `input` with a new key, with the `typed` words in place of the rewriter's and the same `rewriter`.
  A run settled over 30 days ago has dropped `measurements` and each call's, so its `report` is gone. Nothing else
  of a run is ever dropped: its row, `result`, reason, outputs, logs and `calls` stay for good.
- `GET /v1/runs/{id}/events` (`Last-Event-ID` or `?starting_after=`): `run.*`, `output_item.*`, `run.log`,
  `run.call`, and the live `run.progress`, `run.waiting`, `output_text.delta` and `reasoning_text.delta`. It ends after the terminal event once every output
  has landed here or failed to.
- Words a text output makes come as they are made (xs-209): `output_text.delta {attempt, output_index, item_id, delta, byte_offset}` (`item_id` the output's
  name, `<name>/<n>` a list's item), each appended to the last; a follower opening mid-run hears the words so far first. While it runs, its
  record's `text` (`[{output, index, text}]`) holds them, also after Calcifer starts again; its `result` holds them once it ends, as far as they got if it failed or was canceled partway (but for the last 256 bytes or an eighth, if Calcifer itself was killed).
- A run sent again (its machine was lost, its GPU failed) may answer in other words. Both kinds of delta say which `attempt` they are of: a later one begins every item again from byte 0, and what came before it is no part of the answer. An attempt that says the same words goes on from them under the first's number, so a follower hears nothing of it.
- What the model thinks before it answers comes the same way as `reasoning_text.delta {attempt, output_index, item_id, delta, byte_offset}` (cr-445), its `item_id` the answer's and its offsets its own. No record, `text` or `result` holds it, and the project keeps it only while the run goes, to say it again after a restart; but where the answer calls functions, a model reads what it thought again beside what they return, so the result's `items` and a chat box's version keep it with the calls.
- `POST /v1/projects/{id}/openai/responses`: OpenAI's Responses API, for programs that speak it: an SDK whose base URL is the project's address for apps, `http://<Calcifer>/v1/projects/<id>/openai` (Project settings shows it). It needs no key: every check of `/v1` holds there but the bearer, and what an SDK sends as a key is ignored (cl-1485). One ordinary run of
  the function `model` names (`[org/]pkg/fn[@release]`, `:<checkpoint>` its model slot), in that project.
  `input` is a string, one user message, or the whole conversation, oldest first and ending with the user's message. A `user` message has `input_text`, `input_image` and `input_video` (`video_url`) parts, a file as a `data:` URL or `file_id` (`sha256:<hex>`); an earlier answer is an `assistant` message (`output_text` parts), and a `reasoning` item is what was thought before the answer after it, so a response's `output` goes back in `input` as it is. Or `input` is only what's new, and `previous_response_id` the response it goes on from, a stopped one too: its run holds what it was asked and its answer. It must have run in the same project, which is opened for it (`404 previous_response_not_found`). `conversation` and `background` are refused (`unsupported_parameter`). A conversation is the function's `messages`; a function without them refuses one (`conversation_unsupported`). What a program says is plain words, its instructions and prompts too: `<name>` in it mentions no box of the project.
  `instructions` → `system`, `max_output_tokens` → `max_tokens`, `text.format` → `schema` (`json_schema`, or `json_object` for any object), `temperature`, `top_p`, each the model's own when unset; `reasoning.effort` `none` turns `thinking` off, any other on at that `reasoning_effort`. Each request gets a fresh `seed`, so asking again answers anew.
  `tools` of type `function`, also in a `namespace`, are what the model may call; Cozy runs none of them. Its calls are `function_call` items, each said whole when the run ends (`response.output_item.added`, `response.function_call_arguments.delta` and `.done`, `response.output_item.done`), and the conversation goes on with a `function_call_output` for each, by `call_id`, in `input` or after `previous_response_id`. `tool_choice` is `auto`, `none`, `required`, one function, or `allowed_tools`; `parallel_tool_calls: false` holds it to one call. A function's arguments are held to its `parameters`, with two exceptions, whose arguments are as the model wrote them: it says `strict: false`, or it leaves `strict` out and its schema has a rule Cozy can't hold (`pattern`, `oneOf`, `allOf`, `multipleOf` and the like). With `strict: true` such a schema is refused. A call to a function that wasn't offered or allowed is never given as one. A call that can't be read, or is cut off, is given as the words the model wrote. Any other type of tool is refused by name, but web search is left out, as agents list it with every request: the response's `tools` are those the model was given.
  `stream: true` answers the Responses events as they happen (`response.created` … `response.reasoning_text.delta` … `response.output_text.delta` … `response.completed`, `response.incomplete` or `response.failed`), and a client that leaves cancels the run; else the Response once it ends. What the model thinks is a `reasoning` item before its message, never in the answer. An answer cut short is `incomplete`, its `incomplete_details.reason` `max_output_tokens`, `context_length_exceeded`, or `kv_cache` when the GPU had no room for more of it (`retryable`: the same request may fit later); `usage` counts the prompt tokens it reused as `input_tokens_details.cached_tokens`. A stream whose run starts over with other words ends there, `response.failed` with `answer_restarted`, and cancels the run: words sent can't be taken back. One cut because Cozy stopped or restarted ends with an `error` event, `calcifer_stopping`; its run goes on.
  A conversation longer than its model reads, or than its machine's GPU had memory for, is refused (`context_length_exceeded`, with the most it reads there). Calcifer never shortens one that didn't ask for it. A run's result says how long its conversation is, and can get there and stay fast: `context: {tokens, fits, target}`. `fits` leaves room on that machine's GPU for another question while the conversation is summed up; a longer one is read all the same, and past about twice that it can be slow. `target` is the length to sum it up before. `context_management: [{type: "compaction", compact_threshold: 100000}]` asks: once the answer leaves the conversation at that many tokens or more (1000 at least), or so long that the next may be more than fits there, the model sums up the older messages in a run of its own, which the response waits for before it's complete, and it ends with a `compaction` item (`{type, id, encrypted_content}`, after `response.compaction.compacting` in a stream). Without a threshold that's before the conversation is longer than `target`. It stands for everything before it: send it first in the next `input` and leave out what came before, or go on from `previous_response_id`. A conversation refused as too long is summed up first, its item before the answer. A summary that fails leaves the response without the item. `{type: "compaction_trigger"}` as the last item of `input` asks for the item and no answer, and `previous_response_id` goes on from it like from any response. What the project keeps for that belongs to the run that summed it up or answered after that. If nothing is older than what stays (a summary with no message after it, or only a call and what it returned), it belongs to the run of the response the request goes on from. Sent whole in `input`, such a conversation isn't kept: `previous_response_id` answers `404`, and its item goes on. `encrypted_content` is encoded, not encrypted: it holds the summary, the files it still shows the model and those it only names, the latest messages and what `system` and `developer` messages said, which is only what the app has already; `instructions` go with each request as before.
  `400 invalid_request` (a `json_schema` format whose `schema` isn't an object too), `input_empty`, `unsupported_input`, `invalid_compaction`, `invalid_context_management`, `model_reads_no_text`, `url_input_unsupported`.
- `POST /v1/projects/{id}/openai/responses/compact` (`model`, `input` or `previous_response_id`, `instructions`, `tools`, `reasoning`): the conversation summed up at once, `{id, object: "response.compaction", created_at, output: [compaction item], usage}`. `output` is the next request's `input`, with the new message after it. Nothing goes on from its `id`: `previous_response_id` answers `404` there.
- `GET /v1/projects/{id}/openai/models`: OpenAI's model list, `{object: list, data: [{id, object: model, created, owned_by}]}`, of the tools that write words, each
  `id` as `cozy run` and `responses` name it (`qwen3/write`).
- `POST /v1/runs/{id}/cancel`: `202`, or `200` when it had ended.
- `GET /v1/runs/{id}/play?output=&expires=` (`expires`: `90s`, `30m`, `24h`, `7d`, default `1h`): `Play {address, fingerprint, token, url, expires_s}`: how a browser plays that output straight from its machine, and `url`, the hosted player's link. `400 play_expires_invalid`, `400 play_output_invalid`.
- `GET /v1/runs/{id}/outputs/{name}` (`?index=` an item of a list): an output's bytes, where its `url` says. A folder's is its tree document (`application/vnd.cozy.tree-manifest`), and `?member=<path>` one file of it: a client fetches what it asks for and holds each to its digest (`cozy run -o`, `cozy run watch -o`). An output names no path of Calcifer's. An item with `stays`, an output its function's result declares `Latents`, stays on its machine: no `url`, nothing waits for it, and this answers `409 output_on_its_machine`.
- `GET /v1/runs/{id}/preview`: a running run's newest preview of what it's making (cr-282), from its machine: a small WebP (animated for a video), `ETag: "p<n>"` and the step it shows in `Cozy-Preview-Step`; `304` for an `If-None-Match` it still is, `204` while there is none (not placed yet, ended, or its machine makes none). Its progress's `preview` is the newest's number. Each ask keeps its machine making them for 30 s: a run no client asks about makes none.

### Time left

Calcifer says how long a run has left, all of it until its results are here, so the page, `cozy run`, `run watch`, `run ls` and a
machine's activity show one number. `eta_s` is the seconds left, `eta_confidence` 0 to 1, and `eta_basis` what it stands on:
`machine` (runs like it on this machine), `gpu` (on other machines of its GPU, by the name each run's record keeps as `gpu`), `card`
(on another card, scaled as the two cards' benchmarks compare, cl-913's bar's third tier), `steps` (its own steps alone),
`bytes` (only the bytes it moves now are known: their bytes left at their rate, at least that long), or
`first_run` with no `eta_s` (nothing like it ran on any card this computer knows, and no step of its own yet). A live run's record
keeps its machine's GPU in `gpu` from the moment it has a machine.

- **Prior.** The newest five completed runs of its target (any release) on its machine, else on its GPU, each split into its phases:
  its start and load (to its first stage), each stage its executor names (`encoding prompt`, `generating image`, `decoding image`, …), a
  stepping stage's first step and steady pace (the median of its steps after the first), and the tail to its end. Each phase is the
  median of theirs. With `megapixels` (or `width` and `height`) in its input, runs within 15% of that size, else all of them with their
  steps and what follows scaled by megapixels. With none of either, the card it ran on most, each phase times that card's Hub speed
  over this one's (`card`).
- **Live.** Before its execution starts, the prior's whole time, plus a download's bytes left at its rate. Then the prior for each phase
  not reached, what's left of the one it's in, and for a stepping stage its steps left at a pace blended from the prior's and its own:
  `(w·prior + n·own) / (w + n)`, where `own` is Engine's `step_steady_ms` (the median of its last five steps after the first), `n` the
  steps it has after its first, and `w` 3 for this machine's history, 2 for its GPU's, halved when scaled. Its first step is never its
  pace once another step is in; with no prior, its first step's time is, until then. A phase that overruns counts as done until its
  next starts. What its machine says before the prior's first stage (`importing <package>`, `starting the executor`, `loading …`) is
  the prior's start and load. Its results come here once it ends: the newest five like runs' results' bytes (their median) at its
  machine's last measured export rate are part of the time left until it ends, then its `arriving` is.
- **Bytes.** Whatever it stands on, it is never less than the bytes it moves now (a download, a model loading) left at their rate.
- **Smooth.** It's said again each second as it counts down. A new estimate within 10% (or 2 s) of what was shown is shown as it is; a
  bigger one is eased to over about a second, never jumped to.
- **Parts.** A run whose stages are in parts a scope counts (`Segment 2 of 3`): once a part has ended, each part left takes as long as
  those that took, and the time left is the whole render's. In its first part with no prior, the parts after it take as long as this one
  will by the end of its current stage.
- **Quoted.** A run sent where its machine quoted it ("Placement") counts down to at least that quote's finish before it starts. With no
  prior, the quote's run time is one: `machine` when the machine measured it, `gpu` when it stood on Calcifer's `prior_ms`.

### Placement

The machine owns its GPU width (cl-816): a lone job runs wide, several queued jobs one GPU each; Calcifer never picks a width and sends
`gpus` only when a person asked for a count. It sends each job where it finishes soonest:

- Calcifer quotes each machine a job may go to itself (cl-967), from the Status it pushes, with the estimator Engine packs its queue by
  (`api::estimate::quote`): each job by `function` (`org/pkg/fn@release`, local code `sha256:<manifest>/fn`), `models` (each checkpoint's
  lane commit, bytes and repository, from its Hub card), `size` (its function's own variables, else `JobSize::of` its payload), `gpu` and `prior`
  (this computer's runs of it at one width on that machine, else on its kind, each with its size; `prior_runs`, how many of that machine's
  own runs they are: a project's, read in its scope, which the machine never times itself, so its quote is `measured`, cl-1047). Every
  past run, the machine's own, `prior`'s and other machines', is scaled to the size asked as the function's rows are (`estimate::Shape`,
  cl-1286): by its formula's times at both sizes where it declares one, else by each variable's exponent fitted over its rows. A machine that ran none of it and has
  no prior is timed by its release's benchmarks (`api::estimate::References`, cl-1024: of its card, else another card's times how the two
  compare (`scaled`, th-377); local code from source, a packages checkout's or a project's `./dir`, by its own
  `benchmarks.json`: rows travel with the package, in its source before it is published, on the Hub after), else its time is unknown (cl-1279,
  11-19: no minute assumed): a machine whose finish is known always wins over one whose finish isn't; with none known, the soonest start
  wins (fit, free soonest, a rental before this computer), and the time shows as unknown (`finish_ms`, `run_ms`, `placed.finish_at_ms`
  none). What waits behind an untimed root is untimed too. A machine packing its own queue knows no benchmarks. Before its release's benchmarks, another of this computer's machines' runs of it on the same card (`prior`), and after them its runs on another card scaled by how the two compare (`scaled`; GPUs only, cl-1107). A machine's runs ahead count all their work not done: a root on its GPUs what's left since it took them, a root started on its CPU alone while its GPU calls wait for their weights or a GPU (an orchestrator, `Queued::gpu_waits`) all of it, after its calls' downloads. A rental that hasn't measured its link is quoted at the median of what this account's other rentals from its Hub and provider measured (cl-1107). `cozy machine show` says when a machine's GPUs are free of what it holds, as these quotes count it (`status.busy_until_ms`). A render's jobs not sent are planned together (`plan.rs`): each, in dependency order, where it
  finishes soonest after those placed before it, then single moves while the whole ends sooner. A ready job goes when its planned machine
  has a GPU for it (one machine: at once); each machine is told its upcoming jobs (`PUT /v1/upcoming`) and, idle with nothing planned
  while others hold unstarted work it can run, what to prepare (`PUT /v1/prepare`).
- A rental on its way (booting, or ordered) is quoted here as it will quote once it serves (cl-915): when it should serve (its Hub's
  `boot.expected_ready_at`, from its provider and card's recent boots and the phase it's in; else 4 min from its attempt's start; not before
  its image's pull can end; once overdue, as long again as it's late, at least 30 s; an order its Hub has had no pod for a minute isn't
  quoted), then quoted as a machine that holds nothing (`placement::Picture`), the runs already sent to it ahead of the jobs asked, each
  timed by this computer's runs on its card, else its release's benchmarks, else untimed. Its quote's `ready_ms` says when.
  A job held for one says so on the board: `why` `waits for pluto, ready in about 2 min`, `machine` pluto.
- A machine that can't run it at all (`fits: false`: its weights too big for the disk, its GPUs out of service) has no finish
  and is never chosen. Of the rest the soonest finish wins; within 2% (or 1 s), a machine that serves before one on its way, one whose
  quote stands on its own measured runs before one that doesn't, then a rental before `local`. `local` takes nothing that needs a GPU it lacks while another can, unless its
  quote stands on its own measured runs.
- A machine on an older minor that is being updated quotes once that's done ("Machines on another version").
- With several machines, a job a machine would start more than a second after its preparation waits here, quoted again as the render
  moves or every 10 s, so it commits to no queue early. A quote reserves nothing: two clients picking one machine are settled by its queue.
  A run sent that waits there (in its queue, or started on its CPU alone while its GPU work waits) is quoted again at each report of a
  machine and moves, the same run, to one clearly sooner (10% and 30 s), never back to a machine it left (cl-1073, cl-1107).
- `any` is never quoted: it goes to the least busy rental. A `new:<sku>` run rents that card: the person
  picks it, and nothing here picks one for them (cl-1548).

### A run that stopped moving

A running run with no progress for 10 minutes carries `stalled {since_ms, machine}` until it
moves, and its record gets one `no_progress` warning naming the machine. Nothing ends it: only its owner does.

### A run that is slow (cl-913)

What a machine says of a run itself, a log line with a `code`, is kept among its warnings: `gpu_throttled` (a GPU held back for heat
more than half of a run that loaded it 20 s or more) and `runtime_without_kernels` (its Runtime serves its GPUs none of its native
kernels). Each run is held to its bar: what its function took at its lane on this machine, else on other machines of its card, else
on another card scaled as their benchmarks compare, never in a run that warned of either or was itself slow; scaled to what it asks
(megapixels and steps, frames, tokens, its media's `duration`s) and timed from its first stage where the bar's runs have stages. Over
1.4× its bar and 20 s more, its record gets one `slow_run` warning naming the likely cause (heat, missing kernels, Sol dense while its
kernel built, kernels compiled, another degree): as soon as its time so far is and a cause is known, else at its end, before it settles. One for which no cause was found stays in its record alone: no answer shows it. A machine's Status says `heat` and `runtime_kernels` while either holds; the page marks it red.

### Machines on another version

Work goes to a machine of any version (Paul, 11-16: "It should be a standing rule that we allow version skew"; cl-1069). Before a run is sent, and before a machine is quoted for work going now, one on an older minor is updated to this cozy first, once per boot of it for all that send there: `local` to the cozy installed here, another to this release, or a dev build's own binary on a machine of this computer's platform. What is sent there waits, saying `updating <name> first`, and `cozy run` follows the update (`preparing`), then asks again. A rental boots its image's Engine, so this is what happens before its first run.

If that update fails, is refused or has to wait for the machine's other work, the run goes there anyway, with a `warning` in its log that names both versions, the reason and `cozy machine update <name>` (th-479). Nothing is updated or said on a machine added from another computer or held at its version by hand. Nor is it on one newer than this cozy, or than the open RC's build that a dev home moves its rentals to. Only from the release of the RC's own version, such as 0.30.0, does a dev home move them back onto its RC builds.

Every run goes in one admission, `POST /v1/runs/batch` (one run is a batch of one); an update
alone goes by `POST /v1/runs`, which every Engine takes.

### Machines and rentals
<!-- cl-716 C -->
A machine is this computer's (`local`, started when used), a rental, or another computer's added by address.
`{name}` is a live machine's name or former name, or any machine's rental id. Records: `api::calcifer`.

- `GET /v1/machines[?refresh=true]`: `MachineList {machines, hubs, unanswered, signed_out, rentals}`. It lists
  every live machine, every live rental of this account among them, alike whichever client ordered it (cl-1224): one
  another client ordered is reached with this computer's device key.
  It answers the Hubs' last listing (kept across a restart; `hubs[].listed_at_ms` says when) at once; `refresh` lists every Hub again
  beside the answer, one listing at a time, and the new one arrives as `machine.updated`. `rentals` sums the live rentals: count, `usd_micros_per_hour`, and
  `accrued_usd_micros` on its weakest `accrued_basis` (`accrued_floor` when some Hub said nothing).
  A machine's `status.activity` is what it does for this computer's runs besides their own work, as its Status says,
  and moves on `machine.updated`: each `Operation {id, kind: download|install, subject, stage?, bytes_done, bytes_total,
  bytes_here, bytes_per_s?, eta_s?, started_at_ms, runs}` once, however many runs wait on it. `subject` is the model's
  repository (or provider source), or the package; a download's bytes are what it fetches, and
  `bytes_here` what of it was here already; `runs` are the run numbers waiting on it.
  A machine's `operations` are what Calcifer itself does with it, in the same shape (`OperationKind` names each): a result coming home, files sent ahead, what this computer downloads for its graphics card, a link's file on its way into a project, and so on. `share`, 0 to 1, is how much of one is done where no bytes move, as of a film put together here. `project` is whose it is; to a view of another project it's its `kind` and `unnamed: 1` alone.
- `DELETE /v1/operations/{id}`: stops one of `Machine.operations` that has `stops`. `204`, also when it's over already. `409 operation_goes_on`: it can't be stopped, or no longer, as a file is once all of it is here. Whoever asked for the work gets a `409` that says so: `import_stopped`, or `dataset_stopped` of a dataset's push or pull, which goes on from there when it's asked again.
- `GET /v1/machines/{name}[?fresh=true]`: `Machine`. A rental rented with an SSH key has `ssh {args, line}`: the command that logs in, with a known-hosts file of its own, as an argument list and as a line to paste. `fresh` reads its Status now, or refuses
  `machine_unavailable`.
- `POST /v1/machines` (`NewMachine`):
  - `{"kind": "rent", sku, hub?, gpus?, disk_gb?, ssh_key?, agreed}`, with an `Idempotency-Key`. It answers
    `202 Rented {machine, quote, replay}`, or `200` on a replay. Follow the boot on the events until the
    machine is `ready`, or `ended` without one. `agreed` is the quote's `agreed`, sent back as it came; the order is
    capped at it (the Hub's `max_usd_micros_per_hour`, the quote's price when absent), and a dearer one rents nothing
    (the Hub's `409 rental.price_rose`).
    - A Hub that does not answer is asked again under the same key, across restarts, so one order buys one
      pod at most. Until it answers, the order is a `booting` machine in the list, under the name it was asked
      with and with no `rental_id`. Another rent of the same thing joins it (`503 rental_order_pending`), unless it was agreed at a higher price: then the same refusal names both prices and nothing is ordered.
  - `{"kind": "add", name, address, fingerprint}` answers `Machine`.
- `DELETE /v1/machines/{name}[?force=true]`: `Ended {machine, changed, abandoned}`, `202` while `ending`. `local` is
  refused `machine_local`.
  - The end is recorded at once and survives a restart. Calcifer carries it out once the outputs of the
    machine's runs have landed here, and `machine.ending` says what it waits for.
  - `force` ends it now; `abandoned` names the outputs given up. Asked again with `force`, it stops the wait.
  - A rental is `ending` until its Hub affirms the pod gone, then `ended`. An added machine is removed.
  - An end that fails (this computer is signed out or its key refused, the Hub refuses the release or does not
    know the rental) ended nothing: the machine is back in its state with `end_failed` saying why, and may still
    bill. Only a Hub that does not answer is asked again. Ending it again asks again.
  - A rental that says it released itself (its idle window) ends the same way: Calcifer asks its Hub to end it,
    so it is `ended` only on the Hub's word, and a release that never reached the Hub is made.
  - An ending machine takes no new runs (`409 machine_ending`), and `local` is refused.
  - An order its Hub has not answered stops at once (`ending`, no `rental_id`): it buys nothing more, and leaves
    the list once its Hub answers and anything it placed is ending. So does one whose run ended, or that its Hub
    has not answered for an hour.
- `POST /v1/machines/{name}/keepalive`: `Keepalive`. It restarts a rental's 15-minute idle clock once the
  machine acknowledges.
- `POST /v1/machines/{name}/update` (`MachineUpdate`), with an `Idempotency-Key`: updates the machine's Engine (the unified `cozy` binary embedding `gpu-worker` and TensorFS), Strassen kernel sidecars (`strassen`), or machine settings (`gpu_memory_limit`, `mode`) in one update, a job of the machine's (cl-1028), and one restart. Any other run for that machine waits here for its end, saying `getting <name> ready`, and goes to what it became. It goes on when its caller leaves. If a later one for the same machine is recorded first, it ends with `update_superseded`.
  - `engine` is `{"version": "0.30.0"}`, `{"file": {sha256, name, version?}}` (a dev `cozy` binary sent first via `PUT /v1/files`), or a remote source build on a development rental. `strassen` is a staged dev sidecar file or `.tar.gz`/`.zip` bundle (`PUT /v1/files`).
  - With nothing named, `engine` moves to the Hub's target: always when the target is pinned, else only
    forward.
  - On `local`, a `cozy` that `cozy update` installed goes along with the update.
  - It answers `Updating {machine, run?, target, warnings}`: `202` with the job (`run`), followed by its id as a run is; `200` with
    none when the machine already runs the target.
  - The job fails `update_unapplied` unless the machine then runs what it asked for.
- `GET /v1/machines/{name}/packages[?fresh=true&hub=]`: `MachinePackages {machine, packages: [{machine, package, release, runtime, level, hub, source, warning}]}`. `source` is
  `local`, `hub`, or another Hub's URL, for a client of `hub` (default this computer's).
- `GET /v1/machines/{name}/models[?fresh=true]`: `MachineModels {machine, models: [{machine, model, release, lane, precision, checkpoint, bytes, shared_bytes}], silent?, repositories, bytes, stored_bytes}`.
  `silent`: it has reported no Status yet. `repositories` and `bytes` are its store's, shared content counted once;
  `stored_bytes` is all its store takes on the disk, models or not (0 from a machine that doesn't measure it).
- `POST /v1/machines/{name}/models/remove` `{model}`: its downloaded copies leave that machine, never the Hub:
  `RemovedModel {model, removed, cache_bytes_removed, retained_bytes}`. One a run there reads is refused
  `machine_refused` (cause `model_in_use`), naming the run.
- `GET /v1/machines/{name}/gpus` (cl-1100): SSE `gpus` events, each a `GpuUse {at_unix_ms, gpus: [{index, busy_percent,
  memory_used_bytes, memory_total_bytes, power_w?, power_limit_w?, temperature_c?, sm_mhz?, sm_mhz_max?, throttles}]}` the machine read
  that second, while the caller follows, across its restarts and updates; nothing is read otherwise, and following is no activity. A
  machine with no NVIDIA GPU sends one empty reading. `throttles`: `power_cap`, `sw_thermal`, `hw_thermal`, `hw_slowdown`,
  `power_brake`, what holds its clock back now. A machine from before cl-1191 says only busy and memory used.
- `GET /v1/machines/{name}/gpus/now` (cl-1191, `cozy machine show`): one `GpuUse`, read at once. One whose Cozy predates cl-1100 is
  `404 machine_gpu_use_unknown`; one not up is `503 machine_booting`.
- `GET /v1/machines/{name}/logs/{engine|tensorfs|memory}?lines=N&since_ms=T`, and on `local` `logs/calcifer`, Calcifer's own (`400 log_not_kept` elsewhere; the CLI reads its file, so it works with Calcifer down):
  - The newest `N` whole lines (`0`: all), as `text/plain`. `since_ms` drops the lines before the first one
    stamped at or after `T`.
  - With `Accept: text/event-stream`, each batch follows as `{"type": "lines", after, text}`, with `id:` set to
    `after`. Resume with `?after=` or `Last-Event-ID`.
  - A machine that cannot answer is answered from the copy Calcifer kept.
- `PUT /v1/machines/local/authorized-keys/{key}` and `DELETE …/{key}` answer `Authorized {key, file, changed,
  machine, image}`: the controllers of other computers that this computer's machine admits.
  - `key` is a FIPS 204 ML-DSA-65 public key, 1952 bytes of unpadded base64url (2603 characters).
  - The answer comes at once. `local` reads its keys again on the call this makes, then listens on every
    interface once it is idle, and `machine.reach` says where other computers add it.
  - A removed key's next call is refused.
- `GET /v1/rental-skus[?hub=]`: `RentalSkus {rental_skus}`. These are the Hub's products for rent now,
  cheapest first by their fewest GPUs. A product the Hub cannot sell now, for any reason, is not listed.
- `POST /v1/rental-quotes` (`NewMachine` rent): `Quote`, the Hub's one price for exactly that order: `usd_micros_per_hour`, the
  machine with its disk and traffic, what a person is shown, and `agreed {usd_micros_per_hour}`, the cap an order sends back. So does `RunQuote.quote`. Nothing is
  rented.
  - First it admits the product at that GPU count, never widening it to another: `400 sku_unknown`, or
    `507 sku_out_of_stock`, `sku_cooldown` or `sku_retry_in_progress`.
  - `POST /v1/run-quotes` admits a product the run names the same way.
- `GET /v1/rentals[?since_ms=&hub=]`: `RentalHistory {since_ms, rentals, days, total}`.
  - It covers every rental of this account at the Hub, ended ones and those rented from any computer, newest
    first, with what each cost (`spend_basis`: `charged`, `unmetered` or `estimate`).
  - Sums are per UTC day and in all. It is not paged: `since_ms` is the window.
  - Provider cost is present only when the Hub tells it, which it does for an operator.

### Packages, models, account and orgs
Calcifer speaks to the Hub as this computer's device key (`~/.cozy/keys`); every call names its Hub
(`hub`, `?hub=`). The Hub's refusals pass through with its code as `cause` (as the code itself where
a client branches on it: `account.name_unavailable`). Records are `api::calcifer::hub`.

**Account.** A key is enrolled by a code the Hub emails: the client reads the code from its user and
sends it back. A code lives 10 minutes, and a wrong answer leaves it waiting.
- `GET /v1/account`: `Account`, who this computer signs in as, its credit (`billing`,
  `balance_usd_micros`, none where unmetered) and where to buy more; `key_refused` (with optional
  `key_refused_reason`) when the Hub no longer accepts the key or only a retired legacy key exists.
- `POST /v1/account/codes` `{hub, purpose, email}`: `Code {id?, email, retry_after_s?}`. `purpose` is
  `sign_in`, `export` (a key for another computer, such as CI) or `sign_out_everywhere` (mails the
  signed-in key's address; `not_logged_in` without one). Asked again before the Hub will send another is
  an answer, not a refusal: `retry_after_s` is when it will, the wait the Hub stated, and `id` the code
  already out, none when none is (nothing was sent). A client counts the wait down instead of asking again.
- `POST /v1/account/codes/{id}` `{code}`: `Proven`, tagged by `purpose`: `sign_in` keeps the key and
  answers the `Account` (`account` none until named); `export` answers the key file's text, kept
  nowhere here; `sign_out_everywhere` revokes every other key, then this one (`SignedOut`). Each email
  has its own code, so what arrived is tried on `id`'s and then the 2 newest others to that mailbox for
  that purpose. `400 code_wrong` when none takes it, all still waiting; `404 code_not_found` once they've
  expired or one was answered. A Hub refusal carrying `metadata` is a step of AuthKit's own (restoring a
  deleted account): it passes through with that `metadata`, and the code waits on it under `id`.
- `POST /v1/account/codes/{id}/step` `{path, body}`: takes that step. `body` goes as is to `path` under the
  Hub's AuthKit mount (`account/recovery/confirm`), with no credential; then the waiting code finishes, as
  `POST /v1/account/codes/{id}` answers. `400 step_path_invalid` unless `path` is plain lowercase segments;
  `404 code_not_found` when no code of `id`'s waits on a step.
- `PUT /v1/account/name` `{hub, name}`: names a new account; ask again on `account.name_unavailable`
  or `account.name_invalid`.
- `PUT /v1/account/key` `{hub, key}`: an exported key's text becomes this computer's key, kept as installed.
- `DELETE /v1/account?hub=`: `SignedOut`. The key is erased here, whatever the Hub answered. Open projects are locked on the rentals reached with it before those connections end. A key this
  computer enrolled is then revoked at the Hub (`notes` say when it did not confirm); an installed one may
  sign in on other computers too, so it is not revoked (`notes` say so). `sign_out_everywhere` revokes it.

**Orgs.**
- `POST /v1/orgs/{org}/claim` `{hub}`: `OrgClaim`, the code and where to post it, until a handle the
  org lists shows it.
- `PATCH /v1/orgs/{org}` `{hub, name, links, handles}` (platform admins): `Org`. Each field given
  replaces the org's own; an org that does not exist yet is parked.

**Models.** A root model's org is `_`.
- `GET /v1/models?q=&family=&tag=&no_tag=&limit=&offset=&role=` (limit 1–100, default 20; offset defaults to 0): `ModelSearch {models, total, older, kept}`, each
  model's newest release, lanes and `tags`; signed in, also the caller's private ones. `q` matches names
  and tags, and exactly `org/name` is that model. `role=model|lora` uses the Hub's indexed header-derived repository role; an older Hub without role metadata is refused rather than guessed. `tag=` and `no_tag=` (comma-separated) keep models with
  every one, and with none (`no_tag=nsfw` leaves out models that make sexual or nude images). Each says
  what its header says, read once from the Hub and kept, fetching no weights (the Hub doesn't say it yet, tensorhub th-367): `kind` is `lora` (only a LoRA's
  factors), `weights` (a model's: its header verifies as a family) or `component` (weights no family's
  model is: a text encoder, a VAE, an upsampler), absent if it couldn't be read. Its `family` is its owner's label, else
  what its header verifies as; `family_from` says which (`owner`, or `weights` when its header verifies
  as it). `family=` lists every model the Hub labels so, page by page (`limit` of them), and the others
  (up to 1000 read) whose header alone says it. With `role=`, both are the Hub's own listing by its label: no header is read,
  and `kind` is absent (Models & LoRAs' path, Paul 11-12).
- `GET /v1/models/{org}/{name}?release=&kept=`: `ModelDetail`, its releases (the one named) and, to its
  org's members, every commit; `family`, `family_from`, `weights_family` (what its header verifies as),
  `kind` and `tags` as above.
  `?kept=true` answers with what this computer keeps of its card (family, tags, triggers, strength), without its releases; the Hub is asked only where nothing is kept.
- Where the Hub isn't answering, both say what this computer keeps, with `kept: true`: a search the models it has seen, without their releases and lanes, a model its card without its releases. The Hub's error comes where nothing is kept, or a `release` is asked for.
- `GET /v1/models/{org}/{name}/headers?release=|checkpoint=&lane=&full=`: `ModelHeaders`, what each lane of a release (none
  named: the newest; `checkpoint=sha256:…`: that one) holds, read from its header alone, never a weight: each component's
  class, config keys (`full`: the config), run data with sizes, tensor count and a LoRA's modules with their α; and the
  header's records of where it came from (`inherited`, `composed`, `added`, `provenance`, `family`, `adapter`). `resolves_to`
  is the release a run naming this one takes, its series' newest fix. `gpus=8.9[,…]` (dev-only `--gpu`), with `components=`:
  only the lane the Hub resolves the release to for those GPUs and a slot reading those components, memory unasked, as
  Engine asks for a slot that takes encoded weights; `resolved` says it and why a better lane was passed over.
- `PATCH /v1/models/{org}/{name}` `{hub, family, tags, add_tags, remove_tags, triggers, strength}`:
  `ModelEdited {model, warnings}`, the model as `GET` reads it. Each field given is set, an absent one
  kept: `family` empty or `none` clears the label (its weights' family shows then); `tags` replaces them
  (empty clears them), then `add_tags` are added and `remove_tags` removed; `triggers` are each kept whole (a word,
  words or a prompt), and an empty list and a null `strength` clear. The Hub fills a model's family from its header and its tags from its source's page;
  what its owner sets here wins.
- `GET /v1/families`: `Families {families}`, what a header can verify as: the owner's picks.
- `POST /v1/models/{org}/{name}/releases` `{hub, version, commits}`: `ModelReleased`, one commit per
  lane under a version higher than every earlier one. The Hub never reuses a version, so it takes no
  `Idempotency-Key`.
- `DELETE /v1/models/{org}/{name}`, `…/releases/{version}`, `…/commits/{commit}` (`?hub=`):
  `ModelDeleted`.

**Jobs.** What takes long is asked as a run is (cl-841): `POST /v1/runs` of a reserved target of the package `cozy`, its
fields as `input` and `on`, `hub`, `code` and `agreed` the request's own, `202` with the job as a run record (`Submitted`); quoted by `POST
/v1/run-quotes`; shown, followed and canceled by its id as a run is (`/v1/runs/{id}`). A job is no project's run (cl-1028): it has no name,
is listed by no run list, and is kept only while it goes and as its machine's last ended of its job type (install, download,
upload, quantize, warm, remove, update, publish) and outcome (completed, failed, canceled; `GET /v1/machines`, `jobs`; Calcifer's
own count as `local`'s); a newer one of that type and outcome ending once it is a minute old, or the machine going 90 days after its
end, deletes it with its log. Asked inside a project
of that project's own code or outputs (its local code, `run:KEY-N`), it is that project's run. `terms`, `files` and the like are `400 job_input`. With no `on` it goes
to this computer's machine, else any rental there is. Records: `api::calcifer::hub` (`job`). What Calcifer does once a machine
completes one happens before the run settles and is in its result (`result.after`, `AfterRun`), so a client that stops following never
skips it. Some are Calcifer's own work, on no machine (`kind: here`, `machine` none): each says what it does in the run's log, its
result is its record, one that fails keeps the refusal whole as `result.error`, a cancel drops it where it stands (after the step in
hand), and one a Calcifer stopped under fails `calcifer_stopped`: asking again is safe.
- `cozy/model_download` `ModelDownload`: a warm run that
  makes a model present in a machine's store. A `.safetensors` file of a client's is held (`PUT /v1/files`), named by its `sha256:<hex>`
  and its client's `name`, and kept under an alias, `local/<name>`, its name's stem when none is given.
- `cozy/model_upload` `ModelUpload`: a warm run that makes
  the source and uploads it as a private commit of `destination` in `lane`; its mirror is recorded before it (`mirror`), and `notes`
  say so. `source` is a provider source, a Hub model, a
  `local/` alias, a held file's `sha256:<hex>` (`PUT /v1/files`, `404 file_not_held`; `name` its client's name for it): a `.safetensors` file, or a
  CozyTensors folder's tree document, its files held too, or `run:N[#output]`, which runs
  on the machine that holds the output. `components` (the CLI's `<source>:<component>,…`) cuts the checkpoint to those of the
  source's components, a source of one taking the one name (a VAE file as `vae`): its card and installs hold them alone, and a
  slot reads them composed with its other slots' models. A commit, `org/name@sha256:…`, on no `base` or `components` is at the Hub
  already: it's recorded as a commit of `destination` when the caller may read its whole closure,
  checked against `lane` before anything is recorded. One whose header holds paths of the computer that made it is recorded without
  them, as another commit over the same weights, and `warnings` says so. That is Calcifer's own run, its result a `RecordedCommit`, and its quote
  `null`, since nothing rents. Its triggers and strength (the flags, else the source's own: Civitai's trainedWords, a Hugging
  Face card's `instance_prompt`) are set at the Hub once it completes (`result.after.display`). A LoRA keeps what its card has;
  else it has no trigger and strength 1.0, each said in `display.defaulted`.
- `cozy/model_quantize` `ModelQuantize` (quoted for published
  packages only): Calcifer picks the commit (a release's original weights, else the commit named),
  reads its header's components, matches the package's recipe for the lane and the calibration
  models it builds, and calls the package's `quantize`. Keep `"lane":"int8"` for automatic selection.
  For `--lane int8 --recipe klein_int8`, send `"lane":{"name":"int8","recipe":"klein_int8"}`.
  The object requires a single matching recipe and a string `recipe` input. Controllers expecting
  a lane string reject this request, preserving the explicit choice. The package is `package`, or local code's `code`. Local code not yet ready
  answers its install (`preparing`): follow it, then send the same request under the same key.
- `cozy/package_install` `PackageInstall`: a warm run of a
  package's environment, no weights; the Hub's newest release when none is named. Once it is in, the
  older releases of the package the machine holds from the same Hub are removed, one remove run each
  (`result.after.retired`). Local code goes by content as `code`, and retires nothing; what its machine read of it is kept
  as a run's install keeps it, so a read of it next (`GET /v1/tools`, `fit`) has it at once.
- `cozy/package_remove` `{packages}`, `on` one machine: Calcifer's own run, which sends one
  remove run per package and Hub the machine holds it from, every release, and sums them: `PackagesRemoved {machine, removed,
  reclaimed_bytes, retained?}`. A name the machine does not hold is refused before anything is recorded; a remove run that
  does not complete fails it `package_remove_incomplete`, saying what went.
- `cozy/package_publish` `{root, yanked}`, of `code`: Calcifer's own run (`xs-247`). Legacy Python package authoring
  (`pyproject.toml`/`uv.lock` and `cozy/package_lock`) is retired. Publishing a `cozy.package/1` directory validates
  `manifest.json` (plus `needs`/`estimate`/`when` static checks and `.wasm` / kernel bundle digests), attaches
  `benchmarks.json` when present (every row whole and naming one of its functions, refused by row with
  `benchmarks_invalid` before anything uploads; unknown fields are warned once and omitted, cl-1279), uploads
  missing content-addressed blobs, and finalizes the release on the Hub (`yanked`: committed yanked, never the newest
  release). Its result is `Published` (`status: already published` for a version the Hub holds).

**Packages.**
- `GET /v1/packages?q=&limit=&offset=` (limit 1–200, 20; offset 0): `PackageSearch {packages, total, older}`. Rows retain `created_at`; optional `updated_at` is the Hub's update timestamp, never inferred from creation.
- `GET /v1/packages/{org}/{name}?release=`: `PackageDetail`, releases newest first, or the one named.
- `POST /v1/packages/{org}/{name}/releases/{release}/yank` `{hub}`: `PackageYanked`; machines keep it,
  only an exact pin installs it. `DELETE` on the same path un-yanks it: `PackageUnyanked`.
- `DELETE /v1/packages/{org}/{name}?hub=`: `PackageDeleted`, every release, its name free again.

### Local code
Local code is an unpublished `cozy.package/1` package directory (`manifest.json` plus its `.wasm` component or
supporting assets; legacy Python `pyproject.toml`/`uv.lock` and PEP 723 local-code execution is retired and refused
with `legacy_python_local_code_retired`). It comes by content (cl-819), as `code` `{tree, at}` on a run,
`GET /v1/targets`, and the jobs that install, quantize and publish it: `tree` is a tree document (`api::tree`, each
file's `executable` kept) sent first via `PUT /v1/files`; `at` is the package's subdirectory in it (empty: the tree
itself). What goes is `api::code`'s rule: no VCS, caches, virtualenvs, credentials, keys, weights or links; the CLI
says what it left out. Calcifer copies the tree once from what it holds into `~/.cozy/calcifer/code/<digest>/`,
keeps the newest 64 a day, and works from that copy: it reads no client's folder. Every machine, `local` too, is sent
files by content (only what it lacks); none reads a host path. Its interface is validated directly from
`manifest.json` without executing any package code.

The source bundle includes project files, including Git-ignored runtime resources. Known credential
names (`.env`, `.env.*`, `.envrc`, `.direnv/`, `.aws/`, `.ssh/`, and named key/credential files),
known key/weight suffixes, build caches and symlinks are excluded and listed as left out. This filter does not
detect secrets stored under other names; keep those outside the package source folder.

### Projects
A project is a folder holding `project.db`, `files/` and its edits at its root (`<name>.mp4` and `<name>.otio`). `project.db` (SQLite, WAL;
`PROJECT-DB.md`) holds all the project says and has made: its boxes and their fields, their rows on the canvas, versions and takes, what is
measured of each file, what its render owes, its history and its request keys. Calcifer is its only writer, and each action below is one
transaction: what it writes, its history entry and its key commit together, or none does. Its id and name are kept in `project.db`
(cl-819): the folder is only where it lives, on Calcifer's computer. A new project's id is 128 random bits; one from before keeps the id its
path gave it. A moved folder is the same project, its walk going on, and the index follows it; a copy of a project another folder still
holds takes a new id, and its walk's paid work doesn't go on; an encrypted copy is refused while the original is there (`vault_copy`). A plain one is refused while its original can't be read, as its drive is away or its database damaged (`409 project_copy`, naming where that is).
Copied to another computer, it is the same project there. In either copy a run that was going when the folder was copied has failed
(`project_copied`), as the original goes on with it. A folder moved by hand while it renders is refused in its new place (`project_busy`):
moved back, the render finishes; after a restart it opens in the new place, and that render may have to be run again. Calcifer holds a project open, its parts, history and `project.db`
connection, while anything reads it: a call on it, a page showing it (`PUT /v1/events/{stream}`), its render (until
nothing is owed, waiting for a machine too). It closes when the last of these ends, and the next call opens it again (cl-823). `POST
/v1/projects` makes one. Names are unique in the index (`_2`), and every route's `{id}` takes a project's
name or id, or its folder on this computer, percent-encoded (`api::calcifer::project::NAMED_BY`): never the folder the client is in. A folder holding a project the index
doesn't list is listed by the first call that names it. Every file the
project uses is a real file in `files/<sha256>.<ext>`, flat, and a file the database has a row for says only what a file can't: where it
stays and its parts. The project model is in `PROJECT.md`. A folder with no `project.db` is no project, whatever else it holds.

An asset's state is its `approved` hash (a hash of a version's main file brings its whole file set), else its
newest version, else none: nothing is out of date (cl-1192). A box is its words, an optional tool, and its versions: with no tool and no versions it's a text asset, whichever of `text`, `summary` or `instructions` holds its words. `inputs` is blind to names: eight hex digits of its `tool` (no release, no `_/`), `models`, `lora` and
its fields as written, after defaults, each box they mention replaced by its number in order of first mention (`<Amy.2>` is `<#0.2>`), then twelve for each of those boxes in that order: a box's `description` and the files of each version read, by sha256, or a text box's words, numbered on. So a rename changes no key, and a description edited does, `<Abr.2>`'s too. What a package is given has each text box's words in place, and each version of words a mention reads (an LLM box's answer: its pin, else its state, `<name.N>` that one; xs-204), never as a file. A tool Calcifer runs holds only what it reads of its inputs, and the files. A read gone from the project is no change. The seed, a pickup, the release and the machine aren't in it.

A mention reads an asset's state, and moves with it: `<abr>`. `<abr.2>` reads that version, fixed, its number never reused, and `<self.2>` a version of the asset whose text it is. Neither is a dependency: what's named is a file that's there, so it waits for nothing, closes no cycle, and a render of the asset that reads it makes none of what it names. A name holds no `.`: `<name.N>` is a version, `<name.word>` an extra output of its version (`<page.cleaned>`), and `<name:48-120>` frames 48 up to 120 of a video, `<name:48->` to its end, cut here before it's sent. Names match in any case, with `_` and `-` alike. `<self>` alone would change its own input on each render, so it is refused with `input_missing` and the fix; a missing or deleted asset or version is listed in `missing`, and refused with `reference_broken`.

An operation is a tool (`[org/]package/function[@release]`, or local code, `./dir/function`), and its `kind` is the file type it produces, `image`, `video` or `audio`, by its output, its file or its version, never by its box saying so. `x/y` is root package x's function y where the Hub has one, else account x's package y, as `GET /v1/targets` resolves it. Its function is called directly, with no CPU run first, by one binder, the same for the browser's Render and `cozy run`, by the fields' types: a `str` takes words; a prompt goes as `{text, references}`, its text as written with each mention spelled as its box spells itself, and `references` a list in order of first mention, `[{key, type, file, description}]`, `key` that spelling (`Amy`, `Amy.2`, `walk:48-120`), only of the kinds it takes; a slot takes only the file written in it, with its `description` and its version's extras of the same name (`latents`) when it's a `described` slot and the same package made it, and `own` true for one of the box's own versions; a pickup comes only from `runs`' `pickup`, never its box: `{take, out_frame, …}`, its frame on the tool's `Snap`; a text box is put in as its words, anywhere. A tool naming a package with one public function that makes its kind calls that one. A number past its bounds is clamped, a choice it doesn't offer is its default, a shape the nearest it takes and a list cut to its count, each with a warning; a name that names nothing, a file of a kind that isn't taken where it's written, a box with nothing yet that isn't being made, and more files than a prompt takes are refused with `reference_broken` before anything is queued, as the box's `runs.refused` says at rest; bare `<self>`, a required field left empty, or one of a type this cozy can't fill (`next`: `cozy update`) fails that box before anything is sent. A failed call stops the list and makes no version; a function taking `seed` gets the one Calcifer drew, kept for the next try when the
`models` and `lora` go on its call: a tool's `model` is what they mean with no slot named, the one model its function runs, its `slot` the key in `models` and `family` what the header of its `default` says. A tool whose function runs several, or none, has no `model`. The version records its run, and each file by its output's name. The package `cozy` is reserved: `cozy/edit`, a video, and `cozy/frame`, a picture, run here, free, with no machine, once what they
read settles and on `approve`, reading each asset's state, else its newest version, which they say. An edit keeps its versions, each with the clips that made it, and the same edit isn't rendered again; a frame keeps one and its approved one.

- `POST /v1/projects` `{path, starter?, passphrase?, unencrypted?}`: new projects are encrypted by default.
  A nonempty user-supplied `passphrase` is required unless `unencrypted: true` explicitly opts out; opt-out and
  passphrase cannot be combined. Encrypted creation requires a new/empty directory and initializes its first
  database inside the native encrypted mount. The client first checks that `GET /v1/status`'s `os_user` is its own
  account; otherwise it sends nothing.
  Credentials and the one-time `recovery_secret` response have no
  Debug representation, outbox or persistent response cache. Encrypted creation refuses `Idempotency-Key` and
  returns `Cache-Control: private, no-store`; ordinary opt-out creation retains the existing idempotency behavior.
  The caller must save recovery off-device and must retain the encrypted backing/keybag too. This creates a
  new project at `path`, a folder of this computer's by its absolute path, made if absent and named for it (cl-980: `cozy new` and the
  page's New alike; there is no other create). `409 project_exists` for a project there, `409 project_not_empty` for encrypted creation in
  a folder with anything in it, `403 project_permission` where it can't be made, `400 project_path` for a relative one; `starter`: it holds
  the starter film. The same `Idempotency-Key` again answers the same ordinary project. Answers `{id, code, path, name, next, said?, recovery_secret?}` and records it in the index as used now. An existing
  project needs no call here: a route names it, and `404 project_unknown`, `409 project_out_of_reach` (one whose folder can't be seen now, as its
  drive is away, naming where it was), `409 project_ambiguous` (a name two projects share, which they never
  do once each is opened here) or `404 project_not_found` (a folder in none) refuse one that names none. A folder of
  files from before `project.db` is imported by the first call that names it, a format 2 one upgraded first, and `GET /v1/projects/{id}` says it in
  `warnings`. What can't convert refuses with why, its files as they were.
- `POST /v1/projects/{id}/imports` `{source, name?, at?: {x, y, w?}, description?, exact?, moves?, placed?}`, with an `Idempotency-Key`: `{name, sha256, field, path, already?, kept?}`. One call, one transaction, makes an element: the file in `files/`, a box `{approved, description?}` under its name, with `at` its row on the canvas, and `moves`, the rows its drop pushed aside, each with its revision in `placed` as `PATCH /canvas` takes it (`kept` the ones another wrote since, as they are). `source` is `sha256:<hex>` (a held file, moved rather than copied, or one the project has; else `404 file_not_held`), the start of the hash of a file the project has, or an `http(s)` URL (64 MiB at most, public addresses only at every hop); a client's own file comes held, never by its path. `name` absent: the stem of a URL, lower-cased, else `file`; the browser sends the file's name. It goes through `as_name`, and a name the project has, by the rule names match, gets `_2`, so `name` in the answer is the one it got. With `exact`, a person typed it: `409 asset_exists`, naming what has it. The same file twice is a second element with no new bytes, `already` saying so. `field` is `image`, `video` or `audio`, from the bytes; anything else is `400 import_failed`. While a URL's file comes, it's one of `local`'s `operations` and can be stopped there: `409 import_stopped`, and nothing of it stays.
- `GET /v1/projects?limit=&before=`: the index, last used first: `{projects: [{id, code, key, name, path, used_at_ms, busy?, away?}], older}`. `away`: its folder can't be seen now, as its drive is away or refuses to be read. A project leaves the index only when its folder is surely gone, deleted or moved, or a person takes it off. Every
  project has a `code`, and its page is `/p/<code>`, its only address (cl-1171). A locked encrypted project is listed by its keybag's id and code;
  a keybag from before codes were kept there gives one derived from its id, which its first unlock keeps. Used: made, opened
  for a call, or newly shown by a page (`PUT /v1/events/{stream}`); a locked project keeps its time. A project whose folder
  no longer holds `project.db` (deleted, moved, on a drive that's away) leaves the index and frees its name; opened again by its path
  it is back by its id, under its name, or `<name>_2` if another took it.
- `GET|PUT /v1/projects/{id}/key` (`{key}`): `{key, former}`, the key its runs are named by and the keys it had here, which still name
  them. A key is 2 to 10 letters and digits, a letter first, unique among this computer's projects, proposed from the project's name
  as it first opens here (its digits kept, `lab3_2` is `LAB32`; one taken lengthened with letters; never another known folder's name's
  first key, cl-1075) and kept in its `project.db`. `409 project_key_taken` (another project's, now or before, or `RUN`),
  `400 project_key_invalid`.
- `GET /v1/projects/{id}/address`: the index's `{id, code, key, gone?}` for a registered project. It resolves browser links while the project is locked without opening its content. One whose folder went is still answered, by what it was known by, with `gone`: where it was (cl-980); a link to it says so, and nothing of it reads.
- `GET /v1/projects/{id}` (`?assets=false`: all but its assets; `unsent`: what kept its last render from reaching a machine, each error once, until another is asked): worked out once per revision, so another read costs only its answer. `{id, path, board?, assets, queue?: [{name, running, run?}], missing, orphans: [{name, kind, versions, bytes, renamed_to?}], busy,
  absent, cuts: [{cut, path, fps, cut_at_ms?, frames?, retimed?, skips?, without?}], warnings: [{name?, message, id?}], next?}`. `next` is the commands to run given what it holds and lacks. Each asset is `{name, standing, making?, kind, noun, tool?, versions, prefixes?: [{number, prefix, pickup?, latents?, execution_ms?, run?, main?, aspect_ratio?, from?, without?}],
  version?, approved?, pinned?, inputs?, files, path?, sha256?, field?, width?, height?, duration_ms?, alpha?, absent?, machine?, made_by?, status, reads?: [{name, version?, at, key?}], fields?, etag?, failure?, missing?, unseen?, drafts?}`: `standing` is `current`, `missing` or `making`, for a client that shows it, `making` the runs making it now, `version` the version that is its state, `approved` is the version a pin is, `pinned` that its `approved` is its state,
  `files` its state by output name, each `{path, sha256, absent?, machine?}`, `absent` that its bytes aren't on this computer and `machine` the machine that keeps them when one does; `path` its main file, `sha256` and `field` that file's hash and the field naming its type, `width`, `height` and `duration_ms` what is measured of it so far, `alpha` that part of it is fully transparent, `absent` and `machine` as for a file, and `status` is for people, in the asset's noun. A prefix's `pickup` is the take it picked up from, `{take, out_frame, beats_from?}`, and `latents` the machine keeping its latents, which a pickup of it needs. Its `main` is that version's main file, `{output, path, sha256, field, width?, height?, duration_ms?, fps?, alpha?, absent?, machine?}`, `output` being what `GET /v1/runs/{id}/play` takes of its `run`; `execution_ms` is how long its runs took. `asked`, a chat's (a box whose tool reads `messages`), is the question that version answers, `{text, cut?, files?}`, `text` as its box said it, up to 64 KB (`cut`: it goes on, in that version's `fields`), and `after` the id of the version it goes on from. An answer someone stopped keeps what it had said, `cut_short: "stopped"` in its text file's metadata: the chat goes on from it, but it's never approved, nor what another box reads or a fixed seed answers with. A question whose render fails before or during its run is a version with no file and its `failure`, its number taken. An asset's `takes` are those asked and not landed, `[{id, queued?, run?, asked?, after?}]`, a chat's with its question as soon as it's asked. A chat longer than its model reads is summed up (cl-1543): `sums`, `[{answer, run?}]`, are the summaries being made after an answer, whose words come as any run's do and which stop like a take of that answer's id; a take that waits for one says `summing`; a version whose question goes on from one says `summary`, `{text, unseen?: [{name, kind, sha256}]}`, `unseen` the files its model no longer sees; and `unsummed` is why there's none after that answer. `from` and `without` are a cut's: what that version was cut from, and what it was cut without, each `<piece>: <why>`. `reads` is what its text mentions that names something, with `version` the one a `<name.N>` fixes, `at` the places that say it (`summary`, `beats.0.description`, `tracks.0.clips.1`), and `key` twelve hex digits of what that read sends now (its version's files and its box's description, or a text box's words), which moves only when what it reads does. `fields` is its inputs, flat, each by a control's `field`, as they apply now, its text as `instructions`, `tool` what makes it, `etag` the digest of its name and fields. `failure` is what stopped its last try, the one error envelope: it stands until a version lands, it's tried again or its inputs change, and canceling is none. `input_missing` is bare `<self>` (without a fixed version), which would change its own input on every render: nothing was sent, so nothing was charged. `missing` lists missing or deleted asset/version mentions once a box's package tags are known (warned and omitted when rendering); a pin lists them too, for its text, though it stands until it is run again. A warning's `name` is the asset or entity it's about, and it has none when it's about the project. `unseen` (cl-928, cl-1105) is the versions a run made, approved or not, that this person hasn't looked at yet (Focus showing one is looking at it, `…/seen`): by box id, so a rename keeps it, in the project's own `project.db` (`project_unseen`), so a locked project leaves no trace of it. Imported files aren't unseen. An orphan is an asset whose versions the project keeps and that it no longer names; its `bytes` count what `reclaim` would free of it, each file once; `renamed_to` the one new asset of
  its kind with none. `drafts` is `{rev, takes: [{id, number, at_ms, active, from?, made?, tool, fields}]}`, what its next takes would be made of, newest first, on every computer of the project: the `active` one is what the box says now, and its own `fields` are from when it was last left. `from` is the assistant's answer that wrote it. `made` is the take that was made of it (`draft` of a render), as long as it says no more than that; Calcifer's to say. Of two answers the one with the higher `rev` is later. A project's `absent` counts files the lock names that are not here and no machine keeps. `warnings` holds what reading its boxes said, what each
  state's version says, and each asset whose tool names a published package, as last heard of, with no one function that makes it. A read waits on no Hub and never writes: a package not heard of yet is asked of in the background, and a later read or a render says it. One more is of a saved walk that couldn't be read (cl-1544): its record is kept, and so is what its runs land. It has an `id`, by which its person dismisses it.
- `GET /v1/projects/{id}/assets/{name}?call=`: `{asset, versions: [{number, files, made_by?, seed?, runs, approved?, warnings?, pickup?, execution_ms?, text?}], discarded?: [number], call?, call_warnings?}`. With `call=true`, `call` is what its binder would send now, the JSON `cozy run --input` takes, with what binding said (the browser reads it through this endpoint); what can't make one, a package the Hub doesn't have among them, is no `call` and why in `call_warnings`, never a refusal of the read. `text`: the words that version was made from. A box of words' version (a tool whose result is words, xs-204) is the file `text` (`.txt`), and the row's `prefixes[].main.text` holds its words, up to 64 KB. `discarded`: what's set aside until `reclaim`, which undo of its discard brings back.
- `GET /v1/projects/{id}/nodes?names=&takes=` (cl-956, the agent API: tracker `design/agent-api.md`): `{nodes, older?, rev, warnings?}`. Each box named (comma-separated; `name.N` is take N of it alone), else every box, in the project's order, as a node of the file `cozy get` prints and `cozy apply` takes: `kind` (`image`, `video`, `audio`, `text`, or `edit` for `cozy/edit`), `description`, a text node's `text`, its tool block keyed by its `tool` as the box writes it (each field of the tool's struct as the box holds it, else its default, `null` when it has none and `[]` for a list; each model slot by name; `loras`, the box's `lora`; then what else the box holds), `approved` as a take number, `takes` (each `{number?, state, file?, run?}`, `file` absolute; `done` versions, then `failed`, `running` and `queued` takes; the approved, the newest and what's going unless `takes=true`, the rest counted in `older` by name), and `rev`, eight hex digits of the document's heads it was read at, which `apply` maps back to them. Its tools are read as a run here would read them, from their packages' declarations, nothing of them run: a read waits on the Hub for one not heard of yet, as `GET /v1/projects/{id}` never does, so it's its own route. A tool that can't be read leaves its blocks with what they set, said in `warnings`. `404 node_unknown` for a name it doesn't have, with the one it likely meant.
- `POST /v1/projects/{id}/apply` `{nodes, dry_run?, force_conflicts?}`, with an `Idempotency-Key` (cl-956): `{applied, nodes: [{name, did, changed?}], changes?: [{path, before, after}], conflicts?: [{path, yours, theirs, by, rev}], errors?, warnings?, notes?: [{path, message}], merged?, next?}`. `nodes` is a file of nodes, as `…/nodes` reads them, each merged against its own `rev` three ways: what it changed and the project didn't since is written, what the project changed and it didn't stands, a value both changed is a conflict, and words both edited merge by character through the document's text (`AssetPatch.typed`'s merge) unless the edits overlap. A key it leaves out is untouched; `null` resets one; a default as `…/nodes` printed it changes nothing. A name the project doesn't have is made, as a drop of its tool, its file or a kind; one it has with no `rev` is refused unless it says what it holds. A take entry with only `file` (a held file, `sha256:<hex>`) is its next take; the rest of `takes` is read-only. Every error is in `errors`, each with its fix: an unknown key (`did you mean beats?`), a value of the wrong type, a tool that makes another kind. A number out of its range is clamped and said in `warnings`, as is a `<name>` that names nothing. An error, or a conflict without `force_conflicts`, writes nothing and `applied` is false; otherwise every write is the page's own (a box made, its fields and tool set, its approval, a version joined), in one transaction and one entry of the history (`by` the request's `Cozy-Client`), which `history/undo` takes back whole. `did` is `created`, `configured` or `unchanged`; `merged` is each node of `nodes` as it now stands, with its new rev; `next` is `cozy render` of the nodes whose own inputs it changed. `dry_run` writes nothing and keeps no file: `cozy diff`. `409 apply_raced` when a node changed between its read and its write.
- `POST /v1/projects/{id}/assets` `{tool?, at?: {x, y, w?}, name?, fields?, exact?, kind?, reads?, moves?, placed?}`, with an `Idempotency-Key`: `201 {name, etag, kept?}`. A tool dropped on a canvas: an asset, with `at` its row and `moves` what its drop pushed aside (as an import's), in one transaction. `tool` is an `id` from `GET /v1/tools`, and `name` and `kind` what its row says, so a page's drop waits on no read. With no `kind` that isn't held already, or no `name`, the tool is read, refusing what can't be one (`400 tool_names_no_function`, `400 tool_makes_no_media`), and a Hub that's away refuses nothing: its render says. With none it's a text asset, `kind` `text`, its words in `fields.text` (`400 asset_says_nothing`, and `400 asset_name_reserved` for a tag of a package the project uses). `reads` names a box of another kind its tool was let go on (xs-204): its mention `<name>` goes where the tool reads that kind, its first required slot of it, else the start of its first prompt that takes it (any prompt takes a Text box's words); `400 tool_cant_read` where it reads none, and for a box of words another tool wrote. `exact` says a person typed `name`: `409 asset_exists` if the project has it, naming what does, not `_2`. `name` goes through `as_name`, a `.` staying a character like any other but for an ending of `.` and digits, which says a version and is `_` instead, `400 project_name` with `exact`; `self` is taken; absent, it's the tool's function. A taken name, or one whose versions the project keeps, gets `_2`, chosen in the transaction that writes it.
- `GET /v1/projects/{id}/functions` (cl-1486): `[{name, description, parameters, asks}]`, Cozy's functions, for a model or a program that works on a project: `list_boxes`, `read_box`, `look_at`, `list_tools`, `explain_tool`, `write_box`, `delete_box` and `render`. `parameters` is the JSON schema of its arguments, so the list, with `type: "function"` on each, is what an LLM API takes as its tools. `asks`: a chat's call of it waits for its person's yes. They are the routes here under another name, over the same code (`read_box` is `…/nodes`, `write_box` `…/apply`, `delete_box` `DELETE …/assets/{name}`, `render` `…/render-actions`), with flat arguments and short answers. The table is `crates/calcifer/src/project/functions.rs`; a new function is a row there.
- `POST /v1/projects/{id}/functions/{name}` `{arguments, rev?}`, with an `Idempotency-Key`: `{output, said, file?: {name, kind, path}, rev?, renders?}`. `output` is what a model reads, `said` the same in a few words for a person ("Changed shot_2: prompt"), `file` what `look_at` shows (`GET /v1/projects/{id}/{path}`), `rev` the revision it read or left the project at. Sent back as `rev` with an edit, it merges with what changed since as an apply does, or is refused where both changed the same words; an edit without it is made on the box as it stands. An edit is one entry of the history, `by` the request's `Cozy-Client`, and undone as any. `render` starts at once, as `…/render-actions` does, and `renders` is that route's answer. Arguments name boxes of this project, tools by their ids and models by their names; a path, a link or a chat box's `tools` is refused (`function_call`), whoever asks. `404 function_unknown` for a name that isn't one, with the one it likely meant.
- `POST /v1/projects/{id}/assets/{name}/work` `{say: "agree", answer, asked, on, gpus?, agreed?} | {say: "refuse", answer, call} | {say: "go_on", answer, on}` (cl-1486): what a person says to a chat whose answer `answer` called functions of Cozy's, answered with its `work`. Each conversation of a box waits for its own. A chat box may call those its `tools.functions` lists by name (`tools: {functions: [list_boxes, look_at]}`), beside an app's own, which are written out. With `list_boxes` among them, a question goes to the model after a line that names the project's boxes and their kinds, the first 100, unless the conversation says the same already. Calcifer does each call as its answer lands, page open or not, keeps what it did in the same transaction as what it changed, and sends the results back until an answer calls none; an app's own are still waited for (`…/runs`' `returned`). `GET /v1/projects/{id}`'s asset has `work`, `[{answer, asks?: {call, what, takes?}, renders?}]`. `asked` is `asks` as it was shown: a render that would make anything else by now is asked again (`409 function_changed`). After a no, the same boxes asked for again return it without asking until the person writes. A version's `calls` say what each did (`own`, `did`, `failed`), and its `ended` why the work stopped there: stopped, two answers in a row that only did again what was done before, or 50 calls for one question; `go_on` takes it from there.
- `POST /v1/projects/{id}/copies` `{boxes: [{from, at?: {x, y, w?}}], moves?, placed?}`, with an `Idempotency-Key`: `201 {made: [{name, etag}], kept?}`, each copy in the order asked. Boxes copied, as Ctrl+C and Ctrl+V, Ctrl+D or Alt and a drag copy them, in one transaction and one entry of the history, which undo takes back whole. Each is box `from` called its name counted up (`hei` is `hei_2`), with `at` its row: its tool and fields as they are, and its versions as they are, the same files by hash with no bytes copied, its approval naming the same version, a copied chat's turns going on from each other's copies. `<self…>` in its words is the copy; a mention of a box copied with it names that one's copy, and any other is unchanged. `moves` and `placed` as an import's. `400 copies_none`, `400 project_edit` for a box it doesn't have.
- An Edit's `fields.timeline` is `{tracks: [{main?, clips: [{clip: "<name>", in?, out?, framing?, at?} | {clip: "<name>", frames?, framing?, at?}]}]}`: rows from the lowest, a higher one's clip seen where two have one. A clip's place in the list is its place in its row: right behind the one before it, or later, `at` a frame of the film. The film's own row is the lowest, or the one with `main: true`, at most one: its clips sound, the others are silent. It's there also when it's empty; any other row without a clip isn't kept. `in` and `out` count a video's frames from 0 at the Edit's rate, `out` exclusive, as OTIO and an EDL do, and no `out` is its end; `frames` is how long a still is held, 3 s when absent. The clips lie in one frame, `fields.aspect_ratio` (the standard ratio nearest the first clip's when absent) with `fields.resolution` as its short edge (the first clip's when absent): `fields.framing` says how one of another shape does, `fill` cropped at the middle (when absent) or `fit` whole with black beside it, and a clip's own `framing` stands before it. Its row and each of its `prefixes` also say `timeline: {fps, aspect_ratio?, resolution?, framing?, tracks: [{main?, clips: [{clip, in?, out?, frames?, framing?, at?, name, field?, path?, sha256?, holds?, width?, height?, missing?}]}]}`: the clips as they read now, or as they read when that version was rendered. `holds` is how many frames a video has at that rate, and `missing` why a render goes on without the clip (`no longer in the project`, `no version yet`, `not on this computer`). `rendering`, 0 to 1, is how far a render here is, with `standing: making`; each change says `project.changed`.
- `POST /v1/projects/{id}/read` `{names}` (at most 256): `{found: [asset], gone: [name], heads?}`, each box named as a project read has it, or that it isn't there: gone is an answer, never a `404`, which a browser logs as an error. What a client reads of what `project.changed` named.
- `PATCH /v1/projects/{id}/assets/{name}` `{fields?: {<field>: value | null}, tool?}`: `{name, etag, was, warnings?}`. The fields it names are set over whatever they hold, and the rest stay as anyone left them: writes merge field by field and are never refused for another's edit (cl-904). Its row moves by `PATCH …/canvas`, the page's drag and API callers alike. `field` is exactly a control's `field`, or any key of the asset's `fields`, `description` among them; a null clears it. `tool` changes what makes it, and `""` takes it off, its fields with it (Paul, 11-06; Undo writes them back): its versions, their numbers, `approved`, `description`, `models`, `lora` and its words stay. Only a box with no versions and no `approved`, or a box of words, moves its words: `text` to `instructions` as a tool goes on, `instructions` or `summary` to `text` as it comes off. A tool going on a picture no version holds lists it as the next version, as if it had made it, and starts from what the box shows, approved else newest: `<self.N>` in its first required picture slot, else at the start of its first prompt. Its approval, or none, stays as it was: a tool approves nothing. Naming `instructions` or `text` in `fields` says what they are instead. Only the fields it names change. Setting what it holds changes nothing, and a render going keeps the text it was asked with.
- `DELETE /v1/projects/{id}/assets/{name}`: `{name, at?}`, it and its row gone, in one transaction, and what it made stands. Its versions wait as an orphan's, its name free, for undo, for `rename`, or for `reclaim`. Undo (`POST …/history/undo`) puts it back as it was, where it was, with its versions, but not a render it stopped: what a render still owes of it stops, queued with its row saying so, running canceled, and landing nothing. `404 asset_unknown`.
- `POST /v1/projects/{id}/assets/{name}/versions` `{source}`: the same answer as below, with `already` when a version holds that file, then that version. A file joins the asset as its next version, so versions of one thing live on one box. `source` is an import's, and a file it holds with no version is a version first. What's approved stays. `404 asset_unknown`, `404 file_not_held`, `400 import_failed`.
- `DELETE /v1/projects/{id}/assets/{name}/versions/{number}`: `{name, number, noun, approved?, stands?, read_by?}`, that version off the asset at once, local, its number never given again and its files on record until `reclaim`. `approved`: it was the approved one, and `approved:` went with it. `stands`: what the asset stands on now, else its newest; absent, it has none left and stays with no take. `read_by`: what fixes this version in its text: a render of it fails until the version is back, which undo of this does. A take that picked up from it (`pickup`) stands. `404 version_unknown` if it has no such version or it's discarded already; `409 version_running` while that number is being made, with `next` the `cancel`.
- `POST /v1/projects/{id}/assets/{name}/versions/{number}/seen`: `204`, this person looked at it: it leaves the box's `unseen`, here only, told as `project.changed`. It's no edit: no history, and nothing else's. `404 asset_unknown`.
- `PUT /v1/projects/{id}/assets/{name}/drafts/{draft}` `{tool, fields, active?, number?, at_ms?}`, `DELETE` the same: that draft of the box, whole, or gone. Each answers the box's `drafts`. An `active` one makes the box's others inactive; what it says is written to the box by `PATCH`. It's no edit, and needs no `Idempotency-Key`. `400 draft_invalid`, `404 asset_unknown`.
- `PATCH` the same `{fields?, made_on?, after?, tool?, typed?, active?}`: what it names of that draft, open or not, as the box's own `PATCH` does, and answers `{drafts, etag, was, warnings?, fields?, heads?}`: `etag` and `was` are the draft's, the box's own while it's open, the same if nothing changed, and empty once it's gone (left after its take). `active: true` opens it: the box says this one from now, and what it said stays in the draft it was, all in one edit; `false` leaves the box with none open. `404 draft_unknown`.
- `POST /v1/projects/{id}/assets/{name}/drafts/{draft}/plan` `{speculative?, force?, on?}`, `DELETE` the same: that draft's prompt rewritten and kept with it, open or not, as `…/enhance` does of the box; or no longer. A draft that the assistant writes is rewritten at once if a machine is ready, else at its render.
- `GET /v1/projects/{id}/integrity`: `{differences}`, where the rows a read takes differ from the document they were written with (`PROJECT-DB.md`): none, always. e2e checks it after each write.
- `GET /v1/projects/{id}/history?limit=&scope=` (`limit` 50, at most 200; optional `scope`: `"canvas"` or `"node:<box_id>"`): `{entries, undo?, redo?}`, newest first, each `{id, at_ms, by: {via, client?}, words, names?, edits?, undone?: {at_ms, by}, scope?}`. `id` is the same on every computer that has the project. Every edit of the project is one entry, a row of `project.db`'s `ops` written in the edit's own transaction: each route below that changes a box, a canvas row, a take or a name (imports, assets, copies, versions, approve, unpin, rename, canvas). Each entry records an explicit `scope`: `"canvas"` for canvas-level operations (create, delete, move/resize/attach/collapse card, rename, multi-node edits) or `"node:<box_id>"` (keyed by immutable `Boxed.id`, preserved across renames) for single-node internal edits (fields, takes, metadata). When `scope` is passed, entries and `undo`/`redo` heads are filtered strictly to that scope (with independent per-scope redo stacks); when omitted, returns project-wide history. `by` is what the request's `Cozy-Client` says, `page <tab>` or `cli`, else `api`. A request's `Cozy-Edit: <id>[, <id>…]` names what the client calls it: requests that share one are one entry, and undo and redo take it as `edit`. A canvas `PATCH` whose every row is `placed` is the page arranging its own boxes, and none. `words` say it plainly (`Deleted kyogre_3`, `Merged green into red`, `Switched image_2 to generate_turbo`, `Set instructions on image_2`, `Discarded take 3 of fight`, `Moved image_2`). The last 200 entries per scope (up to 2,000 total) are kept across restarts. Renders, cancels, reclaim, push and pull are no entry: nothing is rendered, rented or ended by undoing.
- `POST /v1/projects/{id}/history/undo` `{entry?, edit?, scope?}`: `{entries, already?, lost?, undo?, redo?}`. That entry, by `id` or its `edit`, put back as it was; with neither, the newest standing entry (in `scope`, when provided, else project-wide) with something left to take back, whoever made it. An entry is one transaction, and goes by its own two values and what's there now: a single value, an item of a list or an entry of a map goes back only while it's as the edit left it, and a text only while all of it still stands in one piece, with other words around it at most. What it can't take back is passed over and said in `lost`. An entry asked for by `entry` or `edit` before its turn (in `scope`, when given, else project-wide) goes back whole or not at all: `409 history_conflict`, with the reason. So is one with nothing left. A row is put back whatever moved it since. `already`: it was undone. `404 history_unknown` for an entry it no longer keeps, `409 history_empty` with nothing to undo.
- `POST /v1/projects/{id}/history/redo` `{entry?, edit?, scope?}`: the same answer, the other way: what undo took back, done again, only while it's as undo left it. With neither `entry` nor `edit`, the entry undone last (in `scope`, when provided), unless a newer edit in that same scope came after that undo.
- `GET /v1/projects/{id}/deleted` (cl-1860): `{items: [{id, name, take?, noun?, at_ms, gone_ms?, file?, takes, words?}], synced?}`, what was deleted and can still come back, newest first: boxes until `gone_ms`, when Undo's time ends and their files go, and with `take` a take off a box that's there, which stays until `reclaim`. `file` is what it shows, for `thumbs`. Read from the history and the project's own record; nothing else is kept for it. The history keeps an entry that deleted a box as long as the box can come back, past its limits.
- `POST /v1/projects/{id}/deleted/{item}`: `{name, was?, take?}`, it back as it was deleted, whatever was done since: a box with its takes, words and place, by a free name if another has its own (`was`), a take with its approval if nothing took that over. An edit of its own, so Undo takes it back. `404 deleted_unknown`: it's back already, or gone for good.
- `DELETE /v1/projects/{id}/deleted/{item}`: `204`, gone for good now, not when its time ends, and out of the history, so neither Undo nor Redo brings it back, here or on a synced project's other computers, nor a sync its files; those computers keep their copy of the files (`synced`: the project has such); a file that something else in the project holds stays. An `id` names one deletion with the takes it held as it was listed: `409 deleted_changed` if a take came since, `409 deleted_in_use` if a render may still read the take, and nothing is deleted.
- `POST /v1/projects/{id}/runs` `{names, n?, on, hub?, approve?, pickup?: {take, out_frame, beats_from?}, question?, pasted?: [[from, to]], returned?: [{call, output}], with?: {tool, fields}, draft?, gpus?, agreed?}` (`Idempotency-Key`, committed with the ask, so a retry adds nothing even across a restart): answers `{id, ask?, path, joined?, added, queued?: [{name, ahead?}], said?, next, board}`. `with`, for one name only: this take is made with that tool and those fields in place of all the box's own, which stay as they are, its pick too; the take says so (`with`), and a retry of its run asks for the same (`400 take_with`: with a pickup, a question, a Look or a shot; `400 asset_tool_kind`: it makes another kind than the box holds). `draft`, for one name only: this take is made of that draft of the box, open or not; the box goes on saying what it did, the take says so while it's on its way (`draft`), and once one is there and none is on its way the draft is gone, unless it was changed since; an open one goes when it's left (`400 draft_alone`, `404 draft_unknown`). `pickup`, for one name only: Pick up from here, its new take going on from `take` (`<shot_1.3>`, its own or another box's) at `out_frame`, recorded on the take and never written to its box. `question`, for one chat box named (a tool that reads `messages`): what it's asked, in place of the words its prompt field holds, which stay as they are; its mentions, what it reads and what a retry asks follow from it (`400 chat_empty`, `400 chat_one`, `400 chat_unknown`). `pasted`, in its characters, a `<…>` as one: what of it its person didn't write, which its model is told (cl-1745). `returned`, with `pickup`: what each function that answer called returned, by its call's id, sent with `question` or alone (`400 chat_returned`: not each call once, or over 64 KB in all). Someone waits for its answer, so it goes ahead of what renders in the background; a chat asked without it answers what its field holds. A chat's `pickup` names one of its own answers (`404 chat_no_answer`), and is that answer whatever number a sync gives it later. A machine named in `on` that has ended is `503 machines_unavailable` when none named is left, and nothing is sent (cl-1861). Each name is `n` new versions, and nothing else renders (cl-1192): each reads what it reads as that stands, approved else newest, waiting only for this render's takes of what it reads, or for one on its way of a box with no version yet; a box it reads with nothing and nothing making it fails it, `Render <name> first: it has no picture yet`. Naming an approved one makes a version to look at, and its pin stays. `joined`, a render was going already; `added` 0 with it is no new work; `queued`, what it added, and the names ahead of each; `said`, what it found of what it names, each `{level, message, names?}` (a flag it ignores, a box it leaves); `board`, the render as it now stands, each change from there told on `GET /v1/events`. Its walk ends when the board's `ended.asks` names `ask`. It captures the project's boxes as they are, a snapshot kept in `project.db` by digest until it is done, and plans on that snapshot alone. Asks go at once. A render is walked here and drives `on`, whatever its tools: a machine runs the calls it's sent, with the files each is given. Of several machines in `on`, each job goes to whichever quotes the soonest finish ("Placement"), and to no other. An empty `on` is Calcifer's to say, as for a `cozy run` naming none (cl-894): the project's machines (`machines`), else every rental of yours up or on its way, another computer's that's up, and `local` last, stopped or not (`MachineList::render_set`); a stopped `local` starts to quote, so its start counts in its finish. The browser sends none but for Render here (`["local"]`).
  its operation if it has no state, and nothing else. `new`, or `n` over 1, also draws `n` new seeds for those named; a pinned one's state doesn't move.
  `--take`, `--in`: one asset's new take keeps the start of that take, or the one in use (`400 take_unknown`), for a function that fills `continue_from` from `take`: it gets that take's `video`, `latents` and `at_s`, and one its package didn't make is `409 take_not_continued`. `202 {id, path}`, or `200` when
  its key asked it already. The work goes on in the project's walk and is followed on its board.
- `POST /v1/projects/{id}/render-quotes` (cl-1066): the same body as `runs`, whose `on` is `new:<sku>`: one rental of `gpus` of that card (none: one) for every job it would send, priced as `POST /v1/run-quotes` prices one run's; `null` when it sends nothing to a machine. `runs` on `new:<sku>` with the same `gpus` and that quote's `agreed` keeps that rental with the render's ask (refused `quote_unagreed` without), and its walk orders it as it sends the first job, under the ask's key, its order's ask naming nothing of the project: a render that never begins buys nothing, a slow Hub reads as ordering, and a render canceled before its Hub took the order stops it. Its work goes there; nothing sent to a machine rents nothing.
- `POST /v1/projects/{id}/fit` `{names, with?}`: `{tools: [{tool, label, names, line, bytes}]}`. What a render of `names` on this computer alone would do poorly, a tool a row, said before it's sent. A tool is done poorly with no GPU when its function loads a model on one, as it would then run on the CPU, degraded; for local code, on a GPU its weights fill more than three quarters of (a published package's weights aren't known here: cl-1586); on a GPU that also draws the screen (the machine's status `gpus[].display`), which a render makes lag; and when its runs here take more than 3× and a minute longer than a rented card its release measured would (the card `faster` names, below; local code: another card it ran on). Its `bytes` are those of local code's models' releases, with a checkpoint on a box in place of its model's; 0 for a published package, or when the Hub doesn't say in 5 s. `line` says why, how long it takes here against a rented card when this computer ran it on one (else how long it took here), and that it slows the screen. Nothing asks it before a render (cl-1066): a render sent to `local` alone says the same line as it goes, and `cozy run` on `local` warns it; with another machine, the walk gives `local` nothing that needs a GPU it lacks, nor anything while its GPU draws the screen. Nothing is listed while `local` hasn't said what it has, for what loads no model or runs on no GPU, or for what Calcifer makes itself. What the Hub says is kept 10 minutes.
  Each box named (not `all`) also gets `estimates: [{name, machine, card, run_ms, basis, faster?: {run_ms, line}}]` (cl-1004),
  whatever its machines: where a render of it would go now (its project's machines, else the render set; each quoted as "Placement"
  quotes it, from what it last said, nothing started, updated or rented; the soonest finish as placement chooses it), its GPU (`card`,
  empty for none) and the run alone there (`run_ms`: its quote's finish less its start, no queue, install, download or load; 0 when
  nothing says, `basis` `none`). `faster` says what a rented card takes, when the machine runs it more than 3× slower and a minute
  longer than one would, or has no GPU for a function that loads a model on one (cl-1024): of the cards the Hub rents
  (one GPU of each), only those its benchmarks (its release's, or its source's) measured, never a scaled guess, the cheapest a render
  (price × time), the faster of those as cheap; its time there, and both times and its price an hour in a `line`. It informs: no card
  is named as the one to rent (cl-1548). A time where nothing of it ran
  (here and in `tools`) is what's typical on that card: this computer's runs on it, else its release's benchmark of that card (`basis`
  `reference`), else an estimate (`scaled`, th-377): another card's benchmark times how the two compare, the median of their time ratio
  over the functions both have benchmarks for in the cards kept here, the median
  of the cards so related, and no time where none is. `cozy run` says `scaled` as "estimated". A run's media seconds (every `duration` in its input),
  frames, megapixels, steps and tokens scale each, and the pictures it reads pick the benchmark most like it. The page shows `run_ms` beside Render from 15 s, and `faster` as a notice beside the list of cards to rent.
- `GET /v1/projects/{id}/benchmarks?package=`: `{benchmarks: [{function, gpu, gpus, request, warm_ms, cold_ms?, ran_on?, note}]}`
  (cl-1024): `package`'s (`[org/]name`) from this project's completed runs of its functions on a GPU, whichever release or local copy
  ran, grouped by function, GPU (as its driver names it), count and request (`JobSize::of` its input): each group with a warm run
  (its executor prepared before it started), its warm runs' median and its cold runs'. A package's `benchmarks.json`, which publish attaches, has the same form. Nothing is run.
- `POST /v1/projects/{id}/approve` `{name, version}`: `{name, noun, number, files, path, warnings?}`. `version` is a short run of digits, its version, or anything else a hash prefix, which pins any file of the project; `number` is 0 when it is no version's. Writes the version's main file's hash as that asset's `approved`.
  Makes any tool whose reads settled, with no machine.
- `POST /v1/projects/{id}/unpin` `{name}`: `{name, version?, warnings?}`. Takes its `approved` away. A constant, nothing but its file, keeps it (`400 project_edit`).
- `GET /v1/projects/{id}/legacy`: `{imported, pending}`, the project's old runs imported into its journal and those Calcifer's store still holds for it, after importing what it can as any read does. `cozy status` says it (cl-984).
- `POST /v1/projects/{id}/rename` `{from, to}`: `{from, to, versions}`, in one transaction. With `from` a box and `to` free, its name and every `<from>` and `<from.N>` change. What the project keeps of `from` is kept as `to`, a box it names now with no versions (`409 rename_taken`), and its canvas row moves. `400 project_name` when `to` can't be a name: it holds what a name can't, ends in `.` and digits, or is `self`. It happens at once, whatever is going, and changes nothing else: a render going says `to` from then on, what lands is `to`'s, and what reads it reads on. Nothing on disk moves. A name is no input: what read it stands as it did, each key written anew.
- `PUT /v1/projects/{id}/appearance` `{appearance: {theme, options?} | null}` (cl-1097): how the page looks with it open, over `GET
  /v1/appearance`; `null`: as everywhere. Kept in `project.db`'s `meta`, no history step and no export; `GET /v1/projects/{id}` says it
  as `appearance`, and every reader hears `project.changed` with `head`. `400 appearance_invalid`.
- `PUT /v1/projects/{id}/name` `{name}` (cl-1097): `{id, name, path}`. A project's name is its folder's (the index lists each by its
  folder; a locked one has no other), so its folder is renamed where it is, and its `project.db` takes the name as it next opens. Nothing
  of it may be open: an unlocked encrypted project locks first (no secret), and one rendering or saving a run's results is `409
  project_busy`. A folder of that name beside it: `409 project_name_taken`; `400 project_name`. Every stream hears `projects.changed`,
  and those showing it go on showing it.
- `DELETE /v1/projects/{id}` (cl-1097): `{id, name, path, trashed?}`. Its folder moved, whole, to the OS trash (freedesktop Trash,
  `~/.Trash`, the Recycle Bin; never deleted), `trashed` where it is now when the OS says. Its runs are canceled and an unlocked encrypted
  one locks first; a locked one needs no secret, as nothing of it is read. It leaves the index as a folder found gone does (cl-1031), and
  every stream hears `project.gone` and `projects.changed`. `503 project_trash` where no trash can take it (a Windows drive with no
  Recycle Bin).
- `DELETE /v1/projects/{id}/listing`: `{id, name, path}`. A project that's `away` leaves the index as one that's gone does, and the local machine forgets its runs. Its folder isn't touched; opened again from it, the project is back. `409 project_reachable` for one that isn't `away`.
- `PUT /v1/projects/{id}/machines` `{machines}` (cl-873): the machines its runs and renders go to, each to whichever of them finishes first, unless a run names its own `on`; `[]`: any machine. Each is `local` or a machine `GET /v1/machines` lists, by name or rental id (`404 machine_not_found`, `409 machine_ended`), kept by name once, an ending one too; `any` and `new` are `400 project_machines`. Kept in `project.db`'s `meta`, no history step and no export; `GET /v1/projects/{id}` says it as `machines`, and every reader hears `project.changed` with `head`. Answers `{machines, said?}`: as kept, and which of them this project's work passes over, and why. It's a preference, not binding as a named one is: when none of them can take a run it goes to another of the person's own, and a warning says so each time (cl-1861).
  A machine that ended leaves it at its next read (cl-920). With every one gone (ended or ending), a run or render naming none goes
  to this computer and this account's rentals (`render_set` without added machines, which may be other people's; cl-1066), and a
  render sent to them goes there too, saying so once (`said`, a warning: `rabou
  ended: it goes where it finishes soonest of …`). A send refused because its machine went that second (`machine_ended`,
  `machine_ending`: a pod releasing itself, or its Hub ending it) is placed again, never failed. `render_set` never holds a test pod, a
  rental whose GPU memory is capped: it runs only what names it.
- `DELETE /v1/projects/{id}/warnings/{warning}`: `{}`, the warning with that `id` dismissed, no file with it. `409 project_busy`, naming the run, while one it is of has yet to land its file; `404 warning_unknown`.
- `POST /v1/projects/{id}/reclaim` `{yes?}`: with `yes`, `409 leftovers_kept` for now, whatever is said of `yes` below, and nothing is deleted, for the reason of `leftovers/delete`. Without it, `{orphans, files, bytes, unrecorded?, deleted?, next?, lost?, unheld?}`. `unrecorded`: how many of the files nothing has a record of, which `yes` leaves. `unheld`: what runs left in `.runs/` that `files/` doesn't hold by its sha256, each `{path, sha256?, bytes}` (a folder has no `sha256`), which `yes` leaves: an output `files/` couldn't take stands there, where its run's record names it. `yes` clears discarded versions, and keeps what another version names, a clip of an Edit's version cut, or a `<name.N>` in any text reads, with its record, a deleted asset's too. `lost` says why `yes` would be `409 project_history_lost`: the project lists no version or run while `files/` holds what nothing names. Lists orphans and the files nothing else names; with `yes`, deletes them, an orphaned cut's film at the root too, and canvas rows nothing names (`409 project_busy` while it renders, or while a run from before its saved walk couldn't be read has yet to land its file). Never automatic.
- `GET /v1/projects/{id}/leftovers`: `{files, bytes}`, the newest first, each file `{path, sha256, media_type, bytes, made_at_ms, run}`: files that the project's own renders made, are still in `files/` under the name they were given, and that nothing uses any more: no box, no take on record, no run or render, no draft, no edit that undo or redo can bring back. Empty while that can't be told: a render's words can't be read, an edit is one that only a newer Cozy can read, or the project lists no version or run.
- `POST /v1/projects/{id}/leftovers/delete`: `409 leftovers_kept`, always, and nothing is deleted. One of them may be a take that its box lost, and nothing in the project tells such a file from one that somebody let go of.
- `POST /v1/projects/{id}/cancel` `{names}` (or `["all"]`): `{dropped?, canceled?}`. Drops their queued work and cancels their runs; nothing dropped is sent again.
- A render's `board` (in `GET /v1/projects/{id}`, and whole in `board.updated`, each job in `job.updated`): all a view needs, with no run to follow. The board a render ended on is kept in `project.db`, and is the project's `board` until another begins, across a close, a restart and a move; a copy of the folder, or another Calcifer, shows none of it. A walk's end is told before the next walk's board begins. `{seq, on, began_at_ms, elapsed_ms?, shots, jobs: [{id, asset, state, noun, number?, shot?, why?, gpus?, starts_at_ms?, ends_at_ms?, run?, machine?, started_at_ms?, took_ms?, stage?, detail?, fraction?, stalled?, preview?: {label, path}, path?, seconds?, error?}], ahead?, said?: [{level, message, names?}], errors?, ended?: {error?, rendered?: {takes, versions, elapsed_ms, execution_ms}, asks?}}`. `gpus`, `starts_at_ms` and `ends_at_ms` are its machine's quote ("Placement") for a job whose turn is next or that was sent, and once its run runs and says its time left, `ends_at_ms` is that (`eta_s`), the time the page shows. `seq` only rises: keep the highest heard. `jobs` go what has ended, then what is going, then what waits. `state`: `waiting`, `running`, `done`, `failed`, `canceled`, `not_sent`. `why` is a sentence: `after a, b`, `comes with c`, `waiting for a GPU, held by d`, `waits for pluto, ready in about 2 min` (held for a machine on its way, which `machine` names), or what came of it. `shot` is which of the render's `shots` it makes, 1 first, what's queued counted: a `kind: video` its package makes, not a cut or a still, the same number for the whole render, and `shots` grows only as another render joins. `stage` and `detail` say where it is: `segment 2/2, denoise`, `14/30`. `preview` is what the run has shown so far while it goes on, never its result. `said` is each line the render said, once, in order, `level` `info` or `warning`; a warning's `names` are the assets whose runs gave it. `errors` are what failed of no one asset (a job's failure is its `error`). `ended`: its walk is over, nothing it was asked is left to send or follow, and every take it made is whole here; `error` is the first failure, or when more than that was asked, `render_incomplete`: `rendered 6 of 15; 9 failed: <the first>`, with the command for the rest in `next`; `asks` are the renders it ended (`runs`' `ask`). A second run failing the same way on a machine stops what that render sends there, and cancels what it sent that has not begun.
- `GET /v1/projects/{id}/files/{sha256}.{ext}`: a file (Range, ETag its sha256). `GET /v1/projects/{id}/cuts/{cut}`: a cut or its `.otio`, as last made.
- `GET /v1/projects/{id}/canvas`: `{seq, cards: {name: {x, y, w?}}}`, the rows and the revision they're of. A name with no row isn't listed, and the page places it. `PATCH` `{cards: {name: {x, y, w?} | null}, placed?: {name: seq}}`: `{seq, kept?}`, these rows set and a null one gone, last move wins, to a hundredth, in one transaction, and `canvas` on `GET /v1/events`. A row in `placed` is the client's own working, a new box's place or a box pushed off another, with the revision of what it was worked out from (a read's `seq`, or the newest `canvas` it had heard): it is set only if no other client wrote that row after it, checked in the transaction (cl-800); one that was stands, and is answered in `kept` with its row now. A person's move goes unplaced. Nothing in it is an input. Each row records the revision and client (`Cozy-Client`) that wrote it.
- `GET|HEAD /v1/projects/{id}/thumbs/{sha256}?w=&strip=&preview=`: a thumbnail, with `Cache-Control: immutable`, `sha256` with or without its `sha256:`. A picture keeps its alpha (PNG; JPEG with none); a video gives a poster, or with `strip=<n>` (1 to 32) one JPEG of `n` frames side by side; a sound gives a waveform (PNG). `w` (default 480, 16 to 2048) is its width, or each frame's, and it is never wider than the file. A video's poster is the first of its frames at 20, 35, 50, 65 and 80% whose luma isn't flat (a spread under 12 of 255, so not black), else the busiest of them. `preview=true` gives a video's preview, whatever `w` and `strip`: 3 s from its poster's frame on, or to its end, at most 480 px on its longer side, silent, as H.264 MP4 with Range, for a page to loop on a hover. It is made once per file, as the video lands or is imported, else on its first ask. For an audio file, `preview=true` asks for a FLAC playback copy when the browser can't decode the original. This copy is generated on demand and keeps the source sample rate and channel count. `404 file_missing` when the project has no such file here, `400 thumb_failed` when ffmpeg can't read it, which is kept for a day. Made by Calcifer's own ffmpeg, a few at a time, and kept in the project's `.thumbs/`.

### Inspect a local take

`GET /v1/projects/{id}/inspect?take=leap.1&at=0,1.5s,3s&audio=true&motion=true` reads one existing
take under the project vault gate. A bare node resolves once to its approved take or newest completed take.
The reply includes the resolved take, take ID, media digest and project revision. Files missing locally stay
missing. The call never submits a model job or changes approvals.

Choose one of `at` (up to 32 source times in seconds), `frames` (1–32 spread across the picture stream) or
`frame` (one zero-based index). Without options, sample up to six pictures or analyze an audio-only file.
Each sample reports the frame, time in seconds from the first decoded presentation timestamp, requested
time where applicable and cell in the PNG sheet. Requests stay in input order, while distinct frames occupy
cells in chronological row-major order, starting at zero. Timestamps use ffprobe's microsecond precision.
An invalid selector or unavailable frame refuses the request. No clamping or silent substitution.

`audio=true` checks the first audio stream. `present=false` indicates no such stream. Measurements include
integrated LUFS, sample peak in dBFS when finite, and seconds of silence at or below −50 dB for at least
250 ms. The waveform is a mono preview. `motion=true` measures mean absolute luma change at 32 × 18 on
a 0–1 scale. Up to 32 local peaks exceeding 0.12 and three times the mean are possible cuts. Flashes and
fast motion can also cause peaks. Sheets and waveforms are local paths under the project's `.thumbs`
directory and are only usable while that view is available. Use short clips for review. The decoder scans
presentation timestamps and limits analysis to 30 minutes and 60,000 video frames.

### Tools and Calcifer
Calcifer fetches the external media tool it runs into `~/.cozy/tools` (pinned builds held to their sha256):
ffmpeg (renders, thumbnails, measures, cuts, clips), fetched by the installers (`cozy doctor --fix`) or at Calcifer start.
No route asks for it.

- `GET|PUT /v1/appearance` `{theme, options?}` (cl-1097): how the page looks everywhere, in `state.db`, for every page of this Calcifer: a
  theme and that theme's own options by name (Paper's `landscape`: `shown` or `hidden`); a project's own (`PUT
  /v1/projects/{id}/appearance`) is over it. `null` until it's set. Every stream hears `appearance`. `400 appearance_invalid`.
- `POST /v1/down`: `{stopping: true, owed}`. Admission closes, mutations in flight finish, every stream ends,
  then the server. Machines keep what they accepted; the next Calcifer resumes `owed`. Never refused.

### Vault operation progress and reconnection

`PUT /v1/projects/{id}/vault/operations/{operation}` accepts the existing `VaultAsk`
body and immediately opens a private SSE response. The caller chooses one random
operation ID and reuses it when reconnecting. Events are `VaultEvent` values:
`accepted`, `progress`, then exactly one `completed` or `failed`. `accepted` means
the request was received; it is not a successful conversion. The worker durably
records its ID and metadata binding before changing storage. It sends phases and
copied-file/byte counts and total file/byte counts while working. Totals are zero
until the source inventory is complete, then exclude skipped media and SQLite
WAL/SHM files. Metadata-protection and compaction phases remain explicit after
file copying finishes; ordinary SSE comments keep the connection alive.

Repeating that PUT attaches to the same operation instead of executing it again.
Only the ID, metadata digest and terminal state are durable; no credential,
request body, recovery secret or content filename is recorded. After a real
Calcifer crash, a known ID whose reply is unavailable returns a typed interruption
or expired-result error, so the client does not repeat a possibly committed
storage change. The user can inspect vault status and start a new operation.

Completed private replies are held in memory for at most 15 minutes, time asleep
included and a clock set back not counted, and can be discarded sooner with
`DELETE` on the operation URL. The app and `cozy` send it once they have read the
reply; `cozy` keeps one with a new recovery secret until it has shown the secret or
saved it to `--recovery-out`. A lock discards a reply too, unless it holds a new
recovery secret, which no other reply does: that one keeps the secret and loses the
view path and file names. An encryption or key change that has replaced the keys
answers `completed`: `unfinished` says what couldn't be done after it, such as
reopening the project. These events never go through global SSE,
history, outboxes or the ordinary response cache. The original JSON
`POST /v1/projects/{id}/vault` remains supported for older clients.

Omitting `idle_timeout_s` uses 1800 seconds (30 minutes) for creation/unlock.
An explicit zero disables idle expiry; explicit durations and the separate absolute
maximum remain unchanged. Existing unlocked sessions retain their current policy: an `unlock`
or a `rotate` of one keeps each time it doesn't name, and an unnamed maximum still counts from when it
was opened. One that passes while `rotate` runs leaves the project locked, with its new key.

`encrypt` and `rotate` always remove the source once the replacement is verified; no field keeps
a plaintext copy. A conversion leaves no stage, moved-aside source, receipt or runtime folder
behind; one interrupted is recovered at the next start or open.

Conversion validates its source before copying media. A dangling legacy link
under `files/` is omitted and returned in `skipped_files`; its project-state
reference remains missing. Readable external links and unsupported entries
still refuse with their relative path instead of silently importing outside data.

## CLI verbs and their calls

The CLI resolves the current directory to an existing project and sends its absolute path as the routes' `{id}`. `cozy new <directory>` accepts a relative or absolute destination and creates an encrypted project by default through `POST /v1/projects`. Pass `--unencrypted` to initialize a project alongside existing files. Function execution and `cozy status` require an existing project. Metadata-only `cozy run --describe` does not create a project or require a new passphrase. API clients can also use a project name or id. The browser provides asset import, editing, rendering, export and history through the project endpoints described above.

| Verb | Calls |
|---|---|
| `cozy new <directory>` | `POST /v1/projects` with the selected absolute path |
| `cozy open [--port PORT]` | current directory, `GET /v1/projects/{id}?assets=false` for its id; starts a private window of the user's browser (`$BROWSER`'s, else the default's, else an installed one's: `--incognito`, `--inprivate`, `--private-window`) at the page's URL (`/p/<code>`) and prints it; with none, prints it and opens nothing; `--json` prints it and starts none |
| `cozy status` | project health, warnings and suggested actions from `GET /v1/projects/{id}`; `cozy status dismiss` ends the warnings that have an `id` |
| any verb, Calcifer of another version | `POST /v1/down`, then the installed cozy's Calcifer started |
| `cozy run <target> [inputs] [flags]` | `HEAD`/`PUT /v1/files/sha256:<hex>` for each file and folder it names, and local code's tree, `POST /v1/run-quotes` (`--on new:<card>`), `POST /v1/runs` (again after a `preparing` install), then `GET /v1/runs/{id}/events`; `-o DIR`, each output `GET /v1/runs/{id}/outputs/{name}`; `--previews DIR`, `GET /v1/runs/{id}/preview` each second while it runs |
| `cozy run <target> --describe`, `cozy run <package>` | local code's tree `PUT`, `GET /v1/targets` (`tree`, `at`) |
| `cozy run ls` | `GET /v1/projects/{id}/runs` (`--all`: each project's, `GET /v1/projects`); live: `GET /v1/events`, then the same |
| `cozy run watch <run> [-o DIR] [--previews DIR]` | `GET /v1/runs/{id}?detail=full`, `GET /v1/runs/{id}/events`; `-o DIR`, each output `GET /v1/runs/{id}/outputs/{name}` (a folder's tree, then `?member=`); `--previews DIR`, `GET /v1/runs/{id}/preview` each second while it runs |
| `cozy run cancel <run>` | `GET /v1/runs/{id}`, `POST /v1/runs/{id}/cancel` |
| `cozy login <email>` | `GET /v1/account`; `POST /v1/account/codes` (`sign_in`), `POST /v1/account/codes/{id}`; `PUT /v1/account/name` while unnamed |
| `cozy login --export FILE` | `POST /v1/account/codes` (`export`), `POST /v1/account/codes/{id}`; the CLI writes the file |
| `cozy login --key FILE` | `PUT /v1/account/key`; `PUT /v1/account/name` while unnamed |
| `cozy logout [--everywhere]` | `DELETE /v1/account`; with `--everywhere`, `POST /v1/account/codes` (`sign_out_everywhere`), `POST /v1/account/codes/{id}` |
| `cozy whoami` | `GET /v1/account` |
| `cozy model ls [query]` | `GET /v1/models` |
| `cozy model ls --on` | `GET /v1/machines/{name}/models`; `--on all`: `GET /v1/machines` |
| `cozy model uninstall [--on]`, `cozy lora uninstall [--on]` | `POST /v1/machines/{name}/models/remove` (default `local`) |
| `cozy model show`, `cozy lora show` | `GET /v1/models/{org}/{name}/headers` |
| `cozy model edit` | `PATCH /v1/models/{org}/{name}` |
| `cozy model publish` | `POST /v1/models/{org}/{name}/releases` |
| `cozy model delete` | `DELETE /v1/models/{org}/{name}[/releases/{v}\|/commits/{c}]` |
| `cozy model install` | a file `HEAD`/`PUT /v1/files/sha256:<hex>`, `POST /v1/runs` of `cozy/model_download` (`POST /v1/run-quotes` first for `new:<card>`); `GET /v1/runs/{id}/events` |
| `cozy model upload` | a file or folder `HEAD`/`PUT /v1/files/sha256:<hex>`, `POST /v1/runs` of `cozy/model_upload` (`POST /v1/run-quotes` first for `new:<card>`); `GET /v1/runs/{id}/events` |
| `cozy model quantize` | `--package ./dir`, its tree `PUT`; `POST /v1/runs` of `cozy/model_quantize` (`POST /v1/run-quotes` first for `new:<card>`), again while `preparing`; `GET /v1/runs/{id}/events` |
| `cozy package ls [query]` | The built-in packages, from the binary; `GET /v1/packages` |
| `cozy package show` | A built-in package, from the binary; else `GET /v1/packages/{org}/{name}` |
| `cozy package ls --on` | `GET /v1/machines/{name}`, `GET /v1/machines/{name}/packages?fresh=true`; `--on all`: `GET /v1/machines` |
| `cozy package install` | local code's tree `PUT`, `POST /v1/runs` of `cozy/package_install` (`POST /v1/run-quotes` first for `new:<card>`); `GET /v1/runs/{id}/events` |
| `cozy package uninstall` | `POST /v1/runs` of `cozy/package_remove`; `GET /v1/runs/{id}/events` |
| `cozy package yank [--undo]` | `POST` (`DELETE`) `/v1/packages/{org}/{name}/releases/{release}/yank` |
| `cozy package publish` | the package's tree `PUT`, `POST /v1/runs` of `cozy/package_publish`, `GET /v1/runs/{id}/events` |
| `cozy get` | `GET /v1/projects/{id}`: one line per node |
| `cozy get NAME…\|NAME.N\|--all [--takes]` | `GET /v1/projects/{id}/nodes?names=&takes=`, printed as YAML |
| `cozy explain [KIND\|TOOL[.FIELD]] [--schema]` | `GET /v1/tools?project=`, and with `q` its package for a tool not listed; words or JSON Schema 2020-12 made here from each tool's fields |
| `cozy apply -f FILE [--force-conflicts]` | each take's `file:` `HEAD`/`PUT /v1/project-files/sha256:<hex>`, `POST /v1/projects/{id}/apply`; the file is rewritten from its `merged` (`-f -`: on stdout) |
| `cozy diff -f FILE` | the same, `dry_run` |
| `cozy delete NAME…` | `GET /v1/projects/{id}`, then `DELETE /v1/projects/{id}/assets/{name}` each, under one `Cozy-Edit` |
| `cozy render NAME… [--on M,…\|new:<card> [--gpus N]] [-n N] [--pickup '<NAME.N>@FRAME']` | `GET /v1/projects/{id}`; `--pickup`, `GET /v1/projects/{id}/assets/{name}` and `GET /v1/tools?project=` for the frames it lands on; `GET /v1/events` showing the project (`PUT /v1/events/{stream}`), then `POST /v1/projects/{id}/runs` (`--on new:<card>`: `POST /v1/projects/{id}/render-quotes` first, agreed), followed until the board's `ended` names its ask. Stopping it never cancels the render |
| `cozy key [KEY]` | current directory, `GET /v1/projects/{id}/address`, `GET` (`PUT`) `/v1/projects/{id}/key` |
| `cozy config [list\|get KEY\|set KEY VALUE]` | `GET /v1/settings`; `set`, then `PUT /v1/settings` |
<!-- each PR adds its verbs' rows -->
| `machine use [MACHINE,...]` | current directory, `GET /v1/projects/{id}/address`, `PUT /v1/projects/{id}/machines` |
| `machine ls` | `GET /v1/machines?refresh=true`; on a terminal, `GET /v1/events`, then `GET /v1/machines` |
| `machine ls --history [--since D]` | `GET /v1/rentals?since_ms=` |
| `machine show <name>` | `GET /v1/machines/{name}`, its `jobs` among its fields; live on a terminal, as `ls` |
| `machine logs <name> [log] [--since D] [-f]` | `GET /v1/machines/{name}/logs/{log}?lines=&since_ms=` (SSE with `-f`). `logs local calcifer` reads Calcifer's log file, so it works while Calcifer is down |
| `machine rent` | `GET /v1/rental-skus` |
| `machine rent <sku>` | `POST /v1/rental-quotes`, `POST /v1/machines` (rent), then `GET /v1/events` until ready or ended |
| `machine end <name> [--force]` | `DELETE /v1/machines/{name}`, then `GET /v1/events` until ended |
| `machine keepalive <name>` | `POST /v1/machines/{name}/keepalive` |
| `machine update <name> [--engine V\|PATH] [--strassen PATH] [--source DIR]` | a file or source archive `HEAD`/`PUT /v1/files/sha256:<hex>`, `POST /v1/machines/{name}/update`, then its job's events |
| `machine add <name> <address>` | `POST /v1/machines` (add) |
| `machine authorize <key> [--remove]` | `PUT` or `DELETE /v1/machines/local/authorized-keys/{key}` |
| `machine ssh <name>` | `GET /v1/machines/{name}` for its address, then `ssh` here |
| `update` (moving `local` to the new cozy) | `POST /v1/machines/local/update` with `{"engine": {"version": V}}` |
