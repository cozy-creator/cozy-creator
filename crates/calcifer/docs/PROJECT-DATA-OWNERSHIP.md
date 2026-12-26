# Project data containment

Required by Paul, 2026-11-11. This is the implementation contract for the active audit, not a statement that the current RC already meets it.

## Ownership

Paul, 2026-11-13 (cl-984): "1. project data is private 2. models / packages installed are machine-specific (not project
specific)". A project keeps its own data: its page state, run history, input and output files, and a run's scratch, encrypted
where the project is; locking hides it, deleting removes it. Installed packages (built-in Strassen/LLM runtimes and installed
`.wasm` packages), Strassen kernel sidecars, models, LoRAs and Hub weights are the machine's, shared by every project.
One Engine serves every project: its executors take any project's runs, each run's inputs and outputs in its
project's spool and store. Engine's journal keeps a project run's row; its payloads, its object
bookkeeping (uploads, uses, run objects, held memos) and what planning it left for the next run (its plan, and what the Hub
answered to the names in it: `plans`) are the project's, in `.vault-machine/objects.sqlite3`. So are the installations of an
encrypted project's own packages, which are in it too.

Paul, 2026-11-15: once an encrypted project is locked "there is no traces of it on the computer elsewhere, in any way. There are
no temp files leftover, no records of the prompts or the runs, etc." At lock, Engine retires every machine journal row of the
project's runs and every row its scope keyed. Calcifer's index holds only an opaque handle and the folder of an encrypted project,
unlocked or locked, so a list can offer Unlock (cl-1598), and its id too while a machine still has to be told of its lock
(cl-1064). While Calcifer has it open, its id, code and keys are in Calcifer's
memory, read from its own project.db and keybag. Locked, the list names it by the id and code in its own plaintext keybag (cl-1171); the handle
never leaves Calcifer. The `J1` encrypted-vault journey searches the disk for it, unlocked and locked (`crates/cozy-journeys`).


All project data that Cozy stores automatically belongs in the project's directory. For an encrypted project, durable contents belong inside its encrypted filesystem. This includes run identities and history, inputs, outputs, logs and errors, retry records, derived caches, source, execution scratch, browser project preferences and private execution bookkeeping. An encrypted outside journal or a hash-only outside execution index is still a violation.

Calcifer may retain a project reference consisting of its opaque identity, location and opaque route code. Names, last-use times, walking state, run counters and project-derived cache entries are not part of that exception. Unrelated installation, account and machine state remains independent; it must not contain project/run associations or content.

Project ownership is explicit before any submission or storage write. A locked, unknown or unavailable project must refuse; it cannot fall through to global maintenance state. Every run is a project's (cl-1028): one asked in no project is refused `not_in_a_project` before anything is done. Calcifer's jobs (installs, downloads, uploads, quantizations, updates, removals of machine-wide things) are no project's runs: state.db keeps one while it goes and as its machine's newest of its job type (install, download, upload, …) and outcome (completed, failed, canceled), with an ended machine for its 90 days, never as history. Runs in flight are read at start from each plaintext project's own project.db; nothing about them is kept outside it. Project run numbers are scoped to the project, while existing opaque run identities remain stable.

Code in no project is not project data (cl-990): a local `cozy.package/1` checkout installed, described or quantized from outside any project is a machine-wide package, as a Hub package is, through Calcifer's jobs and the machine's stores; calling it is a run, which needs a project (`cozy new <folder>`, then `cozy run ./<pkg>/<fn>` there). From a project, local package code is that project's. Calcifer's operations on a project's local packages run the same on Linux, macOS and Windows: their caches and scratch live in the project's view, and no process outlives the operation.

Choosing a remote machine or renting one retains the existing remote processing flow and creates a working copy on that machine. Local canonical history, staged inputs, downloaded outputs and local caches remain project-owned. The local mounted path and proof token are never sent to the remote worker. Provider storage and erasure are outside this local containment guarantee; no protected remote workspace is implied.

Local worker health verifies project identity, migrated journal/object storage and process ownership. Each actual private executor verifies its selected Runtime's inherited transport, exact process identity, seal and nonce before Start/Invoke. Storage health does not create a separate public SDK environment or launch an unrelated dry-run executor.

## Required storage and lifecycle

- Keep the complete controller journal in the existing `project.db`, alongside project state. Private worker journals, objects, code, temporary files and caches must use the verified project view. No public/global journal receives a private row or pointer.
- Keep live routing and view caches in memory only. Do not persist a second run index, operation tombstone, request replay, project usage record or mixed project log globally.
- On lock or deletion, stop admission, quiesce the project's work and readers, commit its own history, close all owned processes/mappings/database handles, retire live views and then close the encrypted filesystem. Failed cleanup is a failure or pending state, never a successful lock/deletion receipt.
- Resume project work after restart only through its authorized project storage. A closed project contributes only its permitted reference entry. Moving/copying a project carries its complete retained history.
- Require a verified project owner for every managed execution journal payload, input and output object and scratch path before accepting or uploading private data. This is a storage ownership contract, not a host OS sandbox for untrusted native processes (third-party packages execute inside the sandboxed `cozy-wasm-host` WebAssembly runtime).
- Global diagnostics may hold run identifiers, so that a problem can be traced. They must contain no project identifier, no name of a project, box, file or model of an encrypted project, and no path of one, payload, source error or arbitrary tool output. Retain project diagnostics through that project's storage or a transient authorized response.
- Project HTTP responses are non-cacheable, including ordinary project media, errors, ranges and replays. Application browser state must not persist project data outside the project. Browser history/profile ownership is an explicit policy decision, not something JavaScript can silently erase.

## Existing history and migration

Preserve existing records and identities. Copy a project's complete legacy record closure into its admitted storage, verify the durable result and record the import receipt there before retiring exactly matching global records. No global backup/quarantine may retain project data. A crash during migration must preserve the verified source or an idempotently recoverable committed project copy.

Locked, unavailable or ambiguously owned legacy records require a real ownership/unlock resolution. Do not discard them, guess their owner, or claim full containment while a retained legacy source still holds them. SQLite cleanup includes controlled WAL/journal/free-page copies; private filesystem cleanup includes managed temporary and rotated files.

Existing private payload bytes already live inside the project cipher; global SQL currently retains their pointers and other run metadata. Both the remaining metadata and genuinely outside plaintext copies must be addressed.

## Proof and limits

Use real CLI-created encrypted projects and a real local CPU function on an owned hosted fixture. Cover new and legacy storage, retry/restart/crash, move, lock, deletion, diagnostic failures, late browser responses and incapable workers. Scan raw and decoded application-controlled files/databases for private canaries and their IDs/derived forms, exempting only the project's own storage and exact reference columns. Receipts must not print private canary values or create their own outside copies.

The application can control its own writes and supported execution paths. It cannot retroactively guarantee forensic erasure of SSD sectors, OS swap/snapshots, independent backups, OS-owned crash capture, or records made by external applications. Deliberate exports, recovery copies, and external writes explicitly made by custom scripts are outside revocation. A full arbitrary-code OS sandbox is a separate feature and is not claimed here.

Current implementation findings and exact interface proposals are recorded in the task audit receipts. A source-only audit does not qualify migration of live user data; the real migration and failure paths must pass first.
