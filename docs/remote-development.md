# Build development edits on a rental

A development rental can compile Engine, Strassen, or both while keeping its downloaded models. The laptop reads Git paths and compresses one snapshot. Cozy transfers it through the existing file and machine update APIs. Cargo and the linker run on the worker in a warm incremental `CARGO_TARGET_DIR`. No SSH key is needed on owned dev rentals, while `scripts/dev-remote.sh` preserves SSH as an explicit escape hatch (`--ssh`) and fallback when Engine is down or unreachable.

## Prepare the controller and rental

1. Use a CLI and Calcifer that support source updates. Set `dev = true` at the top of `~/.cozy/config.toml` and restart Calcifer if you changed its configuration.
2. Run `cozy machine show NAME`. Look for a ready rental and `remote build  supported`. Only an owner's controller gets this capability from a Linux worker running a staged development Engine.
3. If the worker lacks support, install a compatible development binary once with `cozy machine update NAME --engine /path/to/compatible/linux/cozy`. Use an artifact for the worker's platform. Check `machine show` again after the restart.

Use a dedicated Creator checkout outside any Cozy project. Review the checkout and its dependencies because Cargo may execute their build scripts on your rental. Use `git add -N path/to/new.rs` to include a new file. For a rename, use `git mv` or add the new name to the index.

## Review and send

Run the following from the checkout root. The first command lists paths, uncompressed file sizes, total ZIP size and SHA-256 without uploading anything. Add `--json` for a machine-readable manifest.

```sh
cozy machine update NAME --source . --list-source

# Build both Engine and Strassen from one snapshot and activate them together.
cozy machine update NAME --source .

# Build only the CUDA executor and hot-swap it after active jobs drain (zero Engine restart).
cozy machine update NAME --source . --strassen .

# Rebuild only Engine and preserve any explicit standalone executor selection (works on a CPU rental).
cozy machine update NAME --source . --engine .
```

The `--remote-build` flag also remains supported with `--engine DIR` and/or `--strassen DIR`.

Cozy reads current file contents for indexed source paths, including unstaged edits. Deleted files disappear on the next sync. The [input list](../crates/api/src/machine.rs) covers Cargo manifests, the toolchain and lock file, native source under `crates/` and `vendor/`, and specific files embedded in those builds. It excludes WebUI source, model fixtures, media, untracked documents and build output. The CLI refuses links and common credential patterns. Review included changes yourself before sending them. A changed snapshot can require another full upload.

## Fast loop, SSH fallback, and remote tests

`scripts/dev-remote.sh` defaults to keyless `--source` for owned dev rentals and falls back automatically to SSH when an SSH host is given or the worker's Engine is down, unreachable, or pre-source-build:

```sh
# Keyless Engine control-plane hot-swap (default for owned dev rentals), with automatic SSH fallback
scripts/dev-remote.sh NAME
scripts/dev-remote.sh NAME --with-engine --watch
scripts/dev-remote.sh NAME --engine-only --watch

# Force keyless Engine control plane (no SSH fallback)
scripts/dev-remote.sh NAME --source

# Explicit SSH escape hatch (e.g., Engine crashed/down, --release, --with-llama, or direct user@host)
scripts/dev-remote.sh NAME --ssh
scripts/dev-remote.sh NAME --ssh --release --with-llama
scripts/dev-remote.sh root@1.2.3.4 --ssh --with-engine

# Run cargo test or cargo clippy remotely on the pod's warm CARGO_TARGET_DIR (~20s incremental, zero laptop RAM)
scripts/dev-remote.sh test NAME -p api -p cli --lib
scripts/dev-remote.sh test NAME --clippy --workspace --all-targets
```

Choose one watch command. Watchexec builds immediately, then queues a new snapshot for saves made during a build. Engine-only development also works on a CPU rental. Use `--cozy /path/to/cozy` to select a controller. Stop the watcher with Ctrl+C before ending the rental.

The worker preserves unchanged source timestamps and the incremental Cargo target. It skips compilation when the snapshot and selected products match a successful update still in its history. The initial build may download dependencies, install build tools through apt and provision the pinned Rust toolchain on a supported x86-64 Linux rental. The dev profile optimizes TensorFS for host conversions. Strassen builds use the worker's existing CUDA sidecars. Llama library and release-profile builds use `--ssh` or `--local`.

## Verify and recover

Use `cozy run watch RUN_ID --full` to rejoin an update after disconnecting. The update's log records the remote source transfer separately from compilation. The final `--json` summary includes local packing and staging times, the source digest, previous executable digests and the requested build products. Activation time covers installation through settlement when installation ran.

Compare the outcome to `cozy machine show NAME --json`. The field `status.engine_sha256` identifies the running Engine. The field `status.executor_sha256` identifies the executable selected for the next Strassen launch. It can match Engine when the unified binary handles both roles. A compiler error or failed healthcheck rolls back and leaves the previous executables in place. Rerun the original operation on that machine and inspect its output to verify actual execution. Keep both run IDs for comparison.

This update targets only the worker. It leaves the desktop installation alone. When finished, stop the watcher, run `cozy machine end NAME` for your test rental and confirm with `cozy machine ls`.
