# Build development edits on a rental

A development rental can compile Engine, Strassen, or both while keeping its downloaded models. The laptop reads Git paths and compresses one snapshot. Cozy transfers it through the existing file and machine update APIs. Cargo and the linker run on the worker. No SSH key is needed.

## Prepare the controller and rental

1. Use a CLI and Calcifer that support source updates. Set `dev = true` at the top of `~/.cozy/config.toml` and restart Calcifer if you changed its configuration.
2. Run `cozy machine show NAME`. Look for a ready rental and `remote build  supported`. Only an owner's controller gets this capability from a Linux worker running a staged development Engine.
3. If the worker lacks support, install a compatible development binary once with `cozy machine update NAME --engine /path/to/compatible/linux/cozy`. Use an artifact for the worker's platform. Check `machine show` again after the restart.

Use a dedicated Creator checkout outside any Cozy project. Review the checkout and its dependencies because Cargo may execute their build scripts on your rental. Use `git add -N path/to/new.rs` to include a new file. For a rename, use `git mv` or add the new name to the index.

## Review and send

Run the following from the checkout root. The first command lists paths, uncompressed file sizes, total ZIP size and SHA-256 without uploading anything. Add `--json` for a machine-readable manifest.

```sh
cozy machine update NAME --remote-build --strassen . --list-source

# Build the CUDA executor and hot-swap it after active jobs drain.
cozy machine update NAME --remote-build --strassen .

# Rebuild Engine and preserve any explicit standalone executor selection.
cozy machine update NAME --remote-build --engine .

# Build both from one snapshot and activate them together.
cozy machine update NAME --remote-build --engine . --strassen .
```

Cozy reads current file contents for indexed source paths, including unstaged edits. Deleted files disappear on the next sync. The [input list](../crates/api/src/machine.rs) covers Cargo manifests, the toolchain and lock file, native source under `crates/` and `vendor/`, and specific files embedded in those builds. It excludes WebUI source, model fixtures, media, untracked documents and build output. The CLI refuses links and common credential patterns. Review included changes yourself before sending them. A changed snapshot can require another full upload.

## Watch edits

```sh
scripts/dev-remote.sh NAME --remote-build --watch
scripts/dev-remote.sh NAME --remote-build --with-engine --watch
scripts/dev-remote.sh NAME --engine-only --watch
```

Choose one command. Watchexec builds immediately, then queues a new snapshot for saves made during a build. Engine-only development also works on a CPU rental. Use `--cozy /path/to/cozy` to select a controller. Stop the watcher with Ctrl+C before ending the rental.

The worker preserves unchanged source timestamps and the incremental Cargo target. It skips compilation when the snapshot and selected products match a successful update still in its history. The initial build may download dependencies, install build tools through apt and provision the pinned Rust toolchain on a supported x86-64 Linux rental. The dev profile optimizes TensorFS for host conversions. Strassen builds use the worker's existing CUDA sidecars. Llama library and release-profile builds still use the script's local build path.

## Verify and recover

Use `cozy run watch RUN_ID --full` to rejoin an update after disconnecting. The update's log records the remote source transfer separately from compilation. The final `--json` summary includes local packing and staging times, the source digest, previous executable digests and the requested build products. Activation time covers installation through settlement when installation ran.

Compare the outcome to `cozy machine show NAME --json`. The field `status.engine_sha256` identifies the running Engine. The field `status.executor_sha256` identifies the executable selected for the next Strassen launch. It can match Engine when the unified binary handles both roles. A compiler error leaves the previous executables in place. Rerun the original operation on that machine and inspect its output to verify actual execution. Keep both run IDs for comparison.

This update targets only the worker. It leaves the desktop installation alone. When finished, stop the watcher, run `cozy machine end NAME` for your test rental and confirm with `cozy machine ls`.
