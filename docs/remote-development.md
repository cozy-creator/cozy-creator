# Remote development from a Creator checkout

Use a development rental to build a change on its CPUs while retaining its downloaded models. The controller sends a compressed snapshot through Cozy's existing file transfer and owner-authorized update API. For the native path, rent without an SSH key. The laptop reads Git paths and compresses source. Cargo, linking and activation run on the worker.

## Setup

1. Enable `dev = true` at the top of the local Cozy configuration. Both the local CLI and Calcifer must include the source update feature.
2. Use `cozy machine show NAME` to verify the rental. It must run a Linux development build with source update support. A worker predating this feature needs a one-time engine upgrade through `cozy machine update NAME --engine /path/to/compatible/linux/cozy`. The engine binary must match the rental platform. The first source update cannot bootstrap a worker that lacks its protocol.
3. Run the next commands from a dedicated Creator checkout outside any Cozy project. Include new files in Git's index (intent-to-add works). The archive includes edited contents of tracked build inputs, removes locally deleted files on the next sync, and excludes ignored build outputs. Review the working tree before sending it to the rental. A compiler can execute build scripts in that source and its dependencies.

## Iterate

Use one of these commands with the actual rental name.

```sh
# Native model code and Strassen, keeping the engine running
cozy machine update NAME --remote-build --strassen .

# Engine, with a controlled service restart on a changed binary
cozy machine update NAME --remote-build --engine .

# Both from the same source snapshot, as one update
cozy machine update NAME --remote-build --engine . --strassen .
```

For repeat edits use `scripts/dev-remote.sh NAME --remote-build --watch`. Add `--with-engine` to build both, or use `scripts/dev-remote.sh NAME --engine-only --watch` for engine development on a CPU rental. Watchexec runs the first build immediately and queues changes made while a build is running. Stop the watcher with Ctrl+C before ending the rental.

The first build is cold. The remote dev profile optimizes TensorFS because loading some CUDA models converts billions of quantized values to BF16 on the host. The override is confined to the remote build command. The dev worker uses its existing compiler or provisions the pinned Rust toolchain on a supported x86-64 Linux rental. It may download build dependencies and install build tools with apt. Later builds preserve unchanged source timestamps and reuse the same incremental Cargo target. Each changed snapshot still transfers a full compressed source archive. The native runtime target builds `cozy-runtime` with CUDA, using the existing worker's sidecars. Llama library and release-profile builds still use the local build path.

## Verify the fix

Inspect `cozy machine show NAME` and the update outcome. For an interrupted connection, check the update's run before submitting another. A compilation error leaves the previous executables live. After activation, run the original project operation on the named machine and inspect the actual output. Preserve the failing and successful run IDs. Stop the watcher and end only the rental you started, using `cozy machine end NAME`, then confirm with `cozy machine ls`.

The worker's Cargo product serves the rental. It does not supply the desktop's bundled WebUI and vault helper. Local CLI and Calcifer changes require installing a controller build separately. A remote update does not change the local binary.
