# Dev-only CLI features

Ours, not the official interface: in no `--help`, and refused unless `~/.cozy/config.toml` has, at
its top (above any `[section]`):

```toml
dev = true
```

Anyone may turn them on; the Hub does not gate them. Mark a new one in `src/dev.rs` (`DEV_ONLY`)
and list it here.

| Command | What |
|---|---|
| `cozy machine rent <sku> --provider runpod\|vast` | Quote and buy on that provider only. The Hub prefers a datacenter holding one of our NFS drives; the quote names provider and datacenter, and `cozy machine show` (`--json`: `rental.provider`, `rental.datacenter`, `rental.nfs_drive`) says where it landed and whether the drive mounted. |
| `cozy machine update <name> --strassen PATH` | Hot-swap the Strassen sidecars from a local sidecar file, `.tar.gz`/`.zip` bundle or artifact dir (Strassen release tags are no longer published). |
| `cozy machine update <name> --source DIR [--engine DIR] [--strassen DIR] [--list-source]` / `--remote-build` | Pack Git-indexed Cozy workspace build inputs into one reviewed ZIP, upload over the authenticated Engine control plane without SSH, compile incrementally on an owned Linux dev rental, and activate with drain/healthcheck/rollback (`docs/DESIGN.md`, cl-1350). `--list-source` prints the selected paths, sizes, and SHA-256 without uploading. |
| `cozy model show <org/name>[@release] --gpu CC[,CC…] [--components A,B]` | Only the lane a machine with those GPUs (compute capabilities: `8.9`, `12.0`) resolves, through the Hub's resolve Engine asks for a slot that takes encoded weights and reads those components, by capability alone (memory unasked). `--json`: `resolved {gpus, components, lane, checkpoint, reasons}`. |
| `cozy run <fn> --attention-capture SPEC` | The Runtime writes what its attention kernels receive, on the machine (xs-171's corpus): SPEC is JSON or `@FILE`, `{"dir": "/abs/path", "sites": ["<component>/<module path>" fnmatch, ...], "calls": [ordinal, ...], "heads": 4, "seed": 0}`. Under `dir/<request id>/`: `census.jsonl` (every call's shape, band and kernel) and one safetensors of the kept heads' Q/K/V per matching call. The run, and every child it calls, is never answered from the call memo. Needs Engine and TensorFS of the same build. |
| `cozy update --rc [TAG] [--to PATH]` | Download, verify against `rc-<ver>`'s `SHA256SUMS` (with `SHA256SUMS.old` fallback during CI swaps), probe `--version`, and atomically install the newest rolling RC `cozy` binary into the home's installed binary (`~/.local/bin/cozy`), keeping `.cozy-previous`, then restart Calcifer and adopt it on `local`. Omit `TAG` to follow the open RC (`rc-dev.yaml`); pass `rc-X.Y.Z` (or `X.Y.Z`) to target a specific RC prerelease. `--to PATH` leaves the checked binary at PATH and installs nothing, for `scripts/dev-local.sh`, which swaps it in itself. |

## A dev machine audits its CUDA graphs

`dev = true` in a machine's own config.toml (a pod's over `cozy machine ssh`) reaches each executor it starts: the Runtime
then runs every 16th replay of a region's CUDA graph against its call as written too, and a difference is a
`replay_mismatch` naming its cause. The release gate's `graphs` suite runs so.

## Rentals follow the open RC (cl-922)

With `dev = true`, each rental this computer orders runs the open RC's newest CI builds: the Runtime (with its
kernels), TensorFS and the `cozy` a machine runs. Each push to `rc/<x.y.z>` in cozy-runtime and cozy-creator puts them
on that repository's rolling prerelease `rc-<x.y.z>` (`rc-dev.yaml`, a few minutes after the push). Calcifer moves a
rental to them once it is ready, before its first run, and again as the RC moves, only while it has no work.
The rental fetches and checks the build itself; one whose cozy can't yet gets it from this computer. The open
RC is the minor after this cozy's release, or an RC build's own (`0.26.0-dev+g1a2b3c4d`: 0.26.0).

- `cozy machine show <m>` (and the panel) says `rc 0.29.0 current|behind|held|none: …`; a run on dev builds says
  `machine: <m> runs RC builds: cozy <sha>`.
- An update by hand that names software holds a rental where it is, the RC's own builds too. `cozy machine update <m>`
  with nothing named lets it follow the RC again: it moves unless its build is newer. `--engine <VERSION|PATH>` updates the `cozy` binary and
  `--strassen <PATH>` hot-swaps the Strassen sidecars (legacy Python `--runtime` and `--tensorfs` flags are removed).

## Retired: `[calcifer] packages` Python checkouts

Legacy Python package checkouts (`[calcifer] packages = "..."` with `pyproject.toml`/`uv.lock`) are retired and fail
loudly with `config_retired`. Machines run native Strassen runtimes and installed `.wasm` packages instead.
