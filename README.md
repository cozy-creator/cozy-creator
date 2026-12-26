# Cozy Creator

Cozy Creator is a single native Rust binary (`cozy`) for running generative-media models, multi-step
workflows, and visual studio projects across your own Linux NVIDIA GPUs and on-demand rented GPUs —
with **zero Python, zero PyTorch, and zero host CUDA Toolkit install required**.

One `cozy` binary carries:

- **CLI (`cozy`)** — scriptable runs, model/LoRA discovery, GPU rentals, and agent-friendly YAML project authoring.
- **Calcifer** — local loopback controller (`127.0.0.1:8818`), encrypted SQLite + CRDT project store, embedded **React + PixiJS Canvas Web UI**, and a project-scoped **OpenAI Responses API**.
- **Engine** — deterministic multi-GPU scheduler (`batch`, `normal` and `interactive` runs, gang resizing, step-boundary checkpoints), peer machine pairing, and on-demand GPU rentals.
- **Strassen & `varena`** — native Rust inference engine (`strassen::author` + `strassen::exec`), per-GPU VMM VRAM manager targeting a 6 GiB floor, precompiled per-SM CUDA sidecars, and sandboxed `.wasm` workflow packages.
- **TensorFS & `cozytensors/2`** — pure-Rust content-addressed weight store with single-writer leases and execution-ready quantized checkpoints.

For the full `v0.30` architecture and current performance measurements, see [docs/DESIGN.md](docs/DESIGN.md)
(the earlier `v0.29` baseline comparison against ComfyUI is preserved in [BENCHMARKS.md](BENCHMARKS.md)).

---

## Install

Linux (`x86_64`, `aarch64`) and macOS (Apple Silicon `aarch64`; Intel Macs aren't supported):

```sh
curl -LsSf https://tensorhub.com/install.sh | sh
```

Windows (PowerShell, `x86_64` and `aarch64`):

```powershell
irm https://tensorhub.com/install.ps1 | iex
```

The installer places `cozy` in `~/.local/bin` (state in `~/.cozy`, caches in `~/.cache/cozy` on Linux,
`~/Library/Caches/cozy` on macOS, `%LOCALAPPDATA%\cozy\cache` on Windows) and runs `cozy doctor --fix` to set
up encrypted-project support (FUSE on Linux, WinFsp on Windows; macOS uses native encrypted APFS
sparsebundles), `git`, and `ffmpeg`.

| Platform | CLI, Calcifer, Canvas Web UI & Encrypted Projects | Local GPU Inference | Rented (`--on new:<card>`) & Paired Linux GPUs |
|---|---|---|---|
| **Linux (NVIDIA CUDA `sm_80`–`sm_121`)** | Supported | Supported (driver only — prebuilt per-SM sidecars + bundled CUDA runtime/cuDNN) | Supported |
| **macOS (Apple Silicon)** | Supported | Not enabled yet (`local_unavailable`) | Supported |
| **Windows (`x86_64` / `aarch64`)** | Supported | Not enabled yet (`local_unavailable`) | Supported |

`cozy update` updates to the newest release (`cozy update 0.30.0` for a specific version, `cozy update --sidecars`
to refresh kernel sidecars): it verifies the release's Sigstore attestation, restarts Calcifer, and updates
the local machine once idle. Homebrew installs update with `brew upgrade cozy`.

---

## Quick Start

```sh
cozy login you@example.com
cozy new garden
cd garden
cozy open                      # open the Canvas Web UI at http://127.0.0.1:8818
```

New projects are **encrypted by default** (enter a passphrase locally and keep the recovery secret in a
password manager or on paper). Pass `--unencrypted` to opt out (`cozy new --unencrypted garden`), or use
`--passphrase-file FILE|-` and `--recovery-out NEWFILE` for non-interactive creation. See
[PROJECT-ENCRYPTION.md](crates/calcifer/docs/PROJECT-ENCRYPTION.md).

### Run Models from the CLI

First-party native packages omit the `_/` namespace prefix on the CLI (`cozy run <package>/<function>`):

```sh
# Image generation & multi-reference editing
cozy run flux.3-klein/image prompt='a lighthouse on a basalt cliff at dusk, oil painting' aspect_ratio=16:9 seed=7
cozy run qwen-image-2/image --input request.yaml seed=8
cozy run flux.3-klein/image --describe                    # inspect all fields & model slots

# Video generation (joint audio-video)
cozy run minimax-h3/generate prompt='ocean waves breaking against coastal basalt cliffs, slow tracking shot' duration_s=5

# Native LLM / VLM (streams tokens as generated)
cozy run qwen3.5/ask prompt='Why is the sky blue?'

# Background removal (RGBA alpha) & upscaling to 4K
cozy run birefnet/remove_background --file image=./character.png
cozy run seedvr2/upscale_image --file image=./photo.png
```

Useful flags:

- `--input request.yaml` with inline `key=value` overrides.
- `--model SLOT=REF` (repeatable) and `--lora ...` to override model/adapter slots.
- `--file key=./path` to pass local media by content (Calcifer never reads arbitrary directories on remote machines).
- `--on <machine>`, or `--on new:<card>` to rent a Linux GPU at a price you agree to first (`cozy machine rent` lists the cards and prices; with `--max-price 1.10` it costs at most $1.10 an hour, or nothing is rented); omit `--on` to let Cozy route to the fastest available machine.
- `-o <dir>` downloads outputs; `--json` emits machine-readable JSON/NDJSON; Ctrl-C stops following without canceling the run (`cozy run watch <N>` reattaches).
- Local `.wasm` / `cozy.package/1` packages run as `./dir/function`.

### Machines, Models & LoRAs

```sh
cozy machine ls                # local, paired, and active rented GPUs
cozy machine rent              # list available GPU SKUs, then: cozy machine rent <sku>
cozy machine end <name>        # terminate a rental
cozy model ls                  # list & search Hub and local models
cozy lora ls                   # list & search LoRA adapters
cozy top                       # live interactive TUI for running jobs & GPU utilization
cozy doctor                    # check Calcifer, machine daemon, GPUs, and tools (`--fix` repairs)
```

---

## Built-In Native Models (`v0.30`)

All active built-in packages run natively in Rust on Strassen (no Python workers):

| Package (`_/` optional on CLI) | Public Entrypoints | Capabilities |
|---|---|---|
| `flux.3-klein` | `image`, `generate`, `generate_turbo`, `upscale` | FLUX.3 Klein T2I, multi-reference editing, dynamic 3-ch / 4-ch AlphaVAE RGBA pipeline |
| `qwen-image-2` | `image`, `generate`, `generate_turbo`, `upscale` | Qwen-Image 2.1 4 MP generation, multi-reference editing & restoration |
| `minimax-h3` | `generate`, `edit`, `retake`, `upscale` | MiniMax H3 joint audio-video (5–15 s) with multi-GPU Ulysses sequence parallelism |
| `orbit` | `orbit` | 360° camera orbit synthesis (MiniMax H3 + ORB360) |
| `minimax-h3-image` | `generate` | MiniMax-H3-Image 6-step 4–20 MP T2I & up to 16-reference editing |
| `p-h3-image` | `generate`, `upscale` | P-H3-Image 8-step 4–8 MP T2I & up to 8-reference editing |
| `birefnet` | `remove_background` | Foreground matting (transparent RGBA PNG/WebP, white backdrop, or alpha mask) |
| `seedvr2` | `upscale_image`, `upscale` | SeedVR2 7B one-step restoration & upscaling of pictures (keeps transparency) and videos to 1080p–2160p |
| `qwen3` / `qwen3.5` / `qwen4` | `ask`, `caption`, `write` | Native Rust Qwen3, Qwen3-VL, Qwen3.5 & Qwen4-35B-A3B MoE/GDN LLMs & VLMs (JSON schema constraints, reasoning budgets, MTP drafting) |

Zero-GPU project tools built into Calcifer: `cozy/edit` (timeline video cutting & `.otio` export) and `cozy/frame` (frame extraction).

---

## Projects, Canvas, Peer Sync & OpenAI Responses API

A project lives in a directory (`project.db` + `files/`) that humans edit in the browser Canvas (`cozy open`)
and agents edit as declarative YAML nodes over the exact same CRDT-backed store:

```sh
cozy get                                   # list nodes in the project
cozy get shot_2 > shot_2.yaml              # export node YAML with rev
cozy diff -f shot_2.yaml                   # preview merge without writing
cozy apply -f shot_2.yaml                  # merge edits back (conflicts detected, browser Undo works)
cozy render shot_2 film --on local         # render a node (joins an in-flight run so you never pay twice)
cozy explain --guide                       # inspect schema & authoring rules (`--schema`, `--catalog`)
```

- **Zero-knowledge peer sync:** Pair machines for encrypted project sync (`cozy machine share --tier vault`,
  `cozy machine join`, `cozy vault sync`, `cozy vault clone`) — peers replicate only ciphertext CRDT deltas
  and encrypted media blobs without exposing plaintext keys.
- **OpenAI Responses API:** Every open project exposes `POST /v1/projects/{id}/openai/responses` and
  `GET /v1/projects/{id}/openai/models` on Calcifer's loopback address (`http://127.0.0.1:8818/v1/projects/<id>/openai`)
  under OS-user socket auth, letting OpenAI-compatible SDKs and apps run plain-text conversations against
  local or rented Qwen models scoped to the project (chaining turns via `previous_response_id` or caller
  message history).

Detailed references:
[PROJECT.md](crates/calcifer/docs/PROJECT.md) ·
[PROJECT-ENCRYPTION.md](crates/calcifer/docs/PROJECT-ENCRYPTION.md) ·
[CALCIFER-API.md](crates/calcifer/docs/CALCIFER-API.md) ·
[cozytensors spec](crates/tensorfs/spec/cozytensors.md).

---

## Sandboxed `.wasm` Packages & Workflow SDKs

Custom multi-step workflows run inside Cozy's `#![forbid(unsafe_code)]` Wasmtime Component Model sandbox
(`crates/cozy-wasm-host`, WIT worlds `cozy:package@0.3.0`, `cozy:media@0.2.0`) with
no ambient filesystem, network, or process access:

- **Rust SDK (`crates/cozy-sdk`):** Dual-target native HTTP/2 and `wasm32-wasip2` — see [examples/hero-shot-workflow](examples/hero-shot-workflow).
- **TypeScript SDK (`sdk/ts`):** `@cozy-creator/sdk` zero-dependency HTTP/SSE workflow client.
- **Python SDK (`sdk/python`):** `cozy-sdk` zero-dependency pure-Python HTTP/SSE workflow client.

---

## Build & Local Development

Requires the pinned Rust toolchain in `rust-toolchain.toml` (`1.99.1`, edition 2024) and `pnpm` (`11.x`) for `web/app`:

```sh
# Local unpinned release build (official release builds supply Sigstore-attested COZY_KERNEL_PINS_FILE)
cargo build --release -p cozy --features dev-unpinned-kernels
```

### Workspace Layout

- **Product & Control Plane:** `crates/cozy`, `crates/cli`, `crates/calcifer`, `crates/engine`, `crates/api`, `crates/executor-api`, `crates/needs`, `crates/platform`
- **Encrypted Projects:** `crates/project-vault`, `crates/project-mount`
- **Storage:** `crates/cozytensors`, `crates/tensorfs`, `crates/tensorfs-tools` (`tfs` CLI & offline converters)
- **Native Inference (Strassen):** `crates/varena`, `crates/strassen-kernels` (+ `codegen/`), `crates/strassen`, `crates/strassen-components`, `crates/strassen-media`, `crates/strassen-model`, `crates/cozy-runtime`
- **Schemas, Plugins & SDKs:** `crates/cozy-plugin-spec`, `crates/cozy-inputs-derive`, `crates/cozy-model-catalog`, `crates/cozy-codegen`, `crates/cozy-package`, `crates/cozy-wasm-host`, `crates/cozy-sdk`
- **Active Model Crates:** `crates/models/{birefnet,flux-3-klein,minimax-h3,qwen-image-2,qwen-lm,relayvsr,seedvr2}`
- **Web, SDKs & Verification:** `web/app` (React 19 + PixiJS 8 Canvas UI), `web/journeys` (Playwright UI tests), `web/player` (WebRTC player), `sdk/{ts,python}`, `crates/cozy-eval`, `crates/cozy-journeys`, `examples/hero-shot-workflow`

### Local & Remote Dev Loops

- **Local Linux watch loop:** `scripts/dev-local.sh` (requires `watchexec`, `pnpm`, `jq`, `curl`) follows the RC, installs GitHub's newest build of it into `~/.local/bin/cozy`, and restarts `cozy-calcifer.service` once idle. With edits of your own under `crates/` it compiles the checkout instead (`--once` compiles it now).
- **Browser HMR:** Put `dev = true` at the top of `~/.cozy/config.toml` and `development_web = "127.0.0.1:5173"` under `[calcifer]`, restart Calcifer, run `pnpm --dir web/app dev`, and open via `cozy open`. Calcifer proxies Vite + HMR on its own origin; Vite serves no `/v1`.
- **Remote GPU hot-swap:** `cozy machine update <pod> --source .` (requires `dev = true` in `~/.cozy/config.toml`) or `scripts/dev-remote.sh <pod> [--with-engine] [--watch] [--ssh]` builds and atomically swaps binaries on a warm rented GPU pod.

See [crates/cli/DEV.md](crates/cli/DEV.md) for more development details.

---

## Remove Cozy

End active rentals first (`cozy machine ls`, `cozy machine end <name>`). If you enabled local dev services,
stop them first (`systemctl --user disable --now cozy-dev-local cozy-dev-web`).

Lock your encrypted projects (`cozy vault lock` in each): an open one can be read under the folders removed here, and deleting it there deletes the project's files.

Linux:

```sh
systemctl --user disable --now cozy-calcifer
pkill -f 'cozy (calcifer|machine|__cozy_vault)'
find ~/.cozy "${XDG_RUNTIME_DIR:-/tmp}/cozy" "/tmp/cozy-vault-$(id -u)" -xdev -type d -perm 0 -exec chmod 700 {} \; 2>/dev/null
rm -rf --one-file-system ~/.local/bin/cozy ~/.cozy ~/.cache/cozy "${XDG_RUNTIME_DIR:-/tmp}/cozy" "/tmp/cozy-vault-$(id -u)" ~/.config/cozy \
  ~/.local/share/bash-completion/completions/cozy ~/.config/fish/completions/cozy.fish
```

macOS:

```sh
launchctl bootout gui/$(id -u)/com.cozy-creator.calcifer
pkill -f 'cozy (calcifer|machine|__cozy_vault)'
find ~/.cozy "$(getconf DARWIN_USER_CACHE_DIR)cozy" -xdev -type d -perm 0 -exec chmod 700 {} \; 2>/dev/null
rm -rfx ~/.local/bin/cozy ~/.cozy ~/Library/Caches/cozy "$(getconf DARWIN_USER_CACHE_DIR)cozy" ~/.config/cozy ~/Library/LaunchAgents/com.cozy-creator.*.plist
```

Windows (PowerShell):

```powershell
Remove-ItemProperty HKCU:\Software\Microsoft\Windows\CurrentVersion\Run cozy-calcifer -ErrorAction SilentlyContinue
Get-Process cozy -ErrorAction SilentlyContinue | Stop-Process
Remove-Item -Recurse -Force ~\.local\bin\cozy.exe, ~\.cozy, $env:LOCALAPPDATA\cozy -ErrorAction SilentlyContinue
$path = ([Environment]::GetEnvironmentVariable('Path', 'User') -split ';') -ne "$HOME\.local\bin" -ne "$HOME\.cozy\bin"
[Environment]::SetEnvironmentVariable('Path', $path -join ';', 'User')
```

If an older installer added a line sourcing `~/.config/cozy/env.sh` (or `env.fish`) to your shell rc, remove
that line too. Homebrew installs: `brew uninstall cozy`, then the steps above.

---

## Why "Strassen"

Cozy's native Rust inference library (`crates/strassen`) is named **Strassen** for two reasons:

1. **Volker Strassen**, whose 1969 paper [*Gaussian Elimination is not Optimal*](https://doi.org/10.1007/BF02165411)
   proved that matrix multiplication can beat the textbook $O(n^3)$ bound — a fitting namesake for an
   inference runtime built around fast matrix multiplication and architecture-specific GPU kernels.
2. ***Straßen*** — the German word for "roads." Strassen is the road network underneath Cozy's models,
   routing weights streamed through `varena`, deterministic scratch arenas, segmented CUDA graphlets, and
   multi-GPU collectives so individual model crates stay thin and free of low-level GPU plumbing.

For the complete architecture — `strassen::author` & `strassen::exec`, C-ABI kernel sidecars
(`crates/strassen-kernels/csrc/include/strassen_kernels_abi.h`), unified `varena` VRAM management, single-writer TensorFS &
`cozytensors/2`, unified `Engine::NodeScheduler`, native `qwen-lm`, `.wasm` sandboxing, and verification
journeys — see [docs/DESIGN.md](docs/DESIGN.md).

## Research & Acknowledgments

Strassen, `varena`, and Cozy's native models draw on ideas from the following research and engineering work:

- **Fast matrix multiplication (namesake):** Volker Strassen (1969),
  [*Gaussian Elimination is not Optimal*](https://doi.org/10.1007/BF02165411), *Numerische Mathematik* 13, 354–356.
- **Breakable CUDA graphs:** Frederik Gossen (Meta, 2026), *Breakable CUDA Graphs*, PyTorch Conference
  North America 2026 ([`meta-pytorch/breakable-cuda-graphs`](https://github.com/meta-pytorch/breakable-cuda-graphs),
  building on SGLang's breakable CUDA graphs) — informed Strassen's segmented CUDA graphlet engine
  (`crates/strassen/src/exec/graphlets.rs`), partitioning compiled schedules into captured compute segments that interleave
  cleanly with async H2D weight transfers, host syncs, and multi-GPU Ulysses NCCL collectives over
  fixed-VA `varena` slabs.
- **CUDA graph memory safety & NCCL resilience:** Frank Lin (NVIDIA, 2026), *Memory Management in CUDA Graphs*,
  and Bruce Chang (NVIDIA, 2026), *Resilient PyTorch Distributed with NCCL Shrink and Revoke*, PyTorch
  Conference North America 2026 — informed Strassen's cross-stream lifetime rules, graph-aware pinned host
  memory handling, and `ncclCommRevoke` teardown ordering.
- **IO-aware and low-precision attention:**
  - Tri Dao (2023), [*FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*](https://arxiv.org/abs/2307.08691) (ICLR 2024).
  - Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao (2024),
    [*FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*](https://arxiv.org/abs/2407.08608) (NeurIPS 2024).
  - Jintao Zhang, Jia Wei, Pengle Zhang, Xiaoming Xu, Haofeng Huang, Haoxu Wang, Kai Jiang, Jianfei Chen,
    and Jun Zhu (2025), [*SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training*](https://arxiv.org/abs/2505.11594) (NeurIPS 2025).
- **Multi-GPU sequence parallelism:** Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang,
  Shuaiwen Leon Song, Samyam Rajbhandari, and Yuxiong He (2023),
  [*DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*](https://arxiv.org/abs/2309.14509) —
  extended in `strassen::dist` to arbitrary GPU counts.
- **Low-bit quantization & Hadamard rotations:**
  - Muyang Li, Yujun Lin, Zhekai Zhang, Tianle Cai, Xiuyu Li, Junxian Guo, Enze Xie, Chenlin Meng,
    Jun-Yan Zhu, and Song Han (2024), [*SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models*](https://arxiv.org/abs/2411.05007)
    (ICLR 2025; Nunchaku).
  - Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi,
    Dan Alistarh, Torsten Hoefler, and James Hensman (2024),
    [*QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*](https://arxiv.org/abs/2404.00456) (NeurIPS 2024).
- **Rotary embeddings, Diffusion Transformers, and Flow Matching:**
  - Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu (2021),
    [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864).
  - William Peebles and Saining Xie (2022),
    [*Scalable Diffusion Models with Transformers*](https://arxiv.org/abs/2212.09748) (ICCV 2023).
  - Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le (2022),
    [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747) (ICLR 2023).
  - Xingchao Liu, Chengyue Gong, and Qiang Liu (2022),
    [*Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*](https://arxiv.org/abs/2209.03003) (ICLR 2023).

---

## License

Cozy Creator is dual-licensed under either of:

- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE) or https://www.apache.org/licenses/LICENSE-2.0)
- **MIT license** ([LICENSE-MIT](LICENSE-MIT) or https://opensource.org/licenses/MIT)

at your option.

`cozy licenses` shows the licenses and notices of everything Cozy ships; so does the `NOTICES.txt` in each archive.
Third-party attributions and upstream kernel/helper notices are preserved in
[`crates/strassen-kernels/NOTICE`](crates/strassen-kernels/NOTICE),
[`crates/project-mount/helper/NOTICE.md`](crates/project-mount/helper/NOTICE.md), and
[`web/app/NOTICES.txt`](web/app/NOTICES.txt).

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this
repository by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.
