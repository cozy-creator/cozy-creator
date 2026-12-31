# Cozy Creator

Cozy Creator makes pictures and videos with open models, on your own NVIDIA card or on a GPU you rent. It's one program, `cozy`, written in Rust: no Python, no PyTorch and no CUDA Toolkit to install.

- **A canvas in your browser:** boxes for prompts, pictures, shots and edits, and every take you've made of them.
- **A command line** for the same projects, for scripts and for agents.
- **Projects are encrypted** unless you choose otherwise.
- **Large models on small cards:** what doesn't fit into the card's memory is loaded piece by piece.

How it works inside is in [docs/DESIGN.md](docs/DESIGN.md). [BENCHMARKS.md](BENCHMARKS.md) compares an earlier build with ComfyUI.

---

## Install

Linux and macOS:

```sh
curl -LsSf https://tensorhub.com/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://tensorhub.com/install.ps1 | iex
```

Then open a new terminal, so that it finds `cozy`.

| Your computer | The canvas and the command line | Models on this computer | Models on a rented GPU or a Linux computer you've added |
|---|---|---|---|
| **Linux (x86_64)** | Yes | Yes, with an NVIDIA card (RTX 30, 40 or 50, or a data-center card from the A100 on) and its driver, 580.65.06 or newer | Yes |
| **Windows (x86_64)** | Yes | Not yet | Yes |
| **macOS (Apple Silicon)** | Yes | Not yet | Yes |

Intel Macs aren't supported.

The installer puts `cozy` into `~/.local/bin` and runs `cozy doctor --fix`, which installs what's missing: `git`, `ffmpeg`, and what encrypted projects need (FUSE on Linux, WinFsp on Windows, nothing on macOS). On a Mac without `git` it only names Apple's command for it, `xcode-select --install`. On Linux it asks before it uses `sudo`; where it can't ask, it names the command for you to run. Cozy keeps its state in `~/.cozy` and its caches in `~/.cache/cozy` (`~/Library/Caches/cozy` on macOS, `%LOCALAPPDATA%\cozy\cache` on Windows).

`cozy update` installs the newest release, `cozy update 0.1.0` a certain one. It checks the release's signature first. With Homebrew it's `brew upgrade cozy`.

---

## Quick Start

This makes a project and opens it in your browser:

```sh
cozy new garden
```

Later, `cd garden` and `cozy open` open it again.

A new project is **encrypted**: you choose a passphrase, and Cozy gives you a recovery secret. Keep that outside this computer, in a password manager or on paper. `cozy new --unencrypted garden` makes one without encryption. More in [PROJECT-ENCRYPTION.md](crates/calcifer/docs/PROJECT-ENCRYPTION.md).

### Rent a GPU

On Linux with a card that fits, you need neither an account nor a rental. Everywhere else, models run on a rented GPU or on a Linux computer you've added. To rent, you need a TensorHub account with credit.

| Command | What it does |
|---|---|
| `cozy login you@example.com` | Signs you in |
| `cozy machine rent` | Shows the cards and their prices; rents nothing |
| `cozy machine rent rtx-4090` | Shows the price and asks before it rents |
| `cozy machine ls` | Your machines, and what they cost |
| `cozy machine end NAME` | Ends a rental |

A rental with nothing to do ends by itself after 15 minutes.

### Run a model from the command line

Runs belong to a project, so call these inside its folder. The first run of a model downloads it: about 46 GB for the first picture below, 54 GB for the video. On your own computer Cozy always leaves 50 GB of the disk free, so have about 100 GB free to begin with. `cozy model uninstall` makes room.

Pictures, the second one with its inputs from a file:

```sh
cozy run flux.3-klein/image prompt='a lighthouse on a basalt cliff at dusk, oil painting' aspect_ratio=16:9 seed=7
cozy run qwen-image-2/image --input request.yaml seed=8
```

A video with sound:

```sh
cozy run minimax-h3/generate prompt='ocean waves breaking against coastal basalt cliffs, slow tracking shot' duration_s=5
```

Words:

```sh
cozy run qwen3.5/ask prompt='Why is the sky blue?'
```

Cut out the background, or enlarge to 4K:

```sh
cozy run birefnet/remove_background output_mode=rgba --file image=./character.png
cozy run seedvr2/upscale_image --file image=./photo.png
```

- `cozy run flux.3-klein/image --describe` shows every input and model it takes, and runs nothing.
- `--input request.yaml` reads the inputs from a file. Inputs on the command line go before it.
- `--file image=./photo.png` gives it a file of yours.
- `--model SLOT=REF` takes another model, `--lora REF` adds a LoRA.
- `--on local`, `--on <machine>` or `--on new:<card>` says where it runs. `new:` rents a GPU, at a price you agree to first. Without `--on`, Cozy takes the project's machines (`cozy machine use`), or else any it has.
- `-o <dir>` also saves the results there. `--json` prints JSON for scripts.
- Ctrl-C only stops watching. `cozy run watch <N>` goes on watching, `cozy run cancel <N>` ends the run.

### Models, LoRAs and your computer

| Command | What it does |
|---|---|
| `cozy package ls` | Lists what's built in, and packages on the Hub |
| `cozy model ls` | Searches the models on the Hub, and those you have |
| `cozy lora ls` | The same for LoRAs |
| `cozy top` | Shows what's running, live |
| `cozy doctor` | Checks this computer; `--fix` repairs |

---

## Built-In Models

`cozy package ls` lists them too, and `cozy run <package>/<function> --describe` says what one takes.

| Package | Functions | What it does |
|---|---|---|
| `flux.3-klein` | `image`, `generate`, `generate_turbo`, `upscale` | FLUX.3 Klein: pictures of up to 4 MP, and edits with up to 10 pictures as references |
| `qwen-image-2` | `image`, `generate`, `generate_turbo`, `upscale` | Qwen-Image 2.1: pictures at 4 MP, up to 16 MP, and edits with up to 10 references |
| `ideogram-4.6` | `image`, `generate` | Ideogram 4.6: pictures with writing in them, posters and logos, and edits |
| `minimax-h3-image` | `generate` | MiniMax-H3-Image: pictures of 4 to 20 MP in 6 steps, and edits with up to 16 references |
| `p-h3-image` | `generate`, `upscale` | P-H3-Image: pictures of 1 to 16 MP in 8 steps, and edits with up to 8 references |
| `minimax-h3` | `generate`, `edit`, `retake`, `upscale` | MiniMax H3: videos with sound, 5 to 15 s in one go and longer in several; edits of a video, and new takes of a part of one |
| `ltx-2.5` | `generate` | LTX 2.5: a video with sound from words alone, 1 to 20 s, at 1080p up to 12 s. New, and tried on few scenes so far |
| `orbit` | `orbit` | A camera's way once around the subject of a picture (MiniMax H3 with ORB360) |
| `birefnet` | `remove_background` | Cuts out the subject of a picture: transparent, on white, or as a mask |
| `seedvr2` | `upscale_image`, `upscale` | SeedVR2: restores and enlarges pictures and videos to 1080p, 1440p or 2160p |
| `relayvsr` | `upscale` | RelayVSR: enlarges videos to 1080p, 1440p or 2160p |
| `qwen3`, `qwen3.5`, `qwen4` | `ask`, `caption`, `write` | Qwen's language models: answer, describe pictures and videos, write |

`cozy/edit` cuts videos and pictures into one film (`.mp4` and `.otio`). It runs on your computer, on every system, and needs no GPU.

---

## Projects

A project is a folder with a database, `project.db`, and its files. You work on it in the browser, agents and scripts work on it as YAML, and both see each other's changes:

| Command | What it does |
|---|---|
| `cozy get` | Lists the project's boxes, one a line |
| `cozy get shot_2 -o shot_2.yaml` | Writes one box with all its fields into a file |
| `cozy diff -f shot_2.yaml` | Shows what your changes would do; writes nothing |
| `cozy apply -f shot_2.yaml` | Merges them in; Undo in the browser takes them back |
| `cozy render shot_2` | Renders it |
| `cozy explain` | Says what such a file can hold |
| `cozy explain --guide` | Says how to write prompts for each model |

**On several computers:** `cozy machine share --tier vault` on one and `cozy machine join` on the other pair them. `cozy vault sync` and `cozy vault clone` then copy an encrypted project between them, encrypted all the way.

**For programs that speak OpenAI's API:** every open project answers `POST /v1/projects/<id>/openai/responses` and `GET /v1/projects/<id>/openai/models` at `http://127.0.0.1:8818`, for programs on this computer, with no key. The answers come from the Qwen models on your machines.

More: [PROJECT.md](crates/calcifer/docs/PROJECT.md) · [PROJECT-ENCRYPTION.md](crates/calcifer/docs/PROJECT-ENCRYPTION.md) · [CALCIFER-API.md](crates/calcifer/docs/CALCIFER-API.md) · [the cozytensors format](crates/tensorfs/spec/cozytensors.md)

---

## Your Own Workflows

A package of your own is a `.wasm` module that calls models and tools. It runs in a sandbox, with no access to files, the network or other programs but through Cozy. `cozy run ./dir/function` runs one from a folder.

- **Rust:** `crates/cozy-sdk`, for `wasm32-wasip2` and for programs of your own. Example: [examples/hero-shot-workflow](examples/hero-shot-workflow).
- **TypeScript:** [sdk/ts](sdk/ts), and **Python:** [sdk/python](sdk/python), for programs that call Cozy. Neither needs other packages.

The SDKs aren't on crates.io, npm or PyPI yet: use them from this repository.

---

## Build & Local Development

Needs the Rust toolchain that `rust-toolchain.toml` names, and Node with `pnpm` 11 for the page in `web/app`. The first line builds that page, which `cozy` carries inside:

```sh
web/build.sh
cargo build --release -p cozy --features dev-unpinned-kernels
```

### Workspace Layout

- **Product & Control Plane:** `crates/cozy`, `crates/cli`, `crates/calcifer`, `crates/cozy-runtime`, `crates/api`, `crates/executor-api`, `crates/needs`, `crates/platform`
- **Encrypted Projects:** `crates/project-vault`, `crates/project-mount`
- **Storage:** `crates/cozytensors`, `crates/tensorfs`, `crates/tensorfs-tools` (`tfs` CLI & offline converters)
- **Native Inference (Strassen):** `crates/varena`, `crates/strassen-kernels` (+ `codegen/`), `crates/strassen`, `crates/strassen-components`, `crates/strassen-media`, `crates/strassen-model`, `crates/gpu-worker`
- **Schemas, Plugins & SDKs:** `crates/cozy-plugin-spec`, `crates/cozy-inputs-derive`, `crates/cozy-model-catalog`, `crates/cozy-codegen`, `crates/cozy-package`, `crates/cozy-wasm-host`, `crates/cozy-sdk`
- **Active Model Crates:** `crates/models/{birefnet,flux-3-klein,gemma-lm,ideogram-4-6,ltx-2.5,minimax-h3,prompt-enhancer,qwen-image-2,qwen-lm,relayvsr,seedvr2}`
- **Web, SDKs & Verification:** `web/app` (React 19 + PixiJS 8 Canvas UI), `web/journeys` (Playwright UI tests), `web/player` (WebRTC player), `sdk/{ts,python}`, `crates/cozy-eval`, `crates/cozy-journeys`, `examples/{hero-shot-workflow,shot-planner}`, `crates/workflows`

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
rm -rfx ~/.local/bin/cozy ~/.cozy ~/Library/Caches/cozy "$(getconf DARWIN_USER_CACHE_DIR)cozy" ~/.config/cozy ~/Library/LaunchAgents/com.cozy-creator.calcifer.plist
```

Windows (PowerShell):

```powershell
Remove-ItemProperty HKCU:\Software\Microsoft\Windows\CurrentVersion\Run cozy-calcifer -ErrorAction SilentlyContinue
Get-Process cozy -ErrorAction SilentlyContinue | Stop-Process
Start-Sleep 3  # Windows frees cozy.exe a moment after Cozy ends
Remove-Item -Recurse -Force ~\.cozy, $env:LOCALAPPDATA\cozy -ErrorAction SilentlyContinue
Remove-Item -Force ~\.local\bin\cozy.exe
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
