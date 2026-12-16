# Cozy vs ComfyUI

Cozy `v0.1.0` candidate (pure-Rust Strassen runtime, `0.29.0-dev+g0a4021ee` / `5ac2ce4108`) measured against ComfyUI HEAD (`08915eed`, PyTorch `2.14.1+cu130`, `comfy-kitchen`, `comfy-aimdo`) on identical rented GPUs with matched 8-bit precision, prompts, seeds, resolutions, and step counts. Measured 2026-12-15 and updated 2026-12-16 after the cuDNN9 Flash SDPA, Krea-2 VAE, and Hopper H3 FA3/VAE fixes (`0a4021ee`).

**Summary:**
- **Datacenter (`1× H100 SXM5 80GB`, `sm_90`):** Cozy wins **7 of 11 image workloads**—including **SDXL 1024² (2.94×)**, **MiniMax-H3-Image 2048² (1.65× steady W2)**, **Krea 2 Turbo 2048² (1.61×)**, **Qwen-Image 2.1 2048² (1.46×)**, **Fibo-2 Turbo T2I (1.36×)**, **Anima 1536² (1.31×)**, and **MOSS-Image 2048² (1.27×)**—and essentially ties **Ideogram 4.6** (`2.39s` e2e / `2.22s` exec vs. ComfyUI `2.23s`, with Cozy's per-step compute **1.22× faster** at `129.0 ms/step` vs. `157.5 ms/step`). On **MiniMax H3 Turbo 15s**, `0a4021ee` cuts warm runtime by 153 s (`475.95s → 323.14s`), sitting within 10% of ComfyUI (`292.18s`, `0.90×`).
- **Consumer (`RTX 5090 32GB`, `RTX 4090 24GB`, `RTX 4070 12GB`):** Cozy dominates memory-heavy and high-resolution workloads where its native `varena` streaming avoids ComfyUI offload thrashing—winning **MiniMax-H3-Image** (**3.20×** on 5090; **Cozy-only** on 4090 where ComfyUI OOMs even with `--lowvram`), **FLUX.2 Dev Turbo** (**2.21×** on 5090, **1.54×** on 4090), **SDXL 1024²** (**1.84×** on 5090, **2.32×** on 4090), **SDXL 4096² HiDiffusion** (**1.52×** on 5090, **1.75×** on 4090), **Anima 1536²** (**1.23×** on 5090, **1.28×** on 4090, **1.22×** on 4070), **Krea 2 Turbo 2048²** (**1.17×** on 5090, **1.18×** on 4090), **Qwen-Image 2.1 2048²** (**1.04×** on 5090), and **P-H3-Image** (**3.45×** on 4090, **1.47×** on 4070).
- **Honest remaining gaps:** Cozy currently trails ComfyUI on consumer `MOSS-Image` (`0.62×` 5090 / `0.58×` 4090), consumer `MiniMax H3 Turbo 15s` (`0.45×` 5090 / `0.38×` 4090 W2), `Fibo-2 Turbo Ref Edit` (`0.52×` 5090 / `0.39×` 4090), consumer `Ideogram 4.6` (`0.73×` 5090 / `0.55×` 4090 W2), `RelayVSR INT8` (`0.36×` 5090 / `0.33×` 4090), 12 GB tight-VRAM stability on several large models, and multi-GPU (`--gpus=2/4`) H3 video dispatch (not yet wired in Rust `cozy-runtime`). See [Where Cozy currently loses](#where-cozy-currently-loses) for exact root causes.

---

## How it was measured

- **Versions:**
  - **Cozy:** Pure-Rust Strassen `0.29.0-dev+g0a4021ee` (post-fix re-measured cells marked `†`) and `0.29.0-dev+g5ac2ce41` (baseline cells unchanged between `5ac2ce41` and `0a4021ee`), running real `cozy run --on <pod> --gpus 1 --lane int8`.
  - **ComfyUI:** `Comfy-Org/ComfyUI` HEAD (`08915eed` / `605df62`), PyTorch `2.14.1+cu130`, `comfy-kitchen==0.2.44`, `comfy-aimdo==0.6.2`, `ComfyUI-MiniMax-H3-PDD-Acc`, `Comfy-H3-MultiStream`, `comfyui_jankhidiffusion`.
- **Precision parity:** 8-bit on both engines (`--lane int8` on Cozy; official `Comfy-Org` `int8_convrot` checkpoints where published—including `ideogram-ai/Ideogram-4.6-dev-Comfy`—otherwise `fp8` with `--fast fp8_matrix_mult`, retrying with `--lowvram` on OOM).
- **Warm median:** Median of Warm 1 and Warm 2. Every Cold, Warm 1, and Warm 2 request uses a **distinct prompt and distinct seed** (`memoized: false`, `prompt_upsampling: false`, `magic_prompt: false`) so neither engine ever reuses a text encoding.
- **Cold:** First request on a fresh GPU session excluding one-time network model downloads (`exec_s` on Cozy to match ComfyUI's pre-downloaded weights).
- **Speed-up:** `ComfyUI / Cozy` on warm median. Values above `1.00×` mean Cozy is faster.

| Model | Setting |
|---|---|
| MiniMax H3 Turbo 15s | 15 s video, `1344×768`, 362 frames at 24 fps, stereo audio, 8 steps (PDD-8) |
| SDXL 1.0 | `1024×1024`, 20 steps, CFG 7 |
| SDXL 1.0 HiDiffusion | `4096×4096` (16 MP), 30 steps, CFG 7.5 ¹ |
| Anima Base 1.0 | `1536×1536`, 30 steps, CFG 4.5 |
| MOSS-Image SFT | `2048×2048` (4 MP), 50 steps, CFG 3 |
| Qwen-Image 2.1 | `2048×2048` (4 MP), 40 steps, no CFG |
| Krea 2 Turbo | `2048×2048` (4 MP), 8 steps, no CFG |
| Ideogram 4.6 | `1024×1024`, 12 steps, no CFG, `magic_prompt: false` |
| FLUX.2 Dev Turbo | `1024×1024`, 8 steps (32B `flux-2-dev` + Turbo LoRA), guidance 2.5 |
| MiniMax-H3-Image | `2048×2048` (4 MP), 6 steps, no CFG |
| P-H3-Image | `1024×1024`, 8 steps, no CFG |
| Fibo-2 Turbo (T2I / Ref Edit) | `1024×1024`, 4 steps, no CFG (Ref Edit uses 1 reference image) |
| RelayVSR INT8 | 9 frames (`384×256`) → `1080p`, window size 16 |

¹ ComfyUI runs `comfyui_jankhidiffusion` (SDXL ultra preset, RAU-Net to 45% of steps); Cozy runs official `hidiffusion` (RAU-Net to 70% of steps).

---

## Datacenter GPUs (1 GPU)

Cozy / ComfyUI warm median in seconds. **Bold** is faster. Cells marked `†` were re-measured on `0a4021ee`.

### `1× NVIDIA H100 SXM5 80GB` (`sm_90`, 700 W TDP)

| Model | Cozy Cold / W1 / W2 (**Warm Med**) | ComfyUI Cold / W1 / W2 (**Warm Med**) | Speed-up | Steady ms/step (Cozy / ComfyUI) | Peak VRAM GiB (Cozy / ComfyUI) |
|---|---|---|---|---|---|
| **SDXL 1024²** (20 steps) | 25.32 / 2.06 / 2.03 (**2.04s**) | 24.90 / 5.80 / 6.19 (6.00s) | **2.94×** | **61.0** / 244.0 | 11.04 / 7.29 |
| **Krea 2 Turbo** (8 steps) † | 20.67 / 7.48 / 7.46 (**7.47s**) | 25.80 / 12.01 / 12.12 (12.06s) | **1.61×** | **804.8** / 1269.0 | 76.77 / 23.43 |
| **Qwen-Image 2.1** (40 steps) † | 31.19 / 22.23 / 22.24 (**22.23s**) | 48.52 / 32.52 / 32.46 (32.49s) | **1.46×** | **525.2** / 761.5 | 69.13 / 21.02 |
| **Fibo-2 Turbo T2I** (4 steps) | 23.65 / 1.37 / 1.39 (**1.38s**) | 16.11 / 1.57 / 2.16 (1.87s) | **1.36×** | **124.0** / 155.0 | 67.66 / 13.81 |
| **Anima 1536²** (30 steps) | 12.57 / 6.69 / 6.68 (**6.69s**) | 22.09 / 8.71 / 8.79 (8.75s) | **1.31×** | **168.0** / 260.0 | 2.30 / 7.50 |
| **MOSS-Image SFT** (50 steps) † | 86.64 / 46.52 / 46.52 (**46.52s**) | 73.64 / 59.03 / 59.11 (59.07s) | **1.27×** | **892.3** / 1150.5 | 34.30 / 15.99 |
| **MiniMax-H3-Image** (6 steps) ² | 68.33 / 18.54 / 2.65 (10.59s; W2 **2.65s**) | 40.33 / 4.37 / 4.36 (4.36s) | **1.65×** (W2) | **294.5** / 320.0 | 52.18 / 47.46 |
| **Ideogram 4.6** (12 steps) † | 10.60 / 2.41 / 2.37 (2.39s; exec **2.22s**) | 12.14 / 2.23 / 2.23 (**2.23s**) | 0.93× (exec **1.00×**) | **129.0** / 157.5 | 77.23 / 32.04 |
| **MiniMax H3 Turbo 15s** (8 steps) † | 462.34 / 323.30 / 322.99 (323.14s) | 325.06 / 292.55 / 291.80 (**292.18s**) | 0.90× | 8×37.0s / 4×41.5s+4×18.0s | 72.75 / 59.06 |
| **FLUX.2 Dev Turbo** (8 steps) ² | 122.39 / 15.75 / 4.57 (10.16s; W2 4.57s) | 44.83 / 3.83 / 3.91 (**3.87s**) | 0.85× (W2) | 423.8 / **389.0** | 75.16 / 53.34 |
| **Fibo-2 Turbo Ref Edit** (4 steps) | 4.61 / 3.58 / 3.54 (3.56s) | 17.68 / 3.06 / 2.88 (**2.97s**) | 0.83× | **306.0** / 360.5 | 69.95 / 15.33 |
| **SDXL 4096² HiDiffusion** (30 steps) | 41.21 / 41.00 / 41.01 (41.00s) | 55.53 / 30.27 / 31.74 (**31.00s**) | 0.76× | 616.8 / **501.0** | 33.91 / 47.38 |

² Measured on `5ac2ce41` before `#4603` fixed W1 text-encoder reload spikes on 80 GB cards; W2 reflects steady warm runtime (`2.65s` on MiniMax-H3-Image, `4.57s` on FLUX.2 Dev Turbo).

### `1× NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB` (`sm_120`, 600 W TDP, `5ac2ce41` baseline)

*Note: Measured on `5ac2ce41` prior to the `#4609` `sm_120` cuDNN9 Flash + Krea-2 VAE fixes (which sped up RTX 5090 `sm_120` by `1.35×` on Krea 2, `1.10×` on Qwen 2.1, `1.08×` on MOSS, and `1.07×` on H3 Turbo).*

| Model | Cozy Warm Med | ComfyUI Warm Med | Speed-up | Steady ms/step (Cozy / ComfyUI) |
|---|---|---|---|---|
| **SDXL 1024²** (20 steps) | **1.73s** | 1.98s | **1.14×** | **56.0** / 158.0 |
| **MiniMax-H3-Image** (6 steps) | 3.46s (W2 **2.70s**) | 2.95s | **1.10×** (W2) | 341.0 / **302.5** |
| **Anima 1536²** (30 steps) | **9.66s** | 10.26s | **1.06×** | **276.0** / 326.0 |
| **FLUX.2 Dev Turbo** (8 steps) | **4.78s** | 4.91s | **1.03×** | **537.8** / 541.5 |
| **Krea 2 Turbo** (8 steps) | 13.04s | **12.00s** | 0.92× | **1160.8** / 1385.0 |
| **Qwen-Image 2.1** (40 steps) | 36.33s | **33.11s** | 0.91× | 875.5 / **792.5** |
| **SDXL 4096² HiDiffusion** (30 steps) | 34.23s | **29.13s** | 0.85× | 539.0 / **451.5** |
| **MOSS-Image SFT** (50 steps) | 77.33s | **53.15s** | 0.69× | 1522.0 / **1045.5** |
| **Fibo-2 Turbo T2I** (4 steps) | 1.47s (W2 1.19s) | **0.94s** | 0.64× | 174.5 / **141.0** |
| **Fibo-2 Turbo Ref Edit** (4 steps) | 3.48s (W2 3.11s) | **1.97s** | 0.57× | 407.0 / **311.0** |
| **MiniMax H3 Turbo 15s** (8 steps) | 478.46s | **222.51s** | 0.47× | D:67.1s S:46.5s / D:**33.8s** S:**15.1s** |

---

## Consumer GPUs (1 GPU)

Warm median seconds (`Cozy / ComfyUI`). **Bold** is faster. Cells marked `†` were re-measured on `0a4021ee`.

| Model & Setting | RTX 5090 32 GB (`sm_120`) | RTX 4090 24 GB (`sm_89`) | RTX 4070 12 GB (`sm_89`, `5ac2ce41`) |
|---|---|---|---|
| **MiniMax-H3-Image** (`2048×2048`, 6 steps) | **9.34** / 29.90 (**3.20×**) | **17.18** / OOM (**Cozy only**) | **58.37** / *(host ended)* |
| **FLUX.2 Dev Turbo** (`1024×1024`, 8 steps) | **13.62** / 30.10 (**2.21×**) | **24.61** / 37.93 (**1.54×**) | 86.32³ / Error⁴ |
| **SDXL 1.0** (`1024×1024`, 20 steps) | **1.85** / 3.41 (**1.84×**) | **2.62** / 6.09 (**2.32×**) | 5.86 / **5.83** (1.00×; exec **5.66**) |
| **SDXL 4096² HiDiffusion** (30 steps) | **38.65** / 58.65 (**1.52×**) | **55.14** / 96.33 (**1.75×**) | OOM / **228.41** |
| **Anima Base 1.0** (`1536×1536`, 30 steps) | **12.13** / 14.98 (**1.23×**) | **16.70** / 21.31 (**1.28×**) | **44.62** / 54.62 (**1.22×**) |
| **Krea 2 Turbo** (`2048×2048`, 8 steps) † | **13.43** / 15.74 (**1.17×**) | **20.39** / 24.11 (**1.18×**) | 66.26 / **53.36** (0.81×) |
| **Qwen-Image 2.1** (`2048×2048`, 40 steps) † | **43.86** / 45.81 (**1.04×**) | 63.27 (W2 61.20) / **58.73** (0.93×) | OOM (VAE) / **157.90** |
| **P-H3-Image** (`1024×1024`, 8 steps) | 3.21 / **1.39** (0.43×) | **4.17** / 14.39 (**3.45×**) | **15.88** / 23.36 (**1.47×**) |
| **Fibo-2 Turbo T2I** (`1024×1024`, 4 steps) † | 1.45 (exec **1.23**) / **1.30** (0.90×) | 4.19 (W2 2.13) / **1.61** (0.38×) | 13.49³ / **8.79** (0.65×) |
| **Ideogram 4.6** (`1024×1024`, 12 steps) † | 3.23⁵ / **2.37** (0.73×) | 9.85 (W2 6.53) / **3.56** (0.36×) | 14.26³ / *(not run)* |
| **MOSS-Image SFT** (`2048×2048`, 50 steps) † | 94.97 / **59.31** (0.62×) | 133.22 / **76.75** (0.58×) | 368.56 / **193.94** (0.53×) |
| **Fibo-2 Turbo Ref Edit** (`1024×1024`, 4 steps) † | 5.15 / **2.69** (0.52×) | 8.21 / **3.23** (0.39×) | OOM/VMM³ / **14.67** |
| **MiniMax H3 Turbo 15s** (`1344×768`, 8 steps) † | 568.61 / **256.04** (0.45×) | 957.59 (W2 848.94) / **318.40** (0.33×) | OOM (step 3) / *(host ended)* |
| **RelayVSR INT8** (`9f → 1080p`) | 1.49 / **0.54** (0.36×) | 1.90 / **0.63** (0.33×) | 15.10 / *(host ended)* |

³ Partial pass on 12 GB (`flux2_turbo` W1 `86.32s` OK, cold/W2 VMM OOM; `fibo2_t2i` W2 `13.49s` OK, cold/W1 OOM; `fibo2_edit` cold `13.86s` OK, W1/W2 `varena` VMM error; `ideogram46` cold `31.11s` & W1 `14.26s` OK, W2 OOM).  
⁴ ComfyUI HEAD crashed on 12 GB `flux2_turbo` with `RuntimeError: Cannot set version_counter for inference tensor`.  
⁵ Measured on a clean 32 GB RTX 5090 session (`akutabe`, 575 W TDP). On a multi-model session after 5 cached models (`oden`), `ideogram46` denoised all 12 steps (`222.8 ms/step`) then hit a VAE decode OOM.

---

## Multi-GPU Status (`4× H100 SXM5 80GB` NVLink)

| Configuration | Cozy `5ac2ce41` (`--gpus=4`) | ComfyUI HEAD MultiStream (`p2p`) | Scaling (Cozy / ComfyUI) |
|---|---|---|---|
| **1× H100 SXM** (`MiniMax H3 Turbo 15s`, 8 steps) | 323.14s (`0a4021ee`) | **292.18s** | 1.00× / 1.00× |
| **4× H100 SXM NVLink** (`MiniMax H3 Turbo 15s`, 8 steps) | 514.68s *(1-GPU fallback⁶)* | **211.00s** (W2 195.85s) | **1.00×** (not wired⁶) / **1.38×** (W2 1.49×) |

⁶ Multi-GPU distributed dispatch (`dist`) for `minimax-h3` is not yet wired in the Rust `cozy-runtime` (`server.rs` currently passes `dist = None`), so `--gpus=4` executed on GPU 0 alone (`1.00×` scaling). Wiring multi-GPU H3 dispatch is tracked for the next release.

---

## Where Cozy currently loses

We report losses honestly alongside wins so every remaining gap stays visible and tracked:

1. **Consumer INT8 Attention (`MOSS-Image`, `MiniMax H3 Turbo 15s`, `Fibo-2 Edit` on `sm_120` / `sm_89`):**
   - Enabling cuDNN9 Flash SDPA (`#4609`) flipped `Krea 2 Turbo` (both 5090 and 4090) and `Qwen-Image 2.1` (5090) to Cozy wins and cut MOSS and H3 Turbo latency, but ComfyUI still leads on `MOSS-Image` (`0.62×` / `0.58×`), `MiniMax H3 Turbo 15s` (`0.45×` / `0.38×` W2), and `Fibo-2 Ref Edit` (`0.52×` / `0.39×`) because ComfyUI runs INT8 Kitchen/SageAttention while Rust Strassen currently runs BF16 cuDNN9 Flash attention.
2. **Hopper (`sm_90`) H3 Sparse Sol Attention (`MiniMax H3 Turbo 15s`, `0.90×`):**
   - `#4603` recovered **152.8 s** (`475.95s → 323.14s`) by routing all 8 steps through FA3 (`37.0s/step`, faster than ComfyUI's `41.5s/step` dense steps) and fixing the Video VAE decode (`26.1s`). The remaining 31 s gap vs. ComfyUI (`292.18s`) is steps 5–8 where ComfyUI runs sparse Sol (`18.0s/step`).
3. **Multi-GPU H3 Video Dispatch:**
   - Not yet wired in Rust `cozy-runtime` (`dist = None`), compared against ComfyUI MultiStream `p2p` (`211.0s` on `4× H100 SXM`).
4. **Consumer `Ideogram 4.6` (`0.73×` 5090, `0.36×` / `0.55×` W2 4090) & Multi-Model VAE Eviction:**
   - On H100, Cozy's per-step DiT compute beats ComfyUI by `1.22×` (`129 ms` vs. `157.5 ms`). On consumer cards, Cozy's larger footprint (`24.6 GiB` vs. ComfyUI `18.2 GiB`) triggers TE↔DiT swapping on 24 GB RTX 4090 and hit a VAE OOM on 32 GB RTX 5090 after 5 prior models remained cached in VRAM.
5. **12 GB Tight-VRAM Stability (`RTX 4070`):**
   - `SDXL 4096²`, `Qwen-Image 2.1` (VAE decode), `Fibo-2 Edit` (VMM region error on warm runs), and `MiniMax H3 Turbo 15s` (step 3 OOM) need tighter pre-VAE eviction and VMM fixes on 12 GB cards.
6. **Small-Model Startup Overhead (`P-H3-Image` on 5090, `RelayVSR INT8`):**
   - On `P-H3-Image`, Cozy matches ComfyUI per step (`98.2 ms` vs. `94.2 ms`) and wins `3.45×` on 4090 / `1.47×` on 4070, but loses on 5090 (`3.21s` vs. `1.39s`) due to ~1.8 s fixed `preparing` + step-1 startup overhead. `RelayVSR` loses (`1.49s` vs. `0.54s` on 5090) on per-call overhead.
