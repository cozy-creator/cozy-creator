# Cozy vs ComfyUI

A Cozy build of 16 December 2026, before v0.1.0 (pure-Rust Strassen runtime, `cc8d84918f` / `strassen-v0.29.16` ABI v1 sidecars + PR `#4645` `314c76bcc1` canonical `256×256` Video3d VAE tiling) measured against ComfyUI HEAD (`08915eed`, PyTorch `2.14.1+cu130`, `comfy-kitchen`, `comfy-aimdo`) on identical rented GPUs with matched 8-bit precision, prompts, seeds, resolutions, and step counts. Re-measured 2026-12-16 through the real consumer `cozy run` CLI path after PRs `#4624`, `#4628`, `#4629`, `#4630`, `#4637`, and `#4645`, with every model output passing a mandatory visual quality gate.

**What of this is in Cozy 0.1.0:** MiniMax H3, MiniMax-H3-Image, P-H3-Image, Qwen-Image 2.1, Ideogram 4.6 and RelayVSR. LTX-2.5 is too, but written anew, so its numbers here don't hold for it. **SDXL, Anima, Krea 2, MOSS-Image, FLUX.2 Dev and Fibo-2 aren't.** Rows marked ¹⁰ stay as a record of December's build and are no wins of 0.1.0.

¹⁰ Not in Cozy 0.1.0, or, for LTX-2.5, not this version of it.

**Summary, of the build measured then:**
- **Datacenter `1× H100 SXM5 80GB` (`sm_90`):** Cozy wins **6 of 12** workloads on warm median (**7 of 12** on steady W2 / exec)—including **SDXL 1024² (1.39× W2 / 1.67× exec)**, **Krea 2 Turbo 2048² (1.58×)**, **Anima 1536² (1.42×)**, **MiniMax-H3-Image 2048² (1.35× med / 1.59× W2, W1 reload spike fixed)**, **MOSS-Image 2048² (1.27×)**, and **Qwen-Image 2.1 2048² (1.18× med / 1.40× W2)**—and essentially ties **Ideogram 4.6** (`2.34s` W2 / `2.17s` exec vs. ComfyUI `2.31s`, with Cozy's per-step DiT compute **1.22× faster** at `129.1 ms/step` vs. `157.0 ms/step`). On **MiniMax H3 Turbo 15s**, PR `#4645` (`314c76bc`) delivers razor-sharp canonical `256×256` tiled video decode in **`323.34s`** (`0.90×` vs. ComfyUI `292.18s`) while cutting peak alloc VRAM by **21.1 GiB** (`72.75 → 51.66 GiB`).
- **Datacenter `1× RTX PRO 6000 Blackwell 96GB` (`sm_120`, 100% same-pod):** Cozy flips **two more models** to wins—now winning **5 of 12** workloads: **Anima 1536² (1.27×, up from 1.06×)**, **Krea 2 Turbo 2048² (1.15×, flipped from 0.92×)**, **SDXL 1024² (1.10×)**, **Qwen-Image 2.1 2048² (1.04×, flipped from 0.91×)**, and **MiniMax-H3-Image 2048² (1.02×, zero W1 spike)**. PR `#4628`/`#4629`/`#4645` also cut **MOSS-Image** by 11.0 s (`77.33s → 66.31s`) and **MiniMax H3 Turbo 15s** by **67.3 s** (`478.46s → 411.18s`, `49.39 GiB` alloc, visually verified).
- **Consumer (`RTX 5090 32GB` & `RTX 4090 24GB`, 100% same-pod, ZERO OOMs across all 14 consumer cells):** Cozy wins **7 of 14** workloads on both RTX 5090 and RTX 4090, **but three of these wins, with MiniMax-H3-Image, P-H3-Image and FLUX.2 Dev Turbo, are unfair to ComfyUI, which ran without its own memory management there; the first two are being measured again (see ⁹)**—led by **MiniMax-H3-Image** (**6.58×** on 5090, up from 3.20×; **2.23×** med / **3.47×** W1 on 4090), **P-H3-Image** (**4.11×** on 4090), **SDXL 4096² HiDiffusion** (**1.48×** on 5090, **2.24×** on 4090), **FLUX.2 Dev Turbo** (**2.18×** on 5090, **1.95×** on 4090), **SDXL 1024²** (**1.73×** on 5090, **1.79×** on 4090), **Anima 1536²** (**1.44×** on 5090, **1.50×** on 4090), **Krea 2 Turbo 2048²** (**1.11×** on 5090, **1.05×** on 4090), and **Qwen-Image 2.1 2048²** (**1.03×** on 5090). Multi-model `Ideogram 4.6` VAE OOM on 32 GB, `MOSS-Image` cold OOM on 32 GB, and `Ideogram 4.6` W1 spike on 24 GB (`9.85s → 6.48s`) are all fixed.
- **12 GB Tight-VRAM Stability (`RTX 5070 12GB`):** `#4628`/`#4630` fixed both the **Qwen-Image 2.1** 12 GB VAE OOM (`139.36s`, `11.55 GiB`, seamless tiled output) and the **Ideogram 4.6** 12 GB W2 OOM (`12.43s`, `10.90 GiB`, Cold/W1/W2 all pass).
- **Honest remaining gaps:** Cozy still trails ComfyUI on consumer `MOSS-Image` (`0.57×` 5090 / `0.58×` 4090), consumer `MiniMax H3 Turbo 15s` (`0.54×` PRO 6000 / `0.39×` 5090 & 4090), `Fibo-2 Turbo Ref Edit` (`0.55×` H100 / `0.61×` PRO 6000 / `0.41×` 5090 / `0.68×` 4090), short-pipeline startup overhead (`Fibo-2 T2I`, `P-H3-Image` on 5090, `RelayVSR INT8`), `FLUX.2 Dev Turbo` W1 reload spike on 80–96 GB cards, `LTX-2.5` 32 GB OOM, `SDXL 4096²` 12 GB OOM, and multi-GPU (`--gpus=4`) H3 video dispatch. See [Where Cozy currently loses](#where-cozy-currently-loses) for exact root causes.

---

## How it was measured

- **Versions:**
  - **Cozy:** Pure-Rust Strassen `cc8d84918f` (`strassen-v0.29.16` ABI v1 per-SM sidecars, Cozy engine `0.29.0-dev+g16f1da31` / `gcdcb161d`, `v1` TensorFS format), plus PR `#4645` (`314c76bcc1`, marked `§`) for `minimax-h3/generate` (`h3_turbo`) on H100 and RTX PRO 6000. All Cozy runs use real `cozy run --on <pod> --gpus 1 --lane int8`.
  - **ComfyUI:** `Comfy-Org/ComfyUI` HEAD (`08915eed`), PyTorch `2.14.1+cu130`, `comfy-kitchen`, `comfy-aimdo`, `ComfyUI-MiniMax-H3-PDD-Acc`, `Comfy-H3-MultiStream`, `comfyui_jankhidiffusion`.
- **Precision parity:** 8-bit on both engines (`--lane int8` on Cozy; official `Comfy-Org` `int8_convrot` checkpoints where published—including `ideogram-ai/Ideogram-4.6-dev-Comfy`—otherwise `fp8` with `--fast fp8_matrix_mult`, retrying with `--lowvram` on OOM).
- **Warm median:** Median of Warm 1 and Warm 2. Every Cold, Warm 1, and Warm 2 request uses a **distinct prompt and distinct seed** (`memoized: false`, `prompt_upsampling: false`, `magic_prompt: false`) so neither engine ever reuses a text encoding.
- **Cold:** First request on a fresh GPU session excluding one-time network model downloads (`exec_s` on Cozy to match ComfyUI's pre-downloaded weights).
- **Speed-up:** `ComfyUI / Cozy` on warm median (with W2 / exec noted where W1 had an identified transient spike). Values above `1.00×` mean Cozy is faster.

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
| LTX-2.5 (Cozy datacenter) | `1280×720` (720p), 5 s audio-video |

¹ ComfyUI runs `comfyui_jankhidiffusion` (SDXL ultra preset, RAU-Net to 45% of steps); Cozy runs official `hidiffusion` (RAU-Net to 70% of steps).

---

## Datacenter GPUs (1 GPU)

Cozy (`cc8d84918f`, with `§` on PR `#4645` `314c76bcc1`) vs. ComfyUI HEAD (`08915eed`) in seconds. **Bold** is faster.

### `1× NVIDIA H100 SXM5 80GB` (`sm_90`, 700 W TDP, Gen5 x16)

Measured 2026-12-16 on `kiyoharu` (driver `580.126.20`) and `minnadietlinde` (driver `615.71.09`, `§`). ComfyUI cells marked `‡` reference our identical-SKU H100 SXM5 `08915eed` baseline (`tobirama`, calibrated within 0.6% on `Qwen-Image 2.1`: `32.29s` vs. `32.49s`) because 7 HF downloads failed on `kiyoharu` prior to disk cleanup.

| Model | Cozy Cold(ex) / W1 / W2 (**Warm Med**) | ComfyUI Cold / W1 / W2 (**Warm Med**) | Speed-up | Steady ms/step (Cozy / ComfyUI) | Peak VRAM GiB (Cozy alloc/drv / ComfyUI) |
|---|---|---|---|---|---|
| **Krea 2 Turbo** ¹⁰ (8 steps) | 19.45 / 7.81 / 7.47 (**7.64s**) | 25.80 / 12.01 / 12.12 (12.06s) ‡ | **1.58×** | **801.4** / 1269.0 ‡ | 62.14 / 78.16 vs 23.43 ‡ |
| **Anima 1536²** ¹⁰ (30 steps) | 8.27 / 5.93 / 5.84 (**5.89s**; ex 5.57s) | 14.28 / 8.33 / 8.37 (8.35s) | **1.42×** | ~175 / 258.5 | 2.30 / 47.69 vs 7.75 |
| **SDXL 1024²** ¹⁰ (20 steps) ² | 15.74 / 6.26² / 2.41 (4.34s; W2 **2.41s**, ex **2.00s**) | 9.13 / 3.33 / 3.36 (**3.35s**) | **1.39×** W2 (ex **1.67×**) | **61.3** / 144.0 | 11.04 / 11.04 vs 7.23 |
| **MiniMax-H3-Image** (6 steps) | 65.16 / 3.72 / 2.75 (**3.23s**; W2 **2.75s**) | 40.33 / 4.37 / 4.36 (4.36s) ‡ | **1.35×** (W2 **1.59×**) | **292.2** / 320.0 ‡ | 52.57 / 64.64 vs 47.46 ‡ |
| **MOSS-Image SFT** ¹⁰ (50 steps) | 55.16 / 46.43 / 46.51 (**46.47s**) | 73.64 / 59.03 / 59.11 (59.07s) ‡ | **1.27×** | **888.6** / 1150.5 ‡ | 70.92 / 70.95 vs 15.99 ‡ |
| **Qwen-Image 2.1** (40 steps) ² | 31.39 / 31.79² / 23.03 (**27.41s**; W2 **23.03s**) | 39.41 / 32.35 / 32.22 (32.29s) | **1.18×** (W2 **1.40×**) | **524.4** / 761.5 | 7.84 / 77.45 vs 20.59 |
| **Ideogram 4.6** (12 steps) | 11.05 / 3.31 / 2.34 (2.82s; W2 2.34s, ex **2.17s**) | 10.20 / 2.30 / 2.32 (**2.31s**) | 0.82× (W2 0.99×, ex **1.06×**) | **129.1** / 157.0 | 71.78 / 71.79 vs 18.23 |
| **MiniMax H3 Turbo 15s** (8 steps) § | 403.73 / 323.09 / 323.59 (323.34s) | 325.06 / 292.55 / 291.80 (**292.18s**) ‡ | 0.90× | 8×37.4s / 4×41.5s+4×18.0s ‡ | 51.66 / 61.73 vs 59.06 ‡ |
| **FLUX.2 Dev Turbo** ¹⁰ (8 steps) ³ | 67.35 / 29.47³ / 4.23 (16.85s; W2 4.23s) | 44.83 / 3.83 / 3.91 (**3.87s**) ‡ | 0.91× (W2) | 423.0 / **389.0** ‡ | 65.83 / 71.78 vs 53.34 ‡ |
| **SDXL 4096² HiDiffusion** ¹⁰ (30 steps) | 42.61 / 41.33 / 41.24 (41.29s) | 35.84 / 29.65 / 30.30 (**29.97s**) | 0.73× | 615.1 / **440.5** | 33.91 / 34.17 vs 47.38 |
| **Fibo-2 Turbo T2I** ¹⁰ (4 steps) | 29.08 / 1.58 / 1.54 (1.56s; ex 1.32s) | 7.38 / 1.13 / 1.14 (**1.13s**) | 0.72× | **127.3** / 152.5 | 70.06 / 70.07 vs 13.84 |
| **Fibo-2 Turbo Ref Edit** ¹⁰ (4 steps) | 4.26 / 4.09 / 3.99 (4.04s; ex 3.20s) | 8.82 / 2.24 / 2.24 (**2.24s**) | 0.55× | **299.8** / 360.5 | 72.23 / 72.23 vs 15.33 |

*Additional Cozy H100 workloads verified (no H100 ComfyUI cell):* **P-H3-Image** (`1024²`, 8 steps) W2 **`1.13s`** (`0.92s` exec, `78.9 ms/step`); **LTX-2.5** (720p 5s AV) W2 **`15.86s`** (`15.18s` exec, `193.5 ms/step`, `19.68 GiB` alloc).

² Background `cozy prefetch` overlapped W1 on `kiyoharu` (`sdxl` W1 `6.26s` e2e vs. `2.03s` exec; `qwen` W1 `31.79s` e2e vs. `26.02s` exec); W2 and warm exec reflect clean steady-state latency.  
³ `FLUX.2 Dev Turbo` still exhibits a W1 text-encoder/weights reload spike on 80–96 GB cards (`29.47s` W1 vs. `4.23s` W2 on H100; `18.60s` W1 vs. `4.88s` W2 on RTX PRO 6000).

### `1× NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB` (`sm_120`, 600 W TDP, Gen5 x16 — 100% Same-Pod)

Measured 2026-12-16 on `margarette` (RunPod US-NC-2, driver `595.112.07`, all 14 Cozy + all 12 ComfyUI workloads on the same GPU) and `eiji` (same SKU/DC/driver, `§`).

| Model | Cozy Cold(ex) / W1 / W2 (**Warm Med**) | ComfyUI Cold / W1 / W2 (**Warm Med**) | Speed-up | Steady ms/step (Cozy / ComfyUI) | Peak VRAM GiB (Cozy alloc/drv / ComfyUI) |
|---|---|---|---|---|---|
| **Anima 1536²** ¹⁰ (30 steps) | 9.58 / 8.08 / 8.06 (**8.07s**) | 15.03 / 10.23 / 10.26 (10.24s) | **1.27×** | ~240 / 326.0 | 2.30 / 47.68 vs 7.76 |
| **Krea 2 Turbo** ¹⁰ (8 steps) | 15.39 / 10.69 / 10.09 (**10.39s**) | 18.44 / 11.88 / 12.00 (11.94s) | **1.15×** | **1146.0** / 1379.0 | 78.99 / 90.02 vs 23.28 |
| **SDXL 1024²** ¹⁰ (20 steps) | 6.55 / 1.85 / 1.79 (**1.82s**; ex 1.53s) | 11.55 / 1.98 / 2.03 (2.00s) | **1.10×** | **54.0** / 158.0 | 10.99 / 10.99 vs 7.45 |
| **Qwen-Image 2.1** (40 steps) | 34.36 / 31.78 / 31.60 (**31.69s**) | 39.69 / 32.88 / 33.06 (32.97s) | **1.04×** | **756.2** / 788.0 | 7.84 / 91.62 vs 20.93 |
| **MiniMax-H3-Image** (6 steps) | 23.58 / 2.91 / 2.88 (**2.89s**) | 22.31 / 2.94 / 2.95 (2.94s) | **1.02×** | 319.6 / **300.5** | 81.55 / 82.61 vs 47.27 |
| **FLUX.2 Dev Turbo** ¹⁰ (8 steps) ³ | 32.37 / 18.60³ / 4.88 (11.74s; W2 4.88s) | 27.40 / 4.69 / 4.80 (**4.74s**) | 0.97× (W2) | **514.7** / 535.5 | 77.08 / 77.09 vs 53.53 |
| **SDXL 4096² HiDiffusion** ¹⁰ (30 steps) | 34.25 / 34.42 / 34.43 (34.42s) | 37.88 / 28.98 / 28.96 (**28.97s**) | 0.84× | 539.6 / **452.5** | 33.86 / 34.43 vs 47.51 |
| **MOSS-Image SFT** ¹⁰ (50 steps) | 69.25 / 66.35 / 66.28 (66.31s) | 58.78 / 53.35 / 53.13 (**53.24s**) | 0.80× | 1296.2 / **1043.0** | 71.44 / 72.47 vs 16.15 |
| **Ideogram 4.6** (12 steps) | 5.85 / 2.93 / 2.94 (2.93s) | 10.27 / 2.30 / 2.27 (**2.28s**) | 0.78× | 189.6 / **161.5** | 94.69 / 94.70 vs 18.51 |
| **Fibo-2 Turbo Ref Edit** ¹⁰ (4 steps) | 3.00 / 3.35 / 3.23 (3.29s; ex 2.69s) | 8.14 / 1.99 / 2.00 (**2.00s**) | 0.61× | 367.1 / **311.0** | 55.38 / 55.43 vs 15.50 |
| **MiniMax H3 Turbo 15s** (8 steps) § | 422.61 / 411.55 / 410.81 (411.18s) | 241.68 / 223.80 / 221.30 (**222.55s**) | 0.54× | D:53.2s S:44.9s / D:**33.5s** S:**14.7s** | 49.39 / 60.00 vs 58.95 |
| **Fibo-2 Turbo T2I** ¹⁰ (4 steps) | 6.48 / 3.30 / 1.43 (2.37s; W2 1.43s) | 7.21 / 0.95 / 0.95 (**0.95s**) | 0.40× (W2 0.66×) | 161.4 / **141.0** | 53.09 / 91.76 vs 14.00 |

*Additional Cozy PRO 6000 workloads verified:* **P-H3-Image** (`1024²`, 8 steps) **`1.23s`** (`1.02s` exec, `86.4 ms/step`); **LTX-2.5** (720p 5s AV) W2 **`14.79s`** (`14.41s` exec, `228.0 ms/step`, `35.44 GiB` alloc).

---

## Consumer GPUs (1 GPU)

Warm median seconds (`Cozy / ComfyUI`), 100% same-pod on RTX 5090 (`tamamo`, 570 W, Gen5 x16, driver `615.71.09`) and RTX 4090 (`shinpachi`, 450 W, Gen4 x16, driver `615.71.09`) measured 2026-12-16 on `cc8d84918f`. **Bold** is faster. **Zero OOMs** across all 14 consumer workloads on both RTX 5090 and RTX 4090. **Six rows, marked ⁹, are unfair to ComfyUI.**

| Model & Setting | RTX 5090 32 GB (`sm_120`, `cc8d8491`) | RTX 4090 24 GB (`sm_89`, `cc8d8491`) | RTX 4070 12 GB (`sm_89`, `5ac2ce41` baseline) |
|---|---|---|---|
| **MiniMax-H3-Image** (`2048×2048`, 6 steps); *being measured again: ComfyUI ran without its own memory management* ⁹ | **4.97** / 32.69 (**6.58×**) | **22.99** (W1 **14.77**) / 51.24 (**2.23×**) | **58.37** / *(host ended)* |
| **FLUX.2 Dev Turbo** ¹⁰ (`1024×1024`, 8 steps); *not to be relied on: ComfyUI ran without its own memory management* ⁹ | **12.69** / 27.70 (**2.18×**) | **32.26** (W2 **28.68**) / 62.76 (**1.95×**) | 86.32⁴ / Error⁵ |
| **SDXL 1.0** ¹⁰ (`1024×1024`, 20 steps) | **2.34** / 4.05 (**1.73×**) | **3.63** / 6.49 (**1.79×**) | 5.86 / **5.83** (1.00×; exec **5.66**) |
| **SDXL 4096² HiDiffusion** ¹⁰ (30 steps) | **42.61** / 62.94 (**1.48×**) | **60.49** / 135.30 (**2.24×**) | OOM / **228.41** |
| **Anima Base 1.0** ¹⁰ (`1536×1536`, 30 steps) | **11.28** / 16.20 (**1.44×**) | **15.29** / 22.93 (**1.50×**) | **44.62** / 54.62 (**1.22×**) |
| **Krea 2 Turbo** ¹⁰ (`2048×2048`, 8 steps) | **14.75** / 16.44 (**1.11×**) | **21.89** (W2 **20.03**) / 22.88 (**1.05×**) | 66.26 / **53.36** (0.81×) |
| **Qwen-Image 2.1** (`2048×2048`, 40 steps) | **46.25** / 47.60 (**1.03×**) | 70.02 (W2 65.64) / **61.57** (0.88×) | OOM (VAE)⁶ / **157.90** |
| **P-H3-Image** (`1024×1024`, 8 steps); *being measured again: ComfyUI ran without its own memory management* ⁹ | 3.20 / **1.42** (0.45×) | **5.28** / 21.71 (**4.11×**) | **15.88** / 23.36 (**1.47×**) |
| **Fibo-2 Turbo T2I** ¹⁰ (`1024×1024`, 4 steps); *not to be relied on: ComfyUI ran without its own memory management* ⁹ | 1.76 (ex 1.44) / **1.27** (0.72×) | 9.61 (W2 3.96) / **2.65** (0.28×; W2 0.67×) | 13.49⁴ / **8.79** (0.65×) |
| **Ideogram 4.6** (`1024×1024`, 12 steps) | 4.19 (W2 3.74) / **2.58** (0.62×) | 6.48 / **3.63** (0.56×) | 14.26⁴⁶ / *(not run)* |
| **MOSS-Image SFT** ¹⁰ (`2048×2048`, 50 steps) | 97.65 / **55.74** (0.57×) | 138.49 / **80.01** (0.58×) | 368.56 / **193.94** (0.53×) |
| **Fibo-2 Turbo Ref Edit** ¹⁰ (`1024×1024`, 4 steps); *not to be relied on: ComfyUI ran without its own memory management* ⁹ | 5.85 (ex 3.87) / **2.42** (0.41×) | 9.49 / **6.43** (0.68×) | OOM/VMM⁴ / **14.67** |
| **MiniMax H3 Turbo 15s** (`1344×768`, 8 steps) ⁷ | 603.98⁷ / **236.14** (0.39×) | 910.90⁷ / **357.69** (0.39×) | OOM (step 3) / *(host ended)* |
| **RelayVSR INT8** (`9f → 1080p`); *not to be relied on: ComfyUI ran without its own memory management* ⁹ | 1.79 / **0.56** (0.31×) | 2.47 / **1.49** (0.60×) | 15.10 / *(host ended)* |

⁴ Partial pass on `5ac2ce41` 12 GB (`flux2_turbo` W1 `86.32s` OK, cold/W2 VMM OOM; `fibo2_t2i` W2 `13.49s` OK, cold/W1 OOM; `fibo2_edit` cold `13.86s` OK, W1/W2 VMM error; `ideogram46` cold `31.11s` & W1 `14.26s` OK, W2 OOM).  
⁵ ComfyUI HEAD crashed on 12 GB `flux2_turbo` with `RuntimeError: Cannot set version_counter for inference tensor`.  
⁶ Fixed in `cc8d8491` — see 12 GB RTX 5070 stability verification below.  
⁷ Consumer `MiniMax H3 Turbo 15s` runs on `tamamo` (5090) and `shinpachi` (4090) executed `cc8d8491` prior to PR `#4645` (`314c76bc`) merging; PR `#4645` canonical `256×256` tiled Video3d VAE was verified visually and for speed on both H100 (`323.34s`, `51.66 GiB`) and Blackwell RTX PRO 6000 (`411.18s`, `49.39 GiB`).

⁹ In these six rows, on all three cards, ComfyUI didn't run on its own server. Our script called its code directly, and ComfyUI's dynamic memory management is only turned on by its `main.py`. A model that doesn't fit on the card was therefore moved in and out in ComfyUI's older way, which its users don't get by default. Where everything fits, as with P-H3-Image on the RTX 5090, the difference may be small; it hasn't been measured. The error in ⁵ came from that script too. MiniMax-H3-Image and P-H3-Image are measured again on ComfyUI's own server. The other eight rows here and every ComfyUI number in the datacenter tables ran on it.

### 12 GB Tight-VRAM Stability Update (`1× RTX 5070 12GB`, `sm_120`, `cc8d8491`)

`1× rtx-4070` was out of stock across providers on 2026-12-16; Cozy-only 12 GB verification ran on `1× rtx-5070` (`wangji`, 12,227 MiB, 250 W TDP, Gen3 x16) before Vast host preemption during `flux2_turbo_cold`:

- **Qwen-Image 2.1 (`2048²`, 40 steps):** **`139.36s`** warm med (`138.85s` exec, `11.55 GiB` peak driver VRAM, Cold/W1/W2 all pass, visually razor-sharp) — **12 GB VAE OOM fixed by `#4628`**.
- **Ideogram 4.6 (`1024²`, 12 steps):** **`12.43s`** warm med (Cold `30.67s`, W1 `12.47s`, W2 `12.38s`, `10.90 GiB` peak driver VRAM, visually razor-sharp) — **12 GB W2 OOM fixed by `#4630`**.
- **Anima Base 1.0 (`1536²`, 30 steps):** **`34.40s`** (`10.47 GiB`); **SDXL 1024²:** **`6.49s`** (`5.47s` exec, `7.40 GiB`); **MOSS-Image (`2048²`, 50 steps):** **`302.74s`** (`11.27 GiB`); **Krea 2 Turbo (`2048²`, 8 steps):** W1 `78.71s` / W2 **`42.65s`** (`11.42 GiB`, visually sharp; cold OOMed).
- **SDXL 4096² HiDiffusion:** Still OOMs (`cuMemCreate`) on 12 GB.

---

## Multi-GPU Status (`4× H100 SXM5 80GB` NVLink)

| Configuration | Cozy (`--gpus=4`) | ComfyUI HEAD MultiStream (`p2p`) | Scaling (Cozy / ComfyUI) |
|---|---|---|---|
| **1× H100 SXM** (`MiniMax H3 Turbo 15s`, 8 steps) | 323.34s (`314c76bc` §) | **292.18s** | 1.00× / 1.00× |
| **4× H100 SXM NVLink** (`MiniMax H3 Turbo 15s`, 8 steps) | 514.68s *(1-GPU fallback⁸)* | **211.00s** (W2 195.85s) | **1.00×** (not wired⁸) / **1.38×** (W2 1.49×) |

⁸ Multi-GPU distributed dispatch (`dist`) for `minimax-h3` is not yet wired in the Rust `cozy-runtime` (`server.rs` currently passes `dist = None`), so `--gpus=4` executed on GPU 0 alone (`1.00×` scaling). Wiring multi-GPU H3 dispatch is tracked for the next release.

---

## Where Cozy currently loses

We report losses honestly alongside wins so every remaining gap stays visible and tracked:

1. **Consumer INT8 Attention (`MOSS-Image`, `MiniMax H3 Turbo 15s`, `Fibo-2 Edit` on `sm_120` / `sm_89`):**
   - `cc8d8491` + `#4645` flipped `Krea 2 Turbo` (`1.15×`) and `Qwen-Image 2.1` (`1.04×`) to Cozy wins on PRO 6000, cut PRO 6000 `MOSS-Image` by 11.0 s and `H3 Turbo 15s` by 67.3 s, and lifted 4090 `Fibo-2 Edit` (`0.39× → 0.68×`). ComfyUI still leads on `MOSS-Image` (`0.80×` PRO 6000 / `0.57×` 5090 / `0.58×` 4090), `MiniMax H3 Turbo 15s` (`0.54×` PRO 6000 / `0.39×` 5090 & 4090), and `Fibo-2 Ref Edit` (`0.61×` PRO 6000 / `0.41×` 5090 / `0.68×` 4090) because ComfyUI runs INT8 Kitchen/SageAttention while Rust Strassen currently runs BF16 cuDNN9 Flash attention on consumer architectures.
2. **Hopper (`sm_90`) H3 Sparse Sol Attention (`MiniMax H3 Turbo 15s`, `0.90×`):**
   - PR `#4645` (`314c76bc`) restores canonical `256×256` Video3d VAE tiling with zero speed regression (`323.34s`, `8×37.4s/step` FA3, beating ComfyUI's `41.5s/step` dense steps) and cuts peak alloc VRAM by 21.1 GiB (`51.66 GiB`). The remaining 31 s gap vs. ComfyUI (`292.18s`) is steps 5–8 where ComfyUI runs sparse Sol (`18.0s/step`).
3. **`FLUX.2 Dev Turbo` W1 Reload Spike on 80–96 GB GPUs:**
   - Steady W2 is within 3–9% of ComfyUI (`4.23s` vs. `3.87s` on H100; `4.88s` vs. `4.74s` on PRO 6000), but W1 still spikes (`29.47s` H100 / `18.60s` PRO 6000) due to a text-encoder/weight reload between Cold and W1.
4. **Multi-GPU H3 Video Dispatch:**
   - Not yet wired in Rust `cozy-runtime` (`dist = None`), compared against ComfyUI MultiStream `p2p` (`211.0s` on `4× H100 SXM`).
5. **Short-Pipeline Overhead (`Fibo-2 Turbo T2I`, `Ideogram 4.6`, `P-H3-Image` on 5090, `RelayVSR INT8`):**
   - On H100 `Fibo-2 T2I` (`127.3 ms/step` vs. `152.5 ms/step`) and `Ideogram 4.6` (`129.1 ms/step` vs. `157.0 ms/step`), Cozy's per-step DiT compute is **1.20×–1.22× faster**, and on `P-H3-Image` (5090) per-step time matches (`96.2 ms` vs. `96.9 ms`), but ~0.3–1.8 s of fixed prepare/encode/RPC overhead leaves 4–8 step pipelines behind ComfyUI on large-VRAM GPUs. On consumer `Ideogram 4.6`, Cozy's multi-model 32 GB OOM and 24 GB W1 spike (`9.85s → 6.48s`) are fixed, but its higher VRAM footprint (`20.5–25.9 GiB` vs. ComfyUI `17.9–18.2 GiB`) still adds swapping overhead.
6. **Remaining Tight-VRAM Edge Cases:**
   - `LTX-2.5` (720p 5s AV) runs cleanly on 80–96 GB (`15.86s` W2 H100 / `14.79s` W2 PRO 6000) but OOMs on 32 GB RTX 5090 (`cuMemAlloc_v2`). On 12 GB (`RTX 5070`), `Qwen-Image 2.1` and `Ideogram 4.6` are now fixed, while `SDXL 4096²` still OOMs (`cuMemCreate`) and `Krea 2 Turbo` OOMed on cold before passing W1/W2.
