# Release gate

A PR's own proof is not here: what a CPU runner can show (projects, Calcifer's HTTP surface, version skew, restarts,
local code) is a cell of the e2e cli suite (`e2e/README.md`). Cells that need a GPU or a signed-in account are this gate's.

Release testing is manual: the release agent picks the suites a release needs (`--suite`, no default), runs them, and
the promotion names the passing run (`verify.sh`). Every cell is a real run held against the last passed gate on the
same SKU and suites; any FAIL blocks the promotion. Design: tracker `design/ci-v2.md` §3.

## What may live here (xs-219, Paul 11-18)

A GPU test exists only if all three hold; otherwise it is deleted, not parked:
- it is a hardest case (a memory cap, the smallest card, the largest request, a fault), never the average call;
- it shows something no cheaper test shows: not a CPU runner, not another cell, not the same cell on a second card;
- its time is a row in the benchmark ledger, and the next run is compared against it.

A session written for one issue's proof is deleted by the PR that closes the issue.

## Suites

| Suite | Proves | Rentals (`skus`) |
|---|---|---|
| `escaped` | every first-party package's cells (`products.sh`) at a 6 GiB cap: nothing kept across steps outside the memory manager; a cell that failed or was refused memory runs again uncapped (`<cell>-uncapped`) | rtx-4090 |
| `varena` | H3 cold, then SDXL and Klein beside it and H3 again; H3 Turbo 15 s on a real 8 GB card (`h3-8gb`); SDXL repeating byte for byte warm, capped at 6 GiB, perturbed, refilled and with no room (`differential/`) | rtx-3070, rtx-4090 |
| `bench` | SDXL, FLUX.2, Qwen-Image 4 MP, Klein and H3 at 8 and 6 GiB (`rtx-4090x1.capped`); H3 Turbo 15 s uncapped against the ledger; each box tool at its defaults (`t-*`: the `benchmarks.json` a release carries); the ComfyUI matrix by hand (`matrix-skus`, `suites/bench/README.md`) | per group (`suites/bench/skus`) |
| `graphs` | CUDA graphs replayed bit for bit on a dev machine: P-H3-Image, SDXL, Anima uncapped and at 6 GiB, Klein on cr-283's request, the describer's second call, H3's latent upscaler | rtx-4090 |
| `execution` | prompt LMs decoding after another model with no capture refused (`prompt-lm`, xs-182) | rtx-4090 |
| `multi-gpu` | LTX-2.5 text to video and a retake over two GPUs, completed with valid output (`ltx-u2-*`, se-177; the retake waits on var-040); H3 over two GPUs: a group's first and warm calls, and a fine-tune fetched during the call; a run on GPU 1 alone records its own card (`h3-second`, cr-326). Its times are benchmark ledger rows, no pass or fail (Paul 11-19: two GPUs are judged by their benchmarks, not a test). A GPU the machine says was slowed (heat or its host's power limit: `ledger.py throttled`) marks its rows `host_throttled`, never a base | one card per family, ×2 |
| `consumer` | SDXL's fp8 lane on its float route, on a card below sm89 (`sdxl-fp8-float`, cr-338) | rtx-3060 |
| `edit`, `upscale` | chained Qwen Image 2 edits keep the photo (se-153); each picture upscaler beats Lanczos on small JPEGs (se-147) | rtx-4090 |
| `packages` | built-in first-party package cells (`products.sh`) on the unified Rust `cozy` + Strassen candidate, plus `--only` | rtx-4090, rtx-5090 |
| `quality` | objective image/edit/video quality & signal-integrity regression gate (`cozy-eval score` — VIEScore VLM judge, FaceID, DINOv2, CLIP-I, OCR, signal integrity & SSIM parity + `quality.py`) | rtx-4090 |
| `rentals` | a rental idles out through updates and closes when its provider stops it (cl-1203, th-404) | cpu |
| `kernels` | every kernel the Runtime ships, on each family it claims, against a slow reference (`suites/kernels/README.md`) | one card per family |
| `inputs` | each package's largest inputs, the LM-heavy ones again at an 8 GiB cap (cr-279); the suite the `*-ab.sh` hooks ride on | rtx-5060-ti, rtx-5090 |
| `h3`, `runtime` | minimax-h3's generate, edit and upscale at their edges; H3's video VAE and latent upscaler at their stored times (`h3-vae`, `h3-upscaler`) | rtx-4090, rtx-5090 |
| `hub` | TensorHub's deploy check: its contract, the account and one `cpu` pod per provider | cpu |
| `capability` | $0, on a runner: a project's run on this computer's machine still reads the Hub under its run capability past the Hub's 15 min token (escaped in 0.26.0–0.27.1) | none |
| `publish`, `checkpoints` | $0, on a runner: packages through the Hub-publish path on a throwaway Hub; published checkpoints carry what their tool reads | none |

`attention` and `attention-corpus` are not tests: they measure the attention table the Runtime ships (xs-171,
`suites/attention/README.md`), as do bench's `*.arms` rows. Every gate also holds each cell to the package contract
(`suites/contract/check.py`). `suites/progress/check.py` judges a run's event stream and its time left (cl-921,
cl-1247); its own cells are gone, and it runs once the gate names the runs it reads (cl-1264). `escaped.tsv` lists the
bugs that reached users and the cell each must pass (`verify.sh --release`).

A suite is `suites/<name>/`: `cells.sh` (sourced in gate.sh: `cell`, `pkg`, `product`, `expect`, `log`, `$CLI`, `$M`, `$R`,
`$REF`, and e2e/run.sh's `run_*`), an optional `check.py` (`check(gate) -> (fails, notes)`, listed in analyze.py) and
`skus` (`<sku> [disk GB] [gpus]` per line). Suites stack on one rental per SKU. `--cells FILE` adds a hook:
`tensorfs-ab.sh`, `runtime-ab.sh` and `varena-ab.sh` run SDXL, Klein, Qwen-Image 4 MP and H3 Turbo 15 s uncapped and at
8 and 6 GiB on one pod, base against candidate, A B B A.

## A gate

0. **Upstream kernel pin audit (Owner decision 2026-12-17):** Run `scripts/check-upstream-kernels.sh [--strict]` before cutting or qualifying an RC branch so every pinned upstream CUDA dependency (`comfy-kitchen`, `CUTLASS`, `FlashAttention`, `SageAttention`, `Nunchaku`, `llama.cpp`) is verified current (or any intentional lag is explicitly documented).
1. Validates unified Rust candidates (`cozy` engine tag/binary + optional `strassen` sidecar bundle/tag via `wheels.sh` & `tag_built`) at $0 (`-f rent=false` or `gate.sh --preflight`).
2. Rents one fresh machine of the SKU and updates it with `--engine` (`cozy`) and `--strassen` (`strassen-v*` / `strassen-rc-*` / `strassen-rc-dev` / bundle), plus optional `--models` (held private releases).
3. Runs each cell once, with new prompts and seeds, its weights downloaded first. A slow run goes on; a hung one stops
   (`--stall`, 15 min with nothing moving); a host too slow to finish before `--cap` is replaced, at most 5.
4. Ends the rental and checks that it is gone.
5. `analyze.py` (unified via `perf_judge.py`, `quality.py`, `bench.py`, and `ledger.py`):
   - **Latency & completion gate (`perf_judge.py`):** fails loudly if any model that passed in the baseline OOMs/errors, or if warm median latency regresses >10% (`MAX_WARM_REGRESSION_PCT`, plus 3σ rolling-median bar calibrated by SM clock), printing per-stage diffs.
   - **Quality gate (`quality.py` / `suites/quality`):** fails loudly on corrupt/blank/flat outputs or objective `cozy-eval` (VIEScore / FaceID / DINOv2 / CLIP-I / OCR / SSIM parity) drops below tolerance.
   Any GPU fault in the machine's log fails the gate.
6. Appends a row per package run to the benchmark ledger (`ledger.py`: the tracker's `benchmarks/<sku>/<YYYY-MM>.jsonl`;
   `ledger.py compare <rows>` judges against the rolling median using the same `perf_judge.py` model). `--skip-unchanged`
   skips a cell whose last PASS asked the same of the same software.

Baselines are assets of the `release-gate-baselines` release (`gate-<SKU>-<suites>.json`), structured after `release-gate/templates/v0.1.0-baseline.json`; a PASS with `--publish` replaces them, and a SKU with none needs `--establish` once.

- **By hand:** `release-gate/gate.sh rtx-4090 --suite quality,escaped --engine rc-0.29.0 --strassen strassen-rc-dev --publish`, in the default `~/.cozy`.
- **From Actions:** `gh workflow run release-gate.yml -R cozy-creator/cozy-creator --ref rc/<x> -f hub=prod -f suites=<one> -f cozy=rc-<x> -f strassen=strassen-rc-dev -f skus=<sku> -f disk=<GB>`, from `master`, `rc/*` or `release/*`. One suite a
  dispatch. `hub=prod` signs in with the CI device key (environment `release-gate`). A PASS becomes the baseline only
  with `publish=true` (off by default), and only a whole suite's: with `only` or `cells` the dispatch is refused before
  anything rents. The gate's log and artifact are scrubbed (`e2e/publish/scrub.js`), and the artifact holds text only: a
  binary goes up only as a reference the baseline needs (`baseline/ref-*`) or the sealed ComfyUI column, and only when
  nothing in it matches a scrub rule; what is left out is listed in `scrub-left-out.tsv`.
- **Promotion:** `verify.sh <run>...` prints the candidate set only when every gate passed on the same set;
  `verify.sh --release` also needs each `escaped.tsv` row passed, or accepted by name for that release in
  `escaped-accepted.tsv` (printed `ACCEPTED`; never one that ran and failed), or, with `--unchanged FILE`, stands on an earlier
  gate's pass when `git diff` between the two sets touches none of its `escaped-paths.tsv` paths (printed `UNCHANGED`, never as
  passed; both sets' commits must be in `cozy-creator`). `promote.sh <run id>` then hands it to
  users: `cozy` Latest and Homebrew (`cozy-promote.yaml`), the held models, and worker images.

## Sessions

`pod-session.yaml` runs `sessions/<script>.sh` on one rental from a runner. A script sources `sessions/lib.sh` (`quote`,
`rent`, `step`, the guard at `cap` USD and the trap that ends the rental by its own id); its header lists its `params`.
Without `rent=true` it stops after the $0 pre-flight.

- **Gate:** `h3-group` (cr-326: H3 over each group size in `degrees` on one rental; two GPUs must beat one) and
`rental-boot-first` (cl-1069, LAB2-47826; one cheap GPU pod) sends local code whose Runtime floor only the open RC meets to a
rental as it boots, in a dev home on the session's RC cozy (`cozy=<dev-build run>`): the rental moves to the RC before it takes the code,
which runs on the RC's Runtime; held by hand on the release pair, the code is refused `runtime_held` before any install. Both sends
name the rental (the account's rentals are one pool, cl-1224).
- **Memory work:** `ab` (cells comparing candidate builds or Strassen bundles on one pod, cold and warm, capped or with the card
  held), `h3-layout-caps` (se-170: one H3 Upscale request uncapped and at 6 GiB, on two pods, keeps one window
  layout).
- **Models:** `model-ingest` puts a first-party model or an author's mirror on the Hub from a pod.
- **One open issue each**, deleted when it closes: `at-rest`, `carry-ahead`, `edit-ahead`, `first-guess`, `load-ahead`,
  `needs-ahead`, `nofit-local`, `submit-at-once` (cl-1123, cl-1202), `cold-load` (cl-1318: time until inference starts
  against the machine's disk and PCIe bound), `control-plane`, `egress`, `far-reads`,
  `group-formation`, `install-share`, `io-fault`, `lane-floor`, `llm-stream`, `llm-tools`,
  `llm-two-gpus`, `lm-construct`, `ltx-images`, `one-pool`, `orbit`, `user-flow` (xs-203: Paul's flow through
  the page on real rentals). `bundle` runs several on one rental; `gpu-reader` is `ab`'s helper.
