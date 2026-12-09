//! Zero-Python Rust LTX-2.5 22B dual-stream Video+Audio DiT GPU benchmark & parity binary.
//!
//! Usage:
//! - `bench_ltx25 --synthetic --width 512 --height 320 --frames 49 --steps 4 --json`
//! - `bench_ltx25 --store <TENSORFS_DIR> --vram-gib 8.0 --load-inputs <DIR> --dump-latent <OUT.bin> --json`
//! - `bench_ltx25 --plan-tiers --width 512 --height 320 --frames 49 --json`

#![deny(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use ember_kernels::{QuantLane, SmArch};
use ltx_2_5::runner::Ltx25BenchConfig;
use ltx_2_5::{LTX25_FPS, LTX25_GPU_TIERS_GIB, Ltx25LatentGrid, Ltx25Model, Result};

#[derive(Debug, Parser)]
#[command(
    name = "bench_ltx25",
    version,
    about = "Zero-Python Rust LTX-2.5 22B audio-video DiT CUDA/cuBLASLt/varena benchmark & parity runner"
)]
struct Cli {
    /// Real `tensorfs` `.cozytensors` file or model folder to load transformer weights from.
    #[arg(long, value_name = "PATH")]
    store: Option<PathBuf>,

    /// Use deterministic synthetic BF16 weights for instant architecture benchmarking.
    #[arg(long)]
    synthetic: bool,

    /// Optional directory containing raw input tensors (`video_latents.bin`, `audio_latents.bin`,
    /// `video_prompt_embeds.bin`, `audio_prompt_embeds.bin`, optional `sigmas.json`) for exact
    /// numerical parity against Python `packages/ltx-2.5`.
    #[arg(long = "load-inputs", value_name = "DIR")]
    load_inputs: Option<PathBuf>,

    /// Dump final denoised video latent as raw little-endian `f32` values for numerical parity.
    #[arg(long = "dump-latent", value_name = "PATH")]
    dump_latent: Option<PathBuf>,

    /// Optional path to dump final denoised audio latent as raw little-endian `f32` values.
    #[arg(long = "dump-audio-latent", value_name = "PATH")]
    dump_audio_latent: Option<PathBuf>,

    /// Path to precompiled per-SM kernel sidecar (`libember_kernels_sm{arch}.so`).
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Target NVIDIA SM architecture for default sidecar discovery (`sm80`..`sm120`).
    #[arg(long, default_value = "sm89")]
    arch: String,

    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Output video width in pixels (must be a multiple of 32).
    #[arg(long, default_value_t = 512)]
    width: u32,

    /// Output video height in pixels (must be a multiple of 32).
    #[arg(long, default_value_t = 320)]
    height: u32,

    /// Output video frame count (must satisfy causal `8k + 1`, e.g. 9, 25, 49, 121).
    #[arg(long, default_value_t = 49)]
    frames: u32,

    /// Video frame rate in FPS (default: 24.0).
    #[arg(long, default_value_t = LTX25_FPS)]
    fps: f64,

    /// Text prompt token count (default: 128).
    #[arg(long = "text-tokens", default_value_t = 128)]
    text_tokens: u32,

    /// Optional denoising step count override (defaults to 8 distilled stage-1 or 3 refine steps).
    #[arg(long)]
    steps: Option<usize>,

    /// Use the 3-step stage-2 spatial refinement sigmas (`[0.909375, 0.725, 0.421875]`).
    #[arg(long)]
    refine: bool,

    /// Enable image-to-video per-frame AdaLN modulation (`se-173`, frame 0 clean + keyframe pos emb).
    #[arg(long)]
    i2v: bool,

    /// Deterministic seed for synthetic weights and initial latents.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Optional `varena` VMM VRAM cap in GiB (e.g. `6.0`, `8.0`, `24.0`).
    #[arg(long = "vram-gib")]
    vram_gib: Option<f64>,

    /// Disable `varena` VMM streaming and allocate standalone `DeviceBuf`s.
    #[arg(long = "no-varena")]
    no_varena: bool,

    /// Disable per-block `CUgraphExec` capture/replay (eager launch A/B mode).
    #[arg(long = "no-graphs")]
    no_graphs: bool,

    /// Offline CPU mode: print verified `varena` block-group streaming plans for 6/8/24/32/141/180 GiB GPUs.
    #[arg(long = "plan-tiers")]
    plan_tiers: bool,

    /// Emit machine-readable JSON telemetry output.
    #[arg(long)]
    json: bool,
}

fn main() -> ExitCode {
    let t_proc = Instant::now();
    let cli = Cli::parse();
    let process_init_ms = t_proc.elapsed().as_secs_f64() * 1000.0;
    match run(cli, process_init_ms) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("bench_ltx25: {err}");
            ExitCode::FAILURE
        }
    }
}

fn resolve_default_sidecar(arch: SmArch) -> PathBuf {
    let fname = arch.sidecar_filename();
    let candidates = [
        PathBuf::from(&fname),
        PathBuf::from("crates/kernels/target").join(&fname),
        PathBuf::from("target").join(&fname),
    ];
    for c in &candidates {
        if c.exists() {
            return c.clone();
        }
    }
    PathBuf::from(fname)
}

fn run(cli: Cli, process_init_ms: f64) -> Result<()> {
    if cli.plan_tiers {
        let model = Ltx25Model::ltx25_22b();
        let grid = Ltx25LatentGrid::from_pixels(cli.frames, cli.height, cli.width, cli.fps)?;
        let mut plans = Vec::with_capacity(LTX25_GPU_TIERS_GIB.len());
        for &gib in &LTX25_GPU_TIERS_GIB {
            let lane = if gib <= 8.0 {
                QuantLane::Int8ConvRot
            } else {
                QuantLane::Bf16
            };
            plans.push(model.plan_for_vram_tier(gib, &grid, cli.text_tokens as usize, lane)?);
        }
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&plans)?);
        } else {
            for p in &plans {
                println!(
                    "{:>5.0} GiB ({:?}): mode={:?} | blocks={} (max {:.1} MiB) | pinned {:.1} MiB | act {:.1} MiB | peak {:.2} GiB | evictions={} | wddm_safe={}",
                    p.tier_gib,
                    p.lane,
                    p.schedule.mode,
                    p.block_count,
                    p.max_block_bytes as f64 / (1024.0 * 1024.0),
                    p.pinned_bytes as f64 / (1024.0 * 1024.0),
                    p.activation_bytes as f64 / (1024.0 * 1024.0),
                    p.verification.peak_total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    p.schedule.summary().evict_ops,
                    p.verification.wddm_safe,
                );
            }
        }
        return Ok(());
    }

    let arch = SmArch::parse(&cli.arch).map_err(ember_dit::Error::from)?;
    let sidecar_path = cli
        .sidecar
        .unwrap_or_else(|| resolve_default_sidecar(arch));
    let vram_limit_bytes = cli
        .vram_gib
        .map(|gib| (gib * 1024.0 * 1024.0 * 1024.0) as u64);

    let cfg = Ltx25BenchConfig {
        store_path: cli.store,
        synthetic: cli.synthetic,
        load_inputs: cli.load_inputs,
        sidecar_path,
        device: cli.device,
        width: cli.width,
        height: cli.height,
        frames: cli.frames,
        fps: cli.fps,
        text_tokens: cli.text_tokens,
        steps: cli.steps,
        refine: cli.refine,
        i2v: cli.i2v,
        seed: cli.seed,
        vram_limit_bytes,
        use_varena: !cli.no_varena,
        use_graphs: !cli.no_graphs,
        dump_latent: cli.dump_latent,
        dump_audio_latent: cli.dump_audio_latent,
        process_init_ms,
    };

    run_gpu(cfg, cli.json)
}

#[cfg(feature = "cuda")]
fn run_gpu(cfg: Ltx25BenchConfig, json: bool) -> Result<()> {
    let mut runner = ltx_2_5::runner::gpu::Ltx25GpuRunner::build(&cfg)?;
    let report = runner.run_benchmark(&cfg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "LTX-2.5 GPU Benchmark: {} (SM{}, {}x{}x{} @ {:.0} fps -> {}v + {}a + {}t tokens, {} steps, {} blocks, varena={}, graphs={}, i2v={})",
            report.variant,
            report.sm_code,
            report.width,
            report.height,
            report.frames,
            report.fps,
            report.video_tokens,
            report.audio_tokens,
            report.text_tokens,
            report.steps,
            report.blocks,
            report.use_varena,
            report.use_graphs,
            report.i2v_per_frame,
        );
        println!(
            "  init={:.1} ms | disk={:.1} ms ({:.2} GiB @ {:.2} GB/s) | upload={:.1} ms | capture={:.1} ms | prefetch_stall={:.1} ms",
            report.process_init_ms,
            report.disk_load_ms,
            report.disk_bytes_read as f64 / (1024.0 * 1024.0 * 1024.0),
            report.disk_gbps,
            report.initial_upload_ms,
            report.graph_capture_ms,
            report.prefetch_stall_ms,
        );
        println!(
            "  step0={:.2} ms | steady_step={:.2} ms | mean_block={:.3} ms | total_denoise={:.1} ms",
            report.step0_ms, report.steady_step_ms, report.mean_block_ms, report.total_denoise_ms,
        );
        println!(
            "  peak_vram={:.2} GiB | peak_rss={:.2} GiB | h2d={:.2} GiB | evictions={} | non_finite={} | v_l2={:.4} | a_l2={:.4}",
            report.peak_vram_gib,
            report.peak_host_rss_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            report.h2d_bytes_moved as f64 / (1024.0 * 1024.0 * 1024.0),
            report.evictions,
            report.non_finite_count,
            report.latent_l2_norm,
            report.audio_latent_l2_norm,
        );
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_gpu(_cfg: Ltx25BenchConfig, _json: bool) -> Result<()> {
    Err(ltx_2_5::Ltx25Error::Dit(ember_dit::Error::CudaUnavailable(
        "bench_ltx25 was built without `--features cuda`; rebuild with `cargo build --release --features cuda -p ltx-2-5 --bin bench_ltx25` (or pass `--plan-tiers` for offline VMM planning)".into(),
    )))
}
