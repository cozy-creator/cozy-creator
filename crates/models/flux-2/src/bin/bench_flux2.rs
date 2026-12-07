//! `bench_flux2` CLI benchmark for zero-Python Rust FLUX.2 (`[dev]`, `[klein] 9B`, `[klein] 4B`)
//! over `strassen` (`cuBLASLt` + per-SM sidecar CUDA kernels + `strassen::alloc` VMM streaming).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use flux_2::runner::{AttnBackend, BenchWeightLane, Flux2BenchConfig, Flux2BenchVariant};

#[derive(Debug, Parser)]
#[command(
    name = "bench_flux2",
    version,
    about = "Zero-Python Rust FLUX.2 GPU benchmark (TensorFS + strassen::alloc VMM + per-block cuGraphLaunch)"
)]
struct Cli {
    /// FLUX.2 variant (`klein-4b`, `klein-9b`, or `dev`).
    #[arg(long, default_value = "klein-4b")]
    variant: String,

    /// Real `tensorfs` `.cozytensors` file or model folder to load weights from.
    #[arg(long, value_name = "PATH")]
    store: Option<PathBuf>,

    /// Optional `tensorfs` CAS cache store root for resolving chunks referenced by `--store`.
    #[arg(long = "store-cache", value_name = "PATH")]
    store_cache: Option<PathBuf>,

    /// Use deterministic synthetic BF16/INT8 weights (benchmark without downloading a checkpoint).
    #[arg(long)]
    synthetic: bool,

    /// Path to the precompiled per-SM kernel sidecar (`libstrassen_kernels_sm89.so`).
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Attention backend (`auto`, `fa2`, `cudnn`, or `scalar`).
    #[arg(long = "attn-backend", default_value = "auto")]
    attn_backend: String,

    /// Weight quantization lane (`auto`, `bf16`, or `int8`).
    #[arg(long, default_value = "auto")]
    lane: String,

    /// Load real binary BF16/FP32 inputs (`latents.bin`, `txt_embeds.bin`, optional `img_ids.bin`, `txt_ids.bin`, `sigmas.bin`, `meta.json`) for numerical parity runs.
    #[arg(long = "load-inputs", value_name = "DIR")]
    load_inputs: Option<PathBuf>,

    /// Dump final denoised latent as raw little-endian float32 values plus `<PATH>.json` stats.
    #[arg(long = "dump-latent", value_name = "PATH")]
    dump_latent: Option<PathBuf>,

    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Prompt token count (default: 512).
    #[arg(long = "text-tokens", default_value_t = 512)]
    text_tokens: u32,

    /// Optional embedded guidance scale for FLUX.2 [dev] (default: 4.0 on [dev], unused on [klein]).
    #[arg(long)]
    guidance: Option<f32>,

    /// Deterministic PRNG seed for initial noise and synthetic weights.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Disable `varena` VMM residency and allocate weights with direct `cuMemAlloc_v2` `DeviceBuf`s.
    #[arg(long = "no-varena")]
    no_varena: bool,

    /// Disable per-block `CUgraphExec` capture/replay (run eager launches for A/B timing).
    #[arg(long = "no-graphs")]
    no_graphs: bool,

    /// Optional `varena::set_limit` VRAM capacity cap in GiB.
    #[arg(long = "vram-gib")]
    vram_gib: Option<f64>,

    /// Output image width in pixels (must be a multiple of 16 for FLUX.2).
    #[arg(long, default_value_t = 1024)]
    width: u32,

    /// Output image height in pixels (must be a multiple of 16 for FLUX.2).
    #[arg(long, default_value_t = 1024)]
    height: u32,

    /// Denoising step count (default: 4).
    #[arg(long, default_value_t = 4)]
    steps: usize,

    /// Use fal's 8-step Turbo sigma schedule.
    #[arg(long)]
    turbo: bool,

    /// Emit machine-readable JSON output.
    #[arg(long)]
    json: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("bench_flux2: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> strassen::Result<()> {
    let variant = Flux2BenchVariant::parse(&cli.variant)?;
    let attn_backend = AttnBackend::parse(&cli.attn_backend)?;
    let lane = BenchWeightLane::parse(&cli.lane)?;
    let vram_limit_bytes = match cli.vram_gib {
        Some(gib) if gib.is_finite() && gib > 0.0 => Some((gib * 1024.0 * 1024.0 * 1024.0) as u64),
        Some(other) => {
            return Err(strassen::Error::Config(format!(
                "--vram-gib must be a positive finite number, got {other}"
            )));
        }
        None => None,
    };
    let sidecar_path = cli
        .sidecar
        .unwrap_or_else(|| PathBuf::from("crates/strassen/target/libstrassen_kernels_sm89.so"));
    let cfg = Flux2BenchConfig {
        variant,
        store_path: cli.store,
        store_cache_path: cli.store_cache,
        synthetic: cli.synthetic,
        sidecar_path,
        device: cli.device,
        width: cli.width,
        height: cli.height,
        text_tokens: cli.text_tokens,
        steps: cli.steps.max(1),
        turbo: cli.turbo,
        guidance: cli.guidance,
        seed: cli.seed,
        vram_limit_bytes,
        use_varena: !cli.no_varena,
        use_graphs: !cli.no_graphs,
        attn_backend,
        weight_lane: lane,
        load_inputs: cli.load_inputs,
        dump_latent: cli.dump_latent,
    };
    run_bench_flux2(cfg, cli.json)
}

#[cfg(feature = "cuda")]
fn run_bench_flux2(cfg: Flux2BenchConfig, json: bool) -> strassen::Result<()> {
    let mut runner = flux_2::runner::gpu::Flux2GpuRunner::build(&cfg)?;
    let mut report = runner.run_benchmark(&cfg)?;
    drop(runner);
    if cfg.use_varena
        && let Ok(vdev) = strassen::alloc::Device::open(cfg.device)
        && let Ok(st) = vdev.stats()
    {
        let gran = vdev.granularity().max(1);
        report.active_regions_on_exit = st.regions;
        report.varena_leaked_pages = (st.resident_bytes / gran) as u64;
    }
    report.peak_host_rss_bytes = flux_2::runner::read_peak_host_rss_bytes();
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let gib = 1024.0 * 1024.0 * 1024.0;
        let mib = 1024.0 * 1024.0;
        println!(
            "FLUX.2 GPU Benchmark: {} (SM{}, lane={}, attn={}, mode={}, weights={}, varena={}, cuGraph={})",
            report.variant,
            report.sm_code,
            report.weight_lane,
            report.attn_backend,
            report.streaming_mode,
            if report.synthetic_weights {
                "synthetic"
            } else {
                "checkpoint"
            },
            report.use_varena,
            report.use_graphs,
        );
        println!(
            "Geometry: {}x{} ({} img + {} txt tokens) | {} double + {} single blocks | {} steps",
            report.width,
            report.height,
            report.img_tokens,
            report.txt_tokens,
            report.double_blocks,
            report.single_blocks,
            report.steps,
        );
        println!(
            "Memory: weights {:.2} GiB | activations {:.1} MiB | peak VRAM {:.2} / {:.2} GiB | peak RSS {:.2} GiB | cuBLASLt cached plans {}",
            report.weight_bytes as f64 / gib,
            report.activation_bytes as f64 / mib,
            report.peak_vram_gib,
            report.total_vram_bytes as f64 / gib,
            report.peak_host_rss_bytes as f64 / gib,
            report.cublas_cached_plans,
        );
        println!(
            "H2D & VMM: moved {:.2} GiB | evictions {} | prefetch_hits {} | prefetch_stall {:.2} ms | exit_regions {} | leaked_pages {}",
            report.h2d_bytes_moved as f64 / gib,
            report.evictions,
            report.prefetch_hits,
            report.prefetch_stall_ms,
            report.active_regions_on_exit,
            report.varena_leaked_pages,
        );
        println!(
            "Replay: double {:.2} ms/blk | single {:.2} ms/blk | step0 {:.1} ms | steady {:.1} ms/step | total {:.1} ms",
            report.mean_double_block_ms,
            report.mean_single_block_ms,
            report.step0_ms,
            report.steady_step_ms,
            report.total_denoise_ms,
        );
        println!(
            "Final latent ({} elems): min={:.4} max={:.4} mean={:.6} l2={:.4} non_finite={}",
            report.latent_stats.elements,
            report.latent_stats.min,
            report.latent_stats.max,
            report.latent_stats.mean,
            report.latent_stats.l2_norm,
            report.latent_stats.non_finite,
        );
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_bench_flux2(_cfg: Flux2BenchConfig, _json: bool) -> strassen::Result<()> {
    Err(strassen::Error::CudaUnavailable(
        "bench_flux2 was built without `--features cuda`; rebuild with `cargo build --release -p flux-2 --features cuda`"
            .into(),
    ))
}
