//! Zero-Python Rust SDXL UNet + shared Conv2d AutoencoderKL / AutoencoderKLFlux2 VAE CLI.
//!
//! Usage:
//! - `bench_sdxl --inspect-plan [--vram-gib 6.0] [--width 1024] [--height 1024] [--steps 20] [--json]`
//! - `bench_sdxl --synthetic --steps 20 --width 1024 --height 1024 --vram-gib 6.0 [--out-image out.png] [--json]`
//! - `bench_sdxl --store <SDXL_CKPT> --steps 20 --guidance 7.0 [--load-inputs <DIR>] [--dump-latent lat.bin] [--out-image out.png] [--json]`
//! - `bench_sdxl --decode-only --vae-variant flux2 --store <FLUX2_CKPT> --load-inputs flux2_lat.bin --width 1024 --height 1024 --out-image flux2.png [--json]`

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use strassen::kernels::{QuantLane, SmArch};
use sdxl::runner::SdxlBenchConfig;
use sdxl::scheduler::{SDXL_DEFAULT_GUIDANCE, SDXL_DEFAULT_STEPS};
use sdxl::vae::VaeVariant;
use sdxl::{SDXL_DEFAULT_TEXT_TOKENS, SdxlError, SdxlModel};

#[derive(Debug, Parser)]
#[command(
    name = "bench_sdxl",
    version,
    about = "Zero-Python Rust SDXL UNet2DConditionModel + Conv2d AutoencoderKL / AutoencoderKLFlux2 VAE benchmark & image decoder"
)]
struct Cli {
    /// Plan & verify `varena` block-group streaming offline for `--vram-gib` (CPU-only, no CUDA needed).
    #[arg(long = "inspect-plan")]
    inspect_plan: bool,

    /// Real `tensorfs` `.cozytensors` file or model folder for SDXL UNet (+ embedded VAE).
    #[arg(long, value_name = "PATH")]
    store: Option<PathBuf>,

    /// Optional separate `tensorfs` checkpoint for the VAE component (e.g. FLUX.2 `AutoencoderKLFlux2`).
    #[arg(long = "vae-store", value_name = "PATH")]
    vae_store: Option<PathBuf>,

    /// Run with deterministic synthetic BF16 weights (no checkpoint download required).
    #[arg(long)]
    synthetic: bool,

    /// Decode a latent directly through the zero-Python Conv2d VAE (skip UNet denoising).
    #[arg(long = "decode-only")]
    decode_only: bool,

    /// VAE architecture variant for `--decode-only --synthetic` (`sdxl` or `flux2`).
    #[arg(long = "vae-variant", default_value = "sdxl")]
    vae_variant: String,

    /// Skip the post-denoise VAE decode pass when benchmarking UNet throughput only.
    #[arg(long = "skip-vae")]
    skip_vae: bool,

    /// Path to the precompiled per-SM kernel sidecar (`libstrassen_kernels_sm89.so`).
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Target NVIDIA SM arch used to resolve default sidecar filename (`sm86`, `sm89`, `sm90`, `sm120`).
    #[arg(long, default_value = "sm89")]
    arch: String,

    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Output image width in pixels (multiple of 32 for SDXL UNet, multiple of 16 for FLUX.2 VAE).
    #[arg(long, default_value_t = 1024)]
    width: u32,

    /// Output image height in pixels.
    #[arg(long, default_value_t = 1024)]
    height: u32,

    /// CLIP+OpenCLIP text prompt token length (default: 77).
    #[arg(long = "text-tokens", default_value_t = SDXL_DEFAULT_TEXT_TOKENS)]
    text_tokens: u32,

    /// Denoising steps (default: 20).
    #[arg(long, default_value_t = SDXL_DEFAULT_STEPS)]
    steps: usize,

    /// Classifier-free guidance scale (default: 7.0; `<= 1.0` disables the negative branch).
    #[arg(long, default_value_t = SDXL_DEFAULT_GUIDANCE)]
    guidance: f32,

    /// Use Karras EDM sigmas (`rho = 7.0`) instead of standard SDXL EulerDiscrete sigmas.
    #[arg(long)]
    karras: bool,

    /// Deterministic PRNG seed for synthetic weights & initial noise.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Target VRAM cap in GiB (e.g. `6.0` for `sdxl-6g` streaming; configures `strassen::alloc::set_limit`).
    #[arg(long = "vram-gib")]
    vram_gib: Option<f64>,

    /// Disable `varena` VMM residency and use direct `cuMemAlloc_v2` device buffers.
    #[arg(long = "no-varena")]
    no_varena: bool,

    /// Disable per-stage `CUgraphExec` capture/replay (eager launches for A/B comparison).
    #[arg(long = "no-graphs")]
    no_graphs: bool,

    /// Load pre-encoded f32 binary inputs (`<DIR>/{latent,prompt_embeds,pooled_embeds}.bin` or `<LATENT.bin>` for `--decode-only`).
    #[arg(long = "load-inputs", value_name = "PATH")]
    load_inputs: Option<PathBuf>,

    /// Dump final denoised latent `[1, 4, H/8, W/8]` as raw little-endian f32 binary.
    #[arg(long = "dump-latent", value_name = "PATH")]
    dump_latent: Option<PathBuf>,

    /// Write decoded RGB image via pure Rust (`.png` default, or `.ppm`).
    #[arg(long = "out-image", value_name = "PATH")]
    out_image: Option<PathBuf>,

    /// Emit machine-readable JSON telemetry.
    #[arg(long)]
    json: bool,
}

fn main() -> ExitCode {
    let proc_t0 = Instant::now();
    let cli = Cli::parse();
    match run(cli, proc_t0) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("bench_sdxl: {err}");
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

fn run(cli: Cli, proc_t0: Instant) -> sdxl::Result<()> {
    let arch = SmArch::parse(&cli.arch).map_err(|e| SdxlError::Config(e.to_string()))?;

    if cli.inspect_plan {
        let model = SdxlModel::base_1_0();
        let vram_gib = cli.vram_gib.unwrap_or(6.0);
        let batch = if cli.guidance > 1.0 { 2 } else { 1 };
        let plan = model.plan_for_vram_gib(
            vram_gib,
            cli.width,
            cli.height,
            batch,
            cli.steps,
            QuantLane::Bf16,
        )?;
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&plan)?);
        } else {
            let gib = 1024.0 * 1024.0 * 1024.0;
            println!(
                "SDXL Plan ({:.2} GiB cap, {}x{}, batch={}, {} steps): mode={:?} | weights {:.2} GiB (pinned {:.1} MiB, max stage {:.1} MiB) | peak {:.2} GiB | evictions={} | WDDM-safe={}",
                plan.vram_gib,
                cli.width,
                cli.height,
                batch,
                cli.steps,
                plan.schedule.mode,
                plan.total_weight_bytes as f64 / gib,
                plan.pinned_bytes as f64 / (1024.0 * 1024.0),
                plan.max_stage_bytes as f64 / (1024.0 * 1024.0),
                plan.verification.peak_total_vram_bytes as f64 / gib,
                plan.schedule.summary().evict_ops,
                plan.verification.wddm_safe,
            );
        }
        return Ok(());
    }

    let vae_variant = VaeVariant::parse(&cli.vae_variant)?;
    let sidecar_path = cli
        .sidecar
        .unwrap_or_else(|| resolve_default_sidecar(arch));
    let vram_limit_bytes = cli
        .vram_gib
        .map(|gib| (gib * 1024.0 * 1024.0 * 1024.0) as u64);

    let cfg = SdxlBenchConfig {
        store_path: cli.store,
        vae_store_path: cli.vae_store,
        synthetic: cli.synthetic,
        decode_only: cli.decode_only,
        vae_variant,
        skip_vae: cli.skip_vae,
        sidecar_path,
        device: cli.device,
        width: cli.width,
        height: cli.height,
        text_tokens: cli.text_tokens,
        steps: cli.steps,
        guidance: cli.guidance,
        karras: cli.karras,
        seed: cli.seed,
        vram_limit_bytes,
        use_varena: !cli.no_varena,
        use_graphs: !cli.no_graphs,
        load_inputs: cli.load_inputs,
        dump_latent: cli.dump_latent,
        out_image: cli.out_image,
        process_init_ms: proc_t0.elapsed().as_secs_f64() * 1000.0,
    };

    run_gpu(cfg, cli.json)
}

#[cfg(feature = "cuda")]
fn run_gpu(cfg: SdxlBenchConfig, json: bool) -> sdxl::Result<()> {
    let report = if cfg.decode_only {
        sdxl::runner::gpu::run_decode_only(&cfg)?
    } else {
        let mut runner = sdxl::runner::gpu::SdxlGpuRunner::build(&cfg)?;
        runner.run_benchmark(&cfg)?
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "SDXL GPU Run: {} (SM{}, {}x{}, {} steps, CFG {:.1}, varena={}, cuGraph={})",
            report.variant,
            report.sm_code,
            report.width,
            report.height,
            report.steps,
            report.guidance,
            report.use_varena,
            report.use_graphs,
        );
        println!(
            "Timing: init {:.1} ms | upload {:.1} ms | capture {:.1} ms | step0 {:.1} ms | steady {:.1} ms/step | vae {:.1} ms",
            report.process_init_ms,
            report.initial_upload_ms,
            report.graph_capture_ms,
            report.step0_ms,
            report.steady_step_ms,
            report.vae_decode_ms,
        );
        println!(
            "Memory & I/O: peak VRAM {:.2} GiB | host RSS {:.1} MiB | disk {:.1} MiB ({:.2} GB/s) | H2D {:.1} MiB ({:.1} MiB/step) | evictions={} | prefetch_stall {:.1} ms",
            report.peak_vram_gib,
            report.peak_host_rss_bytes as f64 / (1024.0 * 1024.0),
            report.disk_bytes_read as f64 / (1024.0 * 1024.0),
            report.disk_gbps,
            report.h2d_bytes_moved as f64 / (1024.0 * 1024.0),
            report.h2d_bytes_per_step / (1024.0 * 1024.0),
            report.evictions,
            report.prefetch_stall_ms,
        );
        println!(
            "Integrity: latent_l2={:.4} | non_finite={}",
            report.latent_l2_norm, report.non_finite_count
        );
        if let Some(ref p) = report.output_image_path {
            println!("Wrote zero-Python RGB image to: {p}");
        }
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_gpu(_cfg: SdxlBenchConfig, _json: bool) -> sdxl::Result<()> {
    Err(SdxlError::Cuda(
        "bench_sdxl was built without `--features cuda`; rebuild with `cargo build --release -p sdxl --features cuda`"
            .into(),
    ))
}
