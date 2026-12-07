//! `ember-dit` CLI & drop-in `executor-api` binary (`xs-232`, Slices 1 & 2).
//!
//! Usage:
//! - `ember-dit --inspect-plan <CHECKPOINT.cozytensors|DIR> [--vram-gib 6.0] [--width 1024] [--height 1024] [--steps 50] [--turbo] [--arch sm120] [--json]`
//! - `ember-dit --bench-flux2 --variant klein-4b|klein-9b|dev --steps 4 --width 1024 --height 1024 [--store <PATH> | --synthetic] [--vram-gib 6.0] [--sidecar <PATH>] [--dump-latent <PATH>] [--json]`
//! - `ember-dit --kernels [--json]`
//! - `ember-dit --serve-socket <UNIX_SOCKET> [--vram-gib 6.0] [--arch sm120]`

#![deny(unsafe_code)]
#![deny(unreachable_pub)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use ember_dit::flux2_runner::{Flux2BenchConfig, Flux2BenchVariant};
use ember_dit::kernels::{
    KernelRegistry, SmArch, TARGET_BUNDLE_FOOTPRINT_MAX_MIB, TARGET_BUNDLE_FOOTPRINT_MIN_MIB,
};
use ember_dit::models::DenoiseGeometry;
use ember_dit::server::ServerConfig;

#[derive(Debug, Parser)]
#[command(
    name = "ember-dit",
    version,
    about = "Zero-Python Rust DiT executor (xs-232): TensorFS + varena VMM + explicit per-block cuGraphLaunch"
)]
struct Cli {
    /// Inspect a `.cozytensors` header file or model folder offline and verify its VMM streaming plan.
    #[arg(long = "inspect-plan", value_name = "PATH")]
    inspect_plan: Option<PathBuf>,

    /// Run a real zero-Python CUDA/cuBLASLt/varena FLUX.2 denoising benchmark on GPU (`--features cuda`).
    #[arg(long = "bench-flux2")]
    bench_flux2: bool,

    /// FLUX.2 variant for `--bench-flux2` (`klein-4b`, `klein-9b`, or `dev`).
    #[arg(long, default_value = "klein-4b")]
    variant: String,

    /// Real `tensorfs` `.cozytensors` file or model folder to load weights from during `--bench-flux2`.
    #[arg(long, value_name = "PATH")]
    store: Option<PathBuf>,

    /// Use deterministic synthetic BF16 weights for `--bench-flux2` (benchmark without downloading a checkpoint).
    #[arg(long)]
    synthetic: bool,

    /// Path to the precompiled per-SM kernel sidecar (`libember_kernels_sm89.so`).
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Dump final denoised latent as raw little-endian float32 values (`[img_tokens, out_channels]`) for parity comparison.
    #[arg(long = "dump-latent", value_name = "PATH")]
    dump_latent: Option<PathBuf>,

    /// CUDA device ordinal for `--bench-flux2` (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Prompt token count for `--inspect-plan` / `--bench-flux2` (default: 512).
    #[arg(long = "text-tokens", default_value_t = 512)]
    text_tokens: u32,

    /// Optional embedded guidance scale for FLUX.2 [dev] (default: 4.0 on [dev], unused on [klein]).
    #[arg(long)]
    guidance: Option<f32>,

    /// Deterministic PRNG seed for `--bench-flux2` initial noise and synthetic weights.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Disable `varena` VMM residency and allocate weights with direct `cuMemAlloc_v2` `DeviceBuf`s.
    #[arg(long = "no-varena")]
    no_varena: bool,

    /// Disable per-block `CUgraphExec` capture/replay (run eager launches for A/B timing).
    #[arg(long = "no-graphs")]
    no_graphs: bool,

    /// Print the native CUDA kernel inventory reused from `cozy-runtime/kernels/csrc/`.
    #[arg(long)]
    kernels: bool,

    /// Connect to a TensorD `executor-api` Unix socket and run the executor server loop.
    #[arg(long = "serve-socket", value_name = "SOCKET")]
    serve_socket: Option<PathBuf>,

    /// Target GPU VRAM capacity cap in GiB (defaults to 6.0 GiB for `--inspect-plan`/`--serve-socket`;
    /// optional `varena::set_limit` cap for `--bench-flux2`).
    #[arg(long = "vram-gib")]
    vram_gib: Option<f64>,

    /// Output image width in pixels (must be a multiple of 16 for FLUX.2).
    #[arg(long, default_value_t = 1024)]
    width: u32,

    /// Output image height in pixels (must be a multiple of 16 for FLUX.2).
    #[arg(long, default_value_t = 1024)]
    height: u32,

    /// Denoising steps (ignored when `--turbo` is set on FLUX.2, which uses 8 Turbo sigmas).
    #[arg(long, default_value_t = 50)]
    steps: usize,

    /// Use the 8-step Turbo sigma schedule.
    #[arg(long)]
    turbo: bool,

    /// Target NVIDIA SM architecture (`sm80`, `sm86`, `sm89`, `sm90`, `sm100`, `sm120`, `sm121`).
    #[arg(long, default_value = "sm89")]
    arch: String,

    /// Emit machine-readable JSON output.
    #[arg(long)]
    json: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ember-dit: {err}");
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

fn run(cli: Cli) -> ember_dit::Result<()> {
    let arch = SmArch::parse(&cli.arch)?;
    let plan_vram_bytes = (cli.vram_gib.unwrap_or(6.0) * 1024.0 * 1024.0 * 1024.0) as u64;

    if cli.bench_flux2 {
        let variant = Flux2BenchVariant::parse(&cli.variant)?;
        let sidecar_path = cli
            .sidecar
            .unwrap_or_else(|| resolve_default_sidecar(arch));
        let vram_limit_bytes = cli
            .vram_gib
            .map(|gib| (gib * 1024.0 * 1024.0 * 1024.0) as u64);
        let cfg = Flux2BenchConfig {
            variant,
            store_path: cli.store,
            synthetic: cli.synthetic,
            sidecar_path,
            device: cli.device,
            width: cli.width,
            height: cli.height,
            text_tokens: cli.text_tokens,
            steps: cli.steps,
            turbo: cli.turbo,
            guidance: cli.guidance,
            seed: cli.seed,
            vram_limit_bytes,
            use_varena: !cli.no_varena,
            use_graphs: !cli.no_graphs,
            dump_latent: cli.dump_latent,
        };
        return run_bench_flux2(cfg, cli.json);
    }

    if cli.kernels {
        let reg = KernelRegistry::native_inventory();
        if cli.json {
            println!("{}", serde_json::to_string_pretty(reg.descriptors())?);
        } else {
            println!(
                "ember-dit native CUDA kernel inventory ({} units; per-SM C-ABI sidecar {} ~{} MiB via libloading, multi-SM catalog ~{} MiB [target {}–{} MiB], zero Python/PyTorch):",
                reg.descriptors().len(),
                arch.sidecar_filename(),
                reg.estimated_sidecar_mib(arch),
                reg.total_estimated_fatbin_mib(),
                TARGET_BUNDLE_FOOTPRINT_MIN_MIB,
                TARGET_BUNDLE_FOOTPRINT_MAX_MIB,
            );
            for d in reg.descriptors() {
                println!(
                    "  - {:28} {:>3} MiB  arches={:?}  sources={:?}",
                    d.id, d.estimated_fatbin_mib, d.supported_arches, d.csrc_files
                );
            }
        }
        return Ok(());
    }

    if let Some(path) = cli.inspect_plan {
        let geom = DenoiseGeometry {
            width: cli.width,
            height: cli.height,
            frames: 1,
            batch: 1,
            text_tokens: cli.text_tokens,
            reference_tokens: 0,
        };
        let report = ember_dit::inspect_checkpoint_plan(
            &path,
            plan_vram_bytes,
            geom,
            cli.steps,
            cli.turbo,
            arch,
        )?;
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            let gib = 1024.0 * 1024.0 * 1024.0;
            println!(
                "Model: {} ({:?}, component={}, lane={:?})",
                report.variant, report.family, report.component, report.dominant_lane
            );
            println!(
                "Weights: {} tensors | stored {:.2} GiB | logical {:.2} GiB | pinned {:.1} MiB | {} blocks (max {:.1} MiB)",
                report.total_tensors,
                report.total_stored_bytes as f64 / gib,
                report.total_logical_bytes as f64 / gib,
                report.pinned_bytes as f64 / (1024.0 * 1024.0),
                report.block_count,
                report.max_block_bytes as f64 / (1024.0 * 1024.0),
            );
            println!(
                "VMM Plan ({:.2} GiB cap): mode={:?} | peak {:.2} GiB | max concurrent blocks={} | overlapped prefetches={} | evictions={} | WDDM-safe={}",
                report.budget.capacity_bytes as f64 / gib,
                report.schedule_summary.mode,
                report.verification.peak_total_vram_bytes as f64 / gib,
                report.schedule_summary.max_concurrent_blocks,
                report.verification.overlapped_prefetches,
                report.schedule_summary.evict_ops,
                report.verification.wddm_safe,
            );
            println!(
                "Kernels ({:?}): linear={} | attention={}",
                report.target_arch,
                report.selected_linear_kernel,
                report.selected_attention_kernel
            );
        }
        return Ok(());
    }

    if let Some(socket) = cli.serve_socket {
        #[cfg(unix)]
        {
            let cfg = ServerConfig {
                default_vram_bytes: plan_vram_bytes,
                target_arch: arch,
                transport_challenge: std::env::var("COZY_TRANSPORT_CHALLENGE").unwrap_or_default(),
            };
            return ember_dit::server::serve_unix_socket(&socket, cfg);
        }
        #[cfg(not(unix))]
        {
            let _ = socket;
            return Err(ember_dit::Error::Config(
                "Unix socket serve mode is only available on Unix targets".into(),
            ));
        }
    }

    Err(ember_dit::Error::Config(
        "specify one of `--inspect-plan <PATH>`, `--bench-flux2`, `--kernels`, or `--serve-socket <SOCKET>`".into(),
    ))
}

#[cfg(feature = "cuda")]
fn run_bench_flux2(cfg: Flux2BenchConfig, json: bool) -> ember_dit::Result<()> {
    let mut runner = ember_dit::flux2_runner::gpu::Flux2GpuRunner::build(&cfg)?;
    let report = runner.run_benchmark(&cfg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let gib = 1024.0 * 1024.0 * 1024.0;
        let mib = 1024.0 * 1024.0;
        println!(
            "FLUX.2 GPU Benchmark: {} (SM{}, weights={}, varena={}, cuGraph={})",
            report.variant,
            report.sm_code,
            if report.synthetic_weights {
                "synthetic-bf16"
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
            "Memory: weights {:.2} GiB | activations {:.1} MiB | peak VRAM {:.2} / {:.2} GiB",
            report.weight_bytes as f64 / gib,
            report.activation_bytes as f64 / mib,
            report.peak_vram_used_bytes as f64 / gib,
            report.total_vram_bytes as f64 / gib,
        );
        if let (Some(res), Some(filled), Some(evicts)) = (
            report.varena_resident_bytes,
            report.varena_filled_bytes,
            report.varena_evictions,
        ) {
            println!(
                "Varena VMM: resident {:.2} GiB | total filled {:.2} GiB | evictions {}",
                res as f64 / gib,
                filled as f64 / gib,
                evicts,
            );
        }
        println!(
            "Setup: {:.1} ms | Graph Capture: total {:.1} ms (double {:.2} ms/blk, single {:.2} ms/blk)",
            report.weight_setup_ms,
            report.graph_capture_total_ms,
            report.mean_double_block_capture_ms,
            report.mean_single_block_capture_ms,
        );
        println!(
            "Replay: double {:.2} ms/blk | single {:.2} ms/blk | steady-state {:.1} ms/step | total {:.1} ms",
            report.mean_double_block_replay_ms,
            report.mean_single_block_replay_ms,
            report.steady_state_step_ms,
            report.total_denoise_ms,
        );
        println!("Per-step ms: {:?}", report.step_ms);
        println!(
            "Final latent ({} elems): min={:.4} max={:.4} mean={:.6} l2={:.4} non_finite={}",
            report.latent_stats.elements,
            report.latent_stats.min,
            report.latent_stats.max,
            report.latent_stats.mean,
            report.latent_stats.l2_norm,
            report.latent_stats.non_finite,
        );
        if let Some(ref p) = report.dumped_latent_path {
            println!("Dumped latent f32 binary to: {p}");
        }
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_bench_flux2(_cfg: Flux2BenchConfig, _json: bool) -> ember_dit::Result<()> {
    Err(ember_dit::Error::CudaUnavailable(
        "ember-dit was built without `--features cuda`; rebuild with `cargo build --release -p ember-dit --features cuda`"
            .into(),
    ))
}
