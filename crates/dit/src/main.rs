//! `ember-dit` CLI & drop-in `executor-api` binary (`xs-232`, Vertical Slice 1).
//!
//! Usage:
//! - `ember-dit --inspect-plan <CHECKPOINT.cozytensors|DIR> [--vram-gib 6.0] [--width 1024] [--height 1024] [--steps 50] [--turbo] [--arch sm120] [--json]`
//! - `ember-dit --kernels [--json]`
//! - `ember-dit --serve-socket <UNIX_SOCKET> [--vram-gib 6.0] [--arch sm120]`

#![deny(unsafe_code)]
#![deny(unreachable_pub)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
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

    /// Print the native CUDA kernel inventory reused from `cozy-runtime/kernels/csrc/`.
    #[arg(long)]
    kernels: bool,

    /// Connect to a TensorD `executor-api` Unix socket and run the executor server loop.
    #[arg(long = "serve-socket", value_name = "SOCKET")]
    serve_socket: Option<PathBuf>,

    /// Target GPU VRAM capacity in GiB for VMM streaming plan calculation (default: 6.0 GiB).
    #[arg(long = "vram-gib", default_value_t = 6.0)]
    vram_gib: f64,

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
    #[arg(long, default_value = "sm120")]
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

fn run(cli: Cli) -> ember_dit::Result<()> {
    let arch = SmArch::parse(&cli.arch)?;
    let vram_bytes = (cli.vram_gib * 1024.0 * 1024.0 * 1024.0) as u64;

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
            text_tokens: 512,
            reference_tokens: 0,
        };
        let report = ember_dit::inspect_checkpoint_plan(
            &path,
            vram_bytes,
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
                default_vram_bytes: vram_bytes,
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
        "specify one of `--inspect-plan <PATH>`, `--kernels`, or `--serve-socket <SOCKET>`".into(),
    ))
}
