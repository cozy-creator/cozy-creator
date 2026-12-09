//! `bench-qwen2`: Zero-Python Rust Qwen-Image 2.1 1 MP & 4 MP (`2048×2048`) CUDA/cuBLASLt/`varena`
//! GPU benchmark & parity runner (`crates/models/qwen-image-2`).
//!
//! Examples:
//! - Offline VMM plan matrix (6/8/24/32/141/180 GiB):
//!   `bench-qwen2 --inspect-plan --width 2048 --height 2048 --json`
//! - Real GPU synthetic 4 MP 6 GiB (`qwen4mp-6g`) VMM streaming benchmark:
//!   `bench-qwen2 --synthetic --width 2048 --height 2048 --steps 4 --turbo --vram-gib 6.0 --json`
//! - Real TensorFS checkpoint parity test against Python `packages/qwen-image-2`:
//!   `bench-qwen2 --store /path/to/qwen-image-2.1 --width 1024 --height 1024 --steps 4 --load-inputs /tmp/in --dump-latent /tmp/out.f32 --json`

#![deny(unsafe_code)]
#![deny(unreachable_pub)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use ember_dit::flux2_runner::{AttnBackend, BenchWeightLane};
use ember_dit::models::DenoiseGeometry;
use ember_kernels::{QuantLane, SmArch};
use qwen_image_2::runner::Qwen2BenchConfig;
use qwen_image_2::{
    QWEN2_DEFAULT_STEPS, QwenImage2Error, QwenImage2Model, Result, plan_vmm_for_vram_gib,
    plan_vmm_matrix,
};

#[derive(Debug, Parser)]
#[command(
    name = "bench-qwen2",
    version,
    about = "Zero-Python Rust Qwen-Image 2.1 (1 MP & 4 MP) CUDA/cuBLASLt/varena GPU runner & benchmark"
)]
struct Cli {
    /// Print verified offline `varena` VMM streaming plan(s) for Qwen-Image 2.1 without a GPU.
    #[arg(long = "inspect-plan")]
    inspect_plan: bool,

    /// Quantization lane (`auto`, `bf16`, `int8`, or for `--inspect-plan`: `w4a8`, `nvfp4`, `svdq-nvfp4`).
    #[arg(long, default_value = "auto")]
    lane: String,

    /// Attention backend (`auto` = cuDNN 9 on sm_90/100/103 & FA2 on sm_80/86/89/120, `fa2`, `cudnn`, or `scalar`).
    #[arg(long = "attn-backend", default_value = "auto")]
    attn_backend: String,

    /// Real `tensorfs` `.cozytensors` file or checkpoint directory to load weights from.
    #[arg(long, value_name = "PATH")]
    store: Option<PathBuf>,

    /// Use deterministic synthetic BF16 weights (benchmark without downloading a checkpoint).
    #[arg(long)]
    synthetic: bool,

    /// Path to the precompiled per-SM kernel sidecar (`libember_kernels_sm{arch}.so`).
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Directory holding raw parity inputs (`latents.{bf16,f32,bin}`, `prompt_embeds.{bf16,f32,bin}`,
    /// optional `meta.json` and `sigmas.json`) for exact numerical parity against Python.
    #[arg(long = "load-inputs", value_name = "DIR")]
    load_inputs: Option<PathBuf>,

    /// Dump final denoised latent as raw little-endian float32 (`[img_tokens, 64]`).
    #[arg(long = "dump-latent", value_name = "PATH")]
    dump_latent: Option<PathBuf>,

    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Output image width in pixels (must be a multiple of 32; 1024 for 1 MP, 2048 for 4 MP).
    #[arg(long, default_value_t = 1024)]
    width: u32,

    /// Output image height in pixels (must be a multiple of 32; 1024 for 1 MP, 2048 for 4 MP).
    #[arg(long, default_value_t = 1024)]
    height: u32,

    /// Prompt token count when not loading `--load-inputs` (default: 128).
    #[arg(long = "text-tokens", default_value_t = 128)]
    text_tokens: u32,

    /// Denoising steps (default: 40; ignored when `--turbo` is set, which uses 4 Fun Acc sigmas).
    #[arg(long, default_value_t = QWEN2_DEFAULT_STEPS)]
    steps: usize,

    /// Use Alibaba PAI Fun Acc 4-step PDD Turbo sigma schedule.
    #[arg(long)]
    turbo: bool,

    /// Deterministic PRNG seed for synthetic weights and initial noise.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Optional GPU VRAM capacity cap in GiB (e.g. `6.0` for `qwen4mp-6g` VMM streaming).
    #[arg(long = "vram-gib")]
    vram_gib: Option<f64>,

    /// Disable `varena` VMM residency and allocate weights with direct `cuMemAlloc_v2`.
    #[arg(long = "no-varena")]
    no_varena: bool,

    /// Disable per-block `CUgraphExec` capture/replay (run eager launches for A/B timing).
    #[arg(long = "no-graphs")]
    no_graphs: bool,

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
            eprintln!("bench-qwen2: {err}");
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

fn parse_lane(raw: &str) -> Result<QuantLane> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "bf16" => Ok(QuantLane::Bf16),
        "fp16" => Ok(QuantLane::Fp16),
        "int8" | "int8.convrot" => Ok(QuantLane::Int8ConvRot),
        "w4a8" | "w4a8.convrot" => Ok(QuantLane::W4A8ConvRot),
        "nvfp4" => Ok(QuantLane::Nvfp4),
        "svdq-nvfp4" | "svdq.nvfp4" => Ok(QuantLane::SvdqNvfp4),
        other => Err(QwenImage2Error::Config(format!(
            "unknown --lane {other:?}; expected auto|bf16|int8|w4a8|nvfp4|svdq-nvfp4"
        ))),
    }
}

fn run(cli: Cli) -> Result<()> {
    let arch = SmArch::parse(&cli.arch).map_err(ember_dit::Error::from)?;

    if cli.inspect_plan {
        let lane = parse_lane(&cli.lane)?;
        let model = QwenImage2Model::base_21();
        let geom = DenoiseGeometry {
            width: cli.width,
            height: cli.height,
            frames: 1,
            batch: 1,
            text_tokens: cli.text_tokens,
            reference_tokens: 0,
        };
        let plans = if let Some(gib) = cli.vram_gib {
            vec![plan_vmm_for_vram_gib(&model, gib, &geom, lane)?]
        } else {
            plan_vmm_matrix(&model, &geom, lane)?
        };
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&plans)?);
        } else {
            let gib = 1024.0 * 1024.0 * 1024.0;
            println!(
                "Qwen-Image 2.1 VMM plans ({}x{}, text={}, lane={:?}, 32 blocks, 297 tensors):",
                cli.width, cli.height, cli.text_tokens, lane
            );
            for p in &plans {
                println!(
                    "  {:>5.1} GiB: mode={:?} | peak={:.2} GiB | pinned={:.0} MiB | act={:.0} MiB | max_blk={:.0} MiB | concurrent={} | evicts={} | wddm_safe={}",
                    p.vram_gib,
                    p.mode,
                    p.verification.peak_total_vram_bytes as f64 / gib,
                    p.pinned_bytes as f64 / (1024.0 * 1024.0),
                    p.activation_bytes as f64 / (1024.0 * 1024.0),
                    p.max_block_bytes as f64 / (1024.0 * 1024.0),
                    p.summary.max_concurrent_blocks,
                    p.summary.evict_ops,
                    p.verification.wddm_safe,
                );
            }
        }
        return Ok(());
    }

    let weight_lane = BenchWeightLane::parse(&cli.lane)?;
    let attn_backend = AttnBackend::parse(&cli.attn_backend)?;
    let sidecar_path = cli
        .sidecar
        .unwrap_or_else(|| resolve_default_sidecar(arch));
    let vram_limit_bytes = cli
        .vram_gib
        .map(|gib| (gib * 1024.0 * 1024.0 * 1024.0) as u64);

    let cfg = Qwen2BenchConfig {
        store_path: cli.store,
        synthetic: cli.synthetic,
        sidecar_path,
        load_inputs: cli.load_inputs,
        dump_latent: cli.dump_latent,
        device: cli.device,
        width: cli.width,
        height: cli.height,
        text_tokens: cli.text_tokens,
        steps: cli.steps,
        turbo: cli.turbo,
        seed: cli.seed,
        vram_limit_bytes,
        use_varena: !cli.no_varena,
        use_graphs: !cli.no_graphs,
        weight_lane,
        attn_backend,
    };

    run_gpu_benchmark(cfg, cli.json)
}

#[cfg(feature = "cuda")]
fn run_gpu_benchmark(cfg: Qwen2BenchConfig, json: bool) -> Result<()> {
    let mut runner = qwen_image_2::runner::gpu::QwenImage2GpuRunner::build(&cfg)?;
    let report = runner.run_benchmark(&cfg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let gib = 1024.0 * 1024.0 * 1024.0;
        println!(
            "Qwen-Image 2.1 GPU Bench ({} | sm_{} | lane={} | attn={} | {}x{} [{} img + {} txt] | {} steps | varena={} graphs={} synthetic={})",
            report.model,
            report.sm_code,
            report.weight_lane,
            report.attn_backend,
            report.width,
            report.height,
            report.img_tokens,
            report.txt_tokens,
            report.steps,
            report.use_varena,
            report.use_graphs,
            report.synthetic_weights,
        );
        println!(
            "  Init: process={:.1} ms | disk={:.1} ms ({:.2} GiB @ {:.2} GB/s) | upload={:.1} ms | capture={:.1} ms",
            report.process_init_ms,
            report.disk_load_ms,
            report.disk_bytes_read as f64 / gib,
            report.disk_gbps,
            report.initial_upload_ms,
            report.graph_capture_ms,
        );
        println!(
            "  Denoise: total={:.1} ms | step0={:.1} ms | steady={:.1} ms | mean_block={:.2} ms | stall={:.1} ms",
            report.total_denoise_ms,
            report.step0_ms,
            report.steady_step_ms,
            report.mean_block_ms,
            report.prefetch_stall_ms,
        );
        println!(
            "  Memory: peak_vram={:.2}/{:.2} GiB | weights={:.2} GiB | act={:.2} GiB | kv={:.1} MiB (gpu={}) | h2d={:.2} GiB | evicts={} | rss={:.2} GiB",
            report.peak_vram_gib,
            report.total_vram_bytes as f64 / gib,
            report.weight_bytes as f64 / gib,
            report.activation_bytes as f64 / gib,
            report.kv_cache_bytes as f64 / (1024.0 * 1024.0),
            report.kv_cache_on_gpu,
            report.h2d_bytes_moved as f64 / gib,
            report.evictions,
            report.peak_host_rss_bytes as f64 / gib,
        );
        println!(
            "  Latent: elems={} non_finite={} l2={:.4} min={:.4} max={:.4} mean={:.6}",
            report.latent_stats.elements,
            report.non_finite_count,
            report.latent_l2_norm,
            report.latent_stats.min,
            report.latent_stats.max,
            report.latent_stats.mean,
        );
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_gpu_benchmark(_cfg: Qwen2BenchConfig, _json: bool) -> Result<()> {
    Err(QwenImage2Error::Executor(
        ember_dit::Error::CudaUnavailable(
            "bench-qwen2 GPU execution requires rebuilding with `--features cuda`".into(),
        ),
    ))
}
