//! `bench_qwen2`: Zero-Python Rust Qwen-Image 2.1 (`strassen` v1) benchmark & parity binary.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use qwen_image_2::runner::Qwen2BenchConfig;
use qwen_image_2::{
    QWEN2_DEFAULT_STEPS, QwenImage2Error, QwenImage2Model, Result, plan_vmm_for_vram_gib,
    plan_vmm_matrix,
};
use strassen::kernels::{QuantLane, SmArch};
use strassen::models::DenoiseGeometry;
use strassen::ops::{AttnBackend, BenchWeightLane};

#[derive(Debug, Parser)]
#[command(
    name = "bench-qwen2",
    version,
    about = "Zero-Python Rust Qwen-Image 2.1 (1 MP & 4 MP) strassen v1 GPU runner & benchmark"
)]
struct Cli {
    /// Print verified offline VMM streaming plan(s) for Qwen-Image 2.1 without a GPU.
    #[arg(long = "inspect-plan")]
    inspect_plan: bool,

    /// Quantization lane (`auto`, `bf16`, `int8`, or for `--inspect-plan`: `w4a8`, `nvfp4`, `svdq-nvfp4`).
    #[arg(long, default_value = "auto")]
    lane: String,

    /// Attention backend (`auto`, `fa2`, `cudnn`, or `scalar`).
    #[arg(long = "attn-backend", default_value = "auto")]
    attn_backend: String,

    /// Real `tensorfs` `.cozytensors` file or checkpoint directory to load weights from.
    #[arg(long, value_name = "PATH")]
    store: Option<PathBuf>,

    /// Use deterministic synthetic BF16 weights.
    #[arg(long)]
    synthetic: bool,

    /// Path to the precompiled per-SM kernel sidecar (`libstrassen_kernels_sm{arch}.so`).
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Directory holding raw parity inputs (`latents`, `prompt_embeds`, optional `meta.json`, `sigmas.json`).
    #[arg(long = "load-inputs", value_name = "DIR")]
    load_inputs: Option<PathBuf>,

    /// Dump final denoised latent as raw little-endian float32 (`[img_tokens, 64]`).
    #[arg(long = "dump-latent", value_name = "PATH")]
    dump_latent: Option<PathBuf>,

    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Output image width in pixels (must be a multiple of 32).
    #[arg(long, default_value_t = 1024)]
    width: u32,

    /// Output image height in pixels (must be a multiple of 32).
    #[arg(long, default_value_t = 1024)]
    height: u32,

    /// Prompt token count when not loading `--load-inputs` (default: 128).
    #[arg(long = "text-tokens", default_value_t = 128)]
    text_tokens: u32,

    /// Denoising steps (default: 40; ignored when `--turbo` is set).
    #[arg(long, default_value_t = QWEN2_DEFAULT_STEPS)]
    steps: usize,

    /// Use Alibaba PAI Fun Acc 4-step PDD Turbo sigma schedule.
    #[arg(long)]
    turbo: bool,

    /// Deterministic PRNG seed for synthetic weights and initial noise.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Optional GPU VRAM capacity cap in GiB (e.g. `6.0` for `qwen4mp-6g` streaming).
    #[arg(long = "vram-gib")]
    vram_gib: Option<f64>,

    /// Disable VMM streaming residency.
    #[arg(long = "no-vmm")]
    no_vmm: bool,

    /// Disable per-block CUDA Graph capture/replay (run eager launches for A/B timing).
    #[arg(long = "no-graphs")]
    no_graphs: bool,

    /// Target NVIDIA SM architecture (`sm80`..`sm121`).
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
    for c in [
        PathBuf::from(&fname),
        PathBuf::from("crates/kernels/target").join(&fname),
        PathBuf::from("target").join(&fname),
    ] {
        if c.exists() {
            return c;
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
    let arch = SmArch::parse(&cli.arch)?;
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
        let plans = match cli.vram_gib {
            Some(gib) => vec![plan_vmm_for_vram_gib(&model, gib, &geom, lane)?],
            None => plan_vmm_matrix(&model, &geom, lane)?,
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

    let cfg = Qwen2BenchConfig {
        store_path: cli.store,
        synthetic: cli.synthetic,
        sidecar_path: cli.sidecar.unwrap_or_else(|| resolve_default_sidecar(arch)),
        load_inputs: cli.load_inputs,
        dump_latent: cli.dump_latent,
        device: cli.device,
        width: cli.width,
        height: cli.height,
        text_tokens: cli.text_tokens,
        steps: cli.steps,
        turbo: cli.turbo,
        seed: cli.seed,
        vram_limit_bytes: cli.vram_gib.map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64),
        use_vmm: !cli.no_vmm,
        use_graphs: !cli.no_graphs,
        weight_lane: BenchWeightLane::parse(&cli.lane)?,
        attn_backend: AttnBackend::parse(&cli.attn_backend)?,
    };
    run_gpu_benchmark(&cfg, cli.json)
}

#[cfg(feature = "cuda")]
fn run_gpu_benchmark(cfg: &Qwen2BenchConfig, json: bool) -> Result<()> {
    let report = qwen_image_2::runner::run_cuda_benchmark(cfg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Qwen-Image 2.1 GPU Bench ({} | sm_{} | {}x{} | {} steps | total={:.1} ms | steady={:.1} ms | l2={:.4})",
            report.model,
            report.sm_code,
            report.width,
            report.height,
            report.steps,
            report.total_denoise_ms,
            report.steady_step_ms,
            report.latent_l2_norm,
        );
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_gpu_benchmark(_cfg: &Qwen2BenchConfig, _json: bool) -> Result<()> {
    Err(QwenImage2Error::Executor(
        strassen::Error::CudaUnavailable(
            "bench-qwen2 GPU execution requires rebuilding with `--features cuda`".into(),
        ),
    ))
}
