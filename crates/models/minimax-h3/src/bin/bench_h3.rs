//! Zero-Python Rust MiniMax-H3 joint audio-video DiT multi-GPU Ulysses runner & benchmark
//! built cleanly on `strassen::v1` (`bench_h3`).
//!
//! Examples:
//! - Offline VMM streaming & Ulysses plan (CPU-only, no GPU needed):
//!   `bench_h3 --inspect-plan --duration 15 --gpus 7 --vram-gib 24 --lane nvfp4`
//! - Synthetic 15s 1344x768 chunked 6 GiB VRAM benchmark:
//!   `bench_h3 --synthetic --duration 15 --vram-gib 6.0 --lane auto --sidecar ./libstrassen_kernels_sm89.so --json`
//! - Real TensorFS checkpoint parity run against Python `packages/minimax-h3`:
//!   `bench_h3 --store /path/to/minimax-h3 --load-inputs /tmp/h3_in --dump-latent /tmp/h3_out.f32 --sidecar ./libstrassen_kernels_sm89.so`

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use minimax_h3::runner::{H3BenchConfig, H3UlyssesTopology, parse_quant_policy};
use minimax_h3::{
    H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_TURBO_EVALUATIONS, H3SequenceGeometry, KeyframeAnchor,
    MinimaxH3Model, MinimaxH3Variant, frames_for_duration,
};
use strassen::kernels::QuantLane;

#[derive(Debug, Parser)]
#[command(
    name = "bench_h3",
    about = "Zero-Python Rust MiniMax-H3 joint audio-video DiT strassen v1 runner & benchmark"
)]
struct Cli {
    /// Path to a local TensorFS `cozytensors` MiniMax-H3 checkpoint directory.
    #[arg(long)]
    store: Option<PathBuf>,

    /// Run with deterministic synthetic weights (for instant GPU architecture benchmarking).
    #[arg(long)]
    synthetic: bool,

    /// Model trunk variant: `fl2va` (`transformer`) or `ref2va` (`transformer_ref`).
    #[arg(long, default_value = "fl2va")]
    variant: String,

    /// Path to the precompiled per-SM Strassen kernel sidecar (`libstrassen_kernels_sm{86,89,90,120}.so`).
    #[arg(long, default_value = "libstrassen_kernels_sm89.so")]
    sidecar: PathBuf,

    /// Starting CUDA device ordinal (uses `[device .. device + gpus]`).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Number of GPUs for Ulysses Sequence Parallelism (`1, 2, 4, 7, 8`, or any `P >= 1`).
    #[arg(long, default_value_t = 1)]
    gpus: usize,

    /// Optional explicit Ulysses world size override (`--world-size`).
    #[arg(long = "world-size")]
    world_size: Option<usize>,

    /// Local Ulysses rank ordinal (`0..world_size`, default `0`).
    #[arg(long, default_value_t = 0)]
    rank: usize,

    /// Video canvas width in pixels (multiple of 32; default 1344).
    #[arg(long, default_value_t = H3_DEFAULT_WIDTH)]
    width: u32,

    /// Video canvas height in pixels (multiple of 32; default 768).
    #[arg(long, default_value_t = H3_DEFAULT_HEIGHT)]
    height: u32,

    /// Video duration in whole seconds (5..=15; snapped to `17n + 5` frames: 5s=124, 15s=362).
    /// Ignored when `--frames` is set explicitly.
    #[arg(long, default_value_t = 5)]
    duration: u32,

    /// Explicit pixel frame count (snapped up to `17n + 5`; overrides `--duration`).
    #[arg(long)]
    frames: Option<u32>,

    /// Text conditioning sequence length (Qwen3-VL tokens).
    #[arg(long, default_value_t = 128)]
    text_tokens: usize,

    /// Optional keyframe anchors (`first`, `last`, or `first,last`).
    #[arg(long)]
    keyframes: Option<String>,

    /// Number of transformer denoising evaluations (default 8 for PDD-8 Turbo, 30 for `--no-turbo`).
    #[arg(long)]
    steps: Option<usize>,

    /// Disable PDD-8 Turbo schedule (switches default step count to 30 full flow-matching steps).
    #[arg(long)]
    no_turbo: bool,

    /// VRAM limit in GiB (e.g. 6.0, 8.0, 24.0, 32.0, 141.0, 180.0).
    #[arg(long)]
    vram_gib: Option<f64>,

    /// Optional query/token activation chunk size for tight-VRAM 15s 109k-token 3-phase execution.
    #[arg(long)]
    chunk_tokens: Option<usize>,

    /// Disable VMM block streaming.
    #[arg(long = "no-vmm")]
    no_vmm: bool,

    /// Disable per-block CUDA Graph capture/replay (execute eagerly).
    #[arg(long)]
    no_graphs: bool,

    /// Deterministic PRNG seed for synthetic weights and initial latents.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Directory containing binary parity inputs (`video_latent`, `audio_latent`, `prompt_embeds`, optional `meta.json`).
    #[arg(long)]
    load_inputs: Option<PathBuf>,

    /// Output path for dumping final denoised video latent (`f32`); audio latent dumps to `<stem>.audio.f32`.
    #[arg(long)]
    dump_latent: Option<PathBuf>,

    /// Precision lane (`auto|bf16|int8|fp8|nvfp4`).
    #[arg(long, default_value = "auto")]
    lane: String,

    /// Emit machine-readable JSON report (default output format; accepted for CLI compatibility).
    #[arg(long)]
    json: bool,

    /// Emit offline VMM streaming & Ulysses plan as JSON without initializing CUDA.
    #[arg(long)]
    inspect_plan: bool,
}

fn parse_keyframes(raw: Option<&str>) -> Result<Vec<KeyframeAnchor>, String> {
    let Some(s) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.to_ascii_lowercase().as_str() {
            "first" => out.push(KeyframeAnchor::First),
            "last" => out.push(KeyframeAnchor::Last),
            other => {
                return Err(format!(
                    "unknown keyframe anchor {other:?}; expected first|last"
                ));
            }
        }
    }
    Ok(out)
}

fn parse_inspect_lane(raw: &str) -> Result<QuantLane, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "bf16" => Ok(QuantLane::Bf16),
        "fp16" | "f16" => Ok(QuantLane::Fp16),
        "fp8" | "fp8.rowwise" => Ok(QuantLane::Fp8Rowwise),
        "int8" | "int8.convrot" => Ok(QuantLane::Int8ConvRot),
        "w4a8" | "w4a8.convrot" => Ok(QuantLane::W4A8ConvRot),
        "nvfp4" => Ok(QuantLane::Nvfp4),
        "svdq-nvfp4" | "svdq_nvfp4" => Ok(QuantLane::SvdqNvfp4),
        other => Err(format!(
            "unknown --lane {other:?}; expected auto|bf16|fp8|int8|nvfp4"
        )),
    }
}

fn run(cli: Cli) -> Result<(), String> {
    let _ = cli.json;
    let world_size = cli.world_size.unwrap_or(cli.gpus);
    if world_size == 0 {
        return Err("--gpus / --world-size must be >= 1".into());
    }
    let variant = MinimaxH3Variant::parse(&cli.variant).map_err(|e| e.to_string())?;
    let keyframe_anchors = parse_keyframes(cli.keyframes.as_deref())?;
    let num_frames = match cli.frames {
        Some(f) => f,
        None => frames_for_duration(cli.duration).map_err(|e| e.to_string())?,
    };
    let turbo = !cli.no_turbo;
    let steps = cli
        .steps
        .unwrap_or(if turbo { H3_TURBO_EVALUATIONS } else { 30 });
    let vram_limit_bytes = cli
        .vram_gib
        .map(|g| (g.max(0.5) * ((1u64 << 30) as f64)) as u64);

    if cli.inspect_plan {
        let lane = parse_inspect_lane(&cli.lane)?;
        let geom = H3SequenceGeometry::build(
            cli.width,
            cli.height,
            num_frames,
            cli.text_tokens,
            keyframe_anchors,
        )
        .map_err(|e| e.to_string())?;
        let model = match variant {
            MinimaxH3Variant::Ref2va => MinimaxH3Model::ref2va(),
            _ => MinimaxH3Model::fl2va(),
        };
        let ulysses =
            H3UlyssesTopology::build(world_size, &geom, &model.config).map_err(|e| e.to_string())?;
        let budget = vram_limit_bytes.unwrap_or(24 * (1u64 << 30));
        let eff_chunk = cli
            .chunk_tokens
            .or_else(|| MinimaxH3Model::recommended_chunk_tokens(Some(budget), geom.total_tokens));
        let plan = model.plan_vmm_streaming_chunked(budget, &geom, lane, eff_chunk);
        let payload = serde_json::json!({
            "model": model.variant_name(),
            "component": model.component_name(),
            "gpus": world_size,
            "head_shards": ulysses.plan.head_counts(),
            "seq_shards": ulysses.plan.seq_counts(),
            "p2p_total_bytes_per_step": ulysses.plan.total_attention_p2p_bytes(2) * model.config.num_layers,
            "steps": steps,
            "turbo": turbo,
            "chunk_tokens": eff_chunk,
            "geometry": geom,
            "video_vae": model.video_vae,
            "audio_vae": model.audio_vae,
            "streaming_plan": plan,
        });
        let json = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        println!("{json}");
        return Ok(());
    }

    let quant_policy = parse_quant_policy(&cli.lane).map_err(|e| e.to_string())?;
    let config = H3BenchConfig {
        variant,
        store_path: cli.store,
        synthetic: cli.synthetic,
        sidecar_path: cli.sidecar,
        device: cli.device,
        gpus: cli.gpus,
        world_size: cli.world_size,
        rank: cli.rank,
        quant_policy,
        width: cli.width,
        height: cli.height,
        num_frames,
        text_tokens: cli.text_tokens,
        keyframe_anchors,
        steps,
        turbo,
        seed: cli.seed,
        vram_limit_bytes,
        chunk_tokens: cli.chunk_tokens,
        use_vmm: !cli.no_vmm,
        use_graphs: !cli.no_graphs,
        load_inputs: cli.load_inputs,
        dump_latent: cli.dump_latent,
    };

    run_gpu(config)
}

#[cfg(feature = "cuda")]
fn run_gpu(config: H3BenchConfig) -> Result<(), String> {
    let report = minimax_h3::runner::run_cuda_benchmark(&config, None).map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{json}");
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_gpu(_config: H3BenchConfig) -> Result<(), String> {
    Err(
        "bench_h3 was compiled without `--features cuda`; rebuild with `cargo build --features cuda -p minimax-h3` or pass `--inspect-plan`"
            .into(),
    )
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
