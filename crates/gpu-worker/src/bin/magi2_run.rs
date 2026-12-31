//! Standalone multi-GPU MAGI-2 CLI runner (`magi2_run`, `cr-805` Phase 2B).
//!
//! Three subcommands:
//! 1. `magi2_run kernel-parity [--device 0] [--sidecar <path>] [--json]`
//!    Runs live GPU numerical parity against pure-Rust CPU references AND CUDA Graph capture vs
//!    eager replay bit-equivalence across all 7 MAGI-2 Phase-1 custom CUDA kernels
//!    (`moe_topk_sigmoid_biased`, `mhc_sinkhorn20_4x4`, `mhc_pre_mix4`, `mhc_post_update4`,
//!    `swiglu7_bf16`, `swiglu7_convrot256_quantize_int8`, `attention_apply_sinks_gate`), plus
//!    any extra backend parity tests registered via [`magi_2::Magi2GpuBackend`].
//! 2. `magi2_run convert --variant <preview-114b|refiner-7b|flagship-482b> --input <dir> \
//!    --output <file.cozytensors> --quant <nvfp4|w4a8|int8|bf16|int4> [--delete-source-shards] \
//!    [--byo-non-commercial <origin>] [--json]`
//!    Enforces `NonCommercialAttestation` for `flagship-482b` and invokes the checkpoint
//!    converter seam ([`magi_2::Magi2CheckpointConverter`]).
//! 3. `magi2_run generate --variant <preview-114b|flagship-482b> --checkpoint <file.cozytensors> ...`
//!    Runs full end-to-end single-GPU or multi-GPU (Ulysses SP + Head-EP) MAGI-2 audio-video
//!    generation: Qwen3.5-27B text encoding (live `qwen-lm` or cached `.safetensors`) -> DiT
//!    denoising (Preview CFG-merged single sweep + optional 5-step 1080p Refiner, or Flagship
//!    16-step shifted Euler) + optional `MagCache` -> `TurboVAED` video decode -> `StableAudioOpen`
//!    / `EAR_VAE` 44.1 kHz stereo audio decode -> `platform::tools::ffmpeg` H.264/AAC `.mp4` +
//!    contact-sheet PNG strip + JSON benchmark report.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand, ValueEnum};
use gpu_worker::plugin_host::native_te_adapter::StrassenNativeTeService;
use magi_2::{
    Magi2ConvertRequest, Magi2GenerateReport, Magi2GenerateRequest, Magi2GpuBackend,
    Magi2KernelParityItem, Magi2KernelParityReport, Magi2QuantFormat, Magi2Variant,
    NonCommercialAttestation, PromptEncodeOptions, RealMagi2Converter, RealMagi2GpuBackend,
    RealMagi2GpuConfig, encode_prompt_or_load_file, run_magi2_convert, run_magi2_generate,
};
use strassen::author::CheckpointWeightStore;
use strassen::{DitAttentionBackend, Engine, SmArch};
use strassen_model::native_llm::mount_cozytensors_llm_into_store;
use strassen_model::{TextEncodeOutput, TextEncodeRequest, TextEncoderService};

#[derive(Debug, Parser)]
#[command(
    name = "magi2_run",
    version,
    about = "Zero-Python native Rust MAGI-2 multi-GPU audio-video runner, converter, and kernel parity suite"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run GPU numerical parity + CUDA Graph replay bit-equivalence across all MAGI-2 kernels.
    KernelParity(KernelParityArgs),
    /// Convert a MAGI-2 checkpoint directory into quantized `cozytensors/2` slab format.
    Convert(ConvertArgs),
    /// Encode a MAGI-2 prompt via live `Qwen3.5-27B` (layer 61, 5120-d) into a reusable `.safetensors` file.
    EncodePrompt(EncodePromptArgs),
    /// Generate a synchronized audio-video `.mp4` clip on 1..8 GPUs.
    Generate(GenerateArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliConvertVariant {
    #[value(name = "preview-114b")]
    Preview114b,
    #[value(name = "refiner-7b")]
    Refiner7b,
    #[value(name = "flagship-482b")]
    Flagship482b,
}

impl From<CliConvertVariant> for Magi2Variant {
    fn from(v: CliConvertVariant) -> Self {
        match v {
            CliConvertVariant::Preview114b => Self::Preview114B,
            CliConvertVariant::Refiner7b => Self::Refiner7B,
            CliConvertVariant::Flagship482b => Self::Flagship482B,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliGenerateVariant {
    #[value(name = "preview-114b")]
    Preview114b,
    #[value(name = "flagship-482b")]
    Flagship482b,
}

impl From<CliGenerateVariant> for Magi2Variant {
    fn from(v: CliGenerateVariant) -> Self {
        match v {
            CliGenerateVariant::Preview114b => Self::Preview114B,
            CliGenerateVariant::Flagship482b => Self::Flagship482B,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliQuant {
    Nvfp4,
    W4a8,
    Int8,
    Bf16,
    Int4,
}

impl From<CliQuant> for Magi2QuantFormat {
    fn from(q: CliQuant) -> Self {
        match q {
            CliQuant::Nvfp4 => Self::Nvfp4,
            CliQuant::W4a8 => Self::W4a8,
            CliQuant::Int8 => Self::Int8,
            CliQuant::Bf16 => Self::Bf16,
            CliQuant::Int4 => Self::Int4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliAttentionBackend {
    #[value(name = "flash-bf16")]
    FlashBf16,
    #[value(name = "sage-int8")]
    SageInt8,
    #[value(name = "sage-fp8")]
    SageFp8,
}

impl From<CliAttentionBackend> for DitAttentionBackend {
    fn from(b: CliAttentionBackend) -> Self {
        match b {
            CliAttentionBackend::FlashBf16 => Self::FlashBf16Lse,
            CliAttentionBackend::SageInt8 => Self::SageInt8Dense,
            CliAttentionBackend::SageFp8 => Self::SageFp8Dense,
        }
    }
}

#[derive(Debug, Args)]
struct KernelParityArgs {
    /// CUDA device ordinal (default `0`).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Path to precompiled per-SM kernel sidecar (`./libstrassen_kernels_sm{arch}.so`).
    /// Auto-discovered when omitted.
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Emit machine-readable JSON parity report.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct ConvertArgs {
    /// Model variant to convert (`preview-114b`, `refiner-7b`, or `flagship-482b`).
    #[arg(long, value_enum)]
    variant: CliConvertVariant,

    /// Source HuggingFace safetensors directory.
    #[arg(long, value_name = "DIR")]
    input: PathBuf,

    /// Destination `cozytensors/2` checkpoint file path.
    #[arg(long, value_name = "FILE")]
    output: PathBuf,

    /// Target quantization lane (`nvfp4`, `w4a8`, `int8`, `bf16`, `int4`).
    #[arg(long, value_enum)]
    quant: CliQuant,

    /// Format of every matrix that isn't an expert (default: as `--quant`).
    #[arg(long, value_enum)]
    rest: Option<CliQuant>,

    /// Delete each source safetensors shard immediately after its slabs are flushed (saves disk).
    #[arg(long)]
    delete_source_shards: bool,

    /// Required explicit BYO non-commercial local-weights attestation origin for `flagship-482b`.
    #[arg(long, value_name = "ORIGIN")]
    byo_non_commercial: Option<String>,

    /// Emit machine-readable JSON conversion report.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct EncodePromptArgs {
    /// Live `Qwen3.5-27B` `cozytensors/2` checkpoint folder path.
    #[arg(long, value_name = "PATH")]
    text_encoder: PathBuf,

    /// Text prompt describing the generated video + synchronized audio.
    #[arg(long)]
    prompt: String,

    /// Optional negative prompt override when `--include-uncond` is set.
    #[arg(long)]
    negative_prompt: Option<String>,

    /// Also encode the unconditional/negative prompt (required for CFG Preview 114B / Refiner 7B).
    #[arg(long)]
    include_uncond: bool,

    /// Encode raw prompt text without Flagship's Chinese ChatML header (`preview-114b` / `refiner-7b`).
    #[arg(long)]
    raw_prompt: bool,

    /// Destination `.safetensors` path.
    #[arg(long, value_name = "FILE")]
    output: PathBuf,

    /// Optional per-GPU VRAM ceiling in GiB.
    #[arg(long, value_name = "GIB")]
    vram_cap_gib: Option<f64>,

    /// Optional explicit per-SM kernel sidecar path.
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct GenerateArgs {
    /// Base model variant (`preview-114b` Apache-2.0 or `flagship-482b` BYO non-commercial).
    #[arg(long, value_enum)]
    variant: CliGenerateVariant,

    /// Base DiT `cozytensors/2` checkpoint file or folder.
    #[arg(long, value_name = "PATH")]
    checkpoint: PathBuf,

    /// Optional Stage-2 1080p Refiner `cozytensors/2` checkpoint (`preview-114b` only).
    #[arg(long, value_name = "PATH")]
    refiner: Option<PathBuf>,

    /// Video decoder checkpoint (`MAGI-2-TurboVAED` or `TurboV3-Wan22-TinyShallow_7_7`).
    #[arg(long, value_name = "PATH")]
    video_vae: Option<PathBuf>,

    /// Audio decoder checkpoint (`stable-audio-open-1.0` for Preview or `EAR_VAE` for Flagship).
    #[arg(long, value_name = "PATH")]
    audio_vae: Option<PathBuf>,

    /// Optional `audio_latent_stats.safetensors` path (for Flagship `EAR_VAE`).
    #[arg(long, value_name = "PATH")]
    audio_stats: Option<PathBuf>,

    /// Live `Qwen3.5-27B` `cozytensors/2` checkpoint path (mutually exclusive with `--prompt-embeds`).
    #[arg(long, value_name = "PATH")]
    text_encoder: Option<PathBuf>,

    /// Precomputed `.safetensors` prompt embeddings path (reuses exact embeddings in ~50 ms).
    #[arg(long, value_name = "PATH")]
    prompt_embeds: Option<PathBuf>,

    /// Optional destination `.safetensors` path to save encoded prompt embeddings for reuse.
    #[arg(long, value_name = "PATH")]
    save_prompt_embeds: Option<PathBuf>,

    /// Text prompt describing the generated video + synchronized audio.
    #[arg(long)]
    prompt: String,

    /// Optional negative prompt override for CFG variants (`preview-114b` / `refiner-7b`).
    #[arg(long)]
    negative_prompt: Option<String>,

    /// Destination `.mp4` output path.
    #[arg(long, value_name = "FILE")]
    output: PathBuf,

    /// Optional standalone 16-bit 44.1 kHz stereo `.wav` output path.
    #[arg(long, value_name = "FILE")]
    wav_output: Option<PathBuf>,

    /// Optional PNG keyframe contact-sheet strip path for visual inspection.
    #[arg(long, value_name = "FILE")]
    contact_sheet: Option<PathBuf>,

    /// Optional path to write the machine-readable JSON benchmark report.
    #[arg(long, value_name = "FILE")]
    json_report: Option<PathBuf>,

    /// Number of GPUs (`1`, `2`, `4`, `8`, or any `P >= 1`) for Ulysses SP + Head-EP.
    #[arg(long, default_value_t = 1)]
    gpus: usize,

    /// Optional per-GPU VRAM ceiling in GiB (e.g. `6` for 6 GiB consumer qualification).
    #[arg(long, value_name = "GIB")]
    vram_cap_gib: Option<f64>,

    /// Limit in GiB for weights held in RAM; 0 streams what doesn't fit on the card from disk.
    #[arg(long, value_name = "GIB")]
    host_gib: Option<f64>,

    /// Override denoising step count (defaults: 100 Preview, 16 Flagship).
    #[arg(long)]
    steps: Option<usize>,

    /// Override Stage-2 Refiner denoising step count (default: 5).
    #[arg(long)]
    refiner_steps: Option<usize>,

    /// Base generation height in pixels (multiple of 16; default `512`).
    #[arg(long, default_value_t = 512)]
    height: usize,

    /// Base generation width in pixels (multiple of 16; default `896`).
    #[arg(long, default_value_t = 896)]
    width: usize,

    /// Stage-2 Refiner output height in pixels (multiple of 16; default `1088` when `--refiner` is set).
    #[arg(long)]
    refiner_height: Option<usize>,

    /// Stage-2 Refiner output width in pixels (multiple of 16; default `1920` when `--refiner` is set).
    #[arg(long)]
    refiner_width: Option<usize>,

    /// Clip duration in seconds. The Preview makes 10 seconds only.
    #[arg(long, default_value_t = 10.0)]
    seconds: f64,

    /// Base frame rate in fps (`12.5` or `25.0`; default `12.5`).
    #[arg(long, default_value_t = 12.5)]
    fps: f64,

    /// Start noise from a `.safetensors` file (`video_noise`, `audio_noise`, `refiner_noise`)
    /// instead of the seed.
    #[arg(long, value_name = "PATH")]
    noise: Option<PathBuf>,

    /// Folder for start noise, text features, both branches' velocities at the first step, the
    /// latents at four more and the last ones.
    #[arg(long, value_name = "DIR")]
    capture: Option<PathBuf>,

    /// File that gets the latents after every step; if it's there, the film goes on from it.
    #[arg(long, value_name = "FILE")]
    resume: Option<PathBuf>,

    /// Deterministic PRNG seed (default `42`).
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Enable conservative Layer-1 residual-delta `MagCache` step caching (disabled by default).
    #[arg(long)]
    magcache: bool,

    /// Attention kernel backend (`flash-bf16` default, `sage-int8`, or `sage-fp8`).
    #[arg(long, value_enum, default_value_t = CliAttentionBackend::FlashBf16)]
    attention_backend: CliAttentionBackend,

    /// Optional explicit per-SM kernel sidecar path (`./libstrassen_kernels_sm{arch}.so`).
    #[arg(long, value_name = "PATH")]
    sidecar: Option<PathBuf>,

    /// Required explicit BYO non-commercial local-weights attestation origin for `flagship-482b`.
    #[arg(long, value_name = "ORIGIN")]
    byo_non_commercial: Option<String>,
}

/// Thin adapter presenting `gpu_worker`'s native `qwen-lm` [`StrassenNativeTeService`] as a
/// [`strassen_model::TextEncoderService`] for `magi_2::encode_prompt_or_load_file`.
struct LiveQwen35TeAdapter(StrassenNativeTeService);

impl TextEncoderService for LiveQwen35TeAdapter {
    fn encode(&self, req: &TextEncodeRequest) -> strassen_model::Result<TextEncodeOutput> {
        let (out, _) = self.0.encode_with_tags(req)?;
        Ok(out)
    }

    fn encode_with_tags(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        self.0.encode_with_tags(req)
    }

    fn supports_layer_extraction(&self) -> bool {
        true
    }
}

fn open_live_qwen35_text_encoder(
    path: &Path,
    engine: Arc<Engine>,
    vram_cap_bytes: Option<u64>,
) -> Result<LiveQwen35TeAdapter, String> {
    gpu_worker::ensure_builtin_llm_architectures_registered();
    let ck = Arc::new(
        tensorfs::store::Checkpoint::folder(path, None)
            .map_err(|e| format!("open Qwen3.5-27B checkpoint {}: {e}", path.display()))?,
    );
    let store = Arc::new(CheckpointWeightStore::new());
    let mounted = mount_cozytensors_llm_into_store(&store, "text_encoder", &ck, None, true)
        .map_err(|e| format!("mount Qwen3.5-27B checkpoint {}: {e}", path.display()))?;
    let svc = StrassenNativeTeService::from_mounted(
        Arc::clone(&engine),
        store,
        mounted,
        vram_cap_bytes,
        engine.is_cuda(),
    )
    .map_err(|e| format!("init Qwen3.5-27B StrassenNativeTeService: {e}"))?;
    Ok(LiveQwen35TeAdapter(svc))
}

fn build_engine(
    device: i32,
    vram_cap_bytes: Option<u64>,
    sidecar: Option<&Path>,
) -> Result<Arc<Engine>, String> {
    #[cfg(feature = "cuda")]
    {
        let mut cfg = strassen::EngineConfig::new()
            .with_device(device)
            .with_optional_vram_budget_bytes(vram_cap_bytes);
        if let Some(sc) = sidecar {
            cfg = cfg.with_sidecar_path(sc);
        }
        Engine::cuda(cfg).map_err(|e| format!("init CUDA Engine on device {device}: {e}"))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (device, sidecar);
        Ok(match vram_cap_bytes {
            Some(cap) => Engine::cpu_with_vram_budget(SmArch::Sm89, cap),
            None => Engine::cpu(SmArch::Sm89),
        })
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Command::KernelParity(args) => cmd_kernel_parity(&args),
        Command::Convert(args) => cmd_convert(&args),
        Command::EncodePrompt(args) => cmd_encode_prompt(&args),
        Command::Generate(args) => cmd_generate(&args),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_convert(args: &ConvertArgs) -> Result<(), String> {
    let attestation = args
        .byo_non_commercial
        .as_deref()
        .map(NonCommercialAttestation::byo_non_commercial);
    let req = Magi2ConvertRequest {
        variant: args.variant.into(),
        input_dir: args.input.clone(),
        output_path: args.output.clone(),
        quant: args.quant.into(),
        rest: args.rest.unwrap_or(args.quant).into(),
        delete_source_shards: args.delete_source_shards,
        attestation,
    };
    let converter = RealMagi2Converter;
    let report = run_magi2_convert(&req, &converter).map_err(|e| e.to_string())?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "converted {:?} ({}) -> {} ({} tensors, {} routed slabs, {:.2} GiB, {:.1} ms)",
            report.variant,
            report.quant,
            report.output_path.display(),
            report.total_tensors,
            report.routed_slabs,
            report.output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            report.elapsed_ms,
        );
    }
    Ok(())
}

fn cmd_encode_prompt(args: &EncodePromptArgs) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let vram_cap_bytes = args
        .vram_cap_gib
        .filter(|&g| g.is_finite() && g > 0.0)
        .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64);
    let engine = build_engine(0, vram_cap_bytes, args.sidecar.as_deref())?;
    let live_te = open_live_qwen35_text_encoder(&args.text_encoder, engine, vram_cap_bytes)?;
    let embeds = encode_prompt_or_load_file(
        &args.prompt,
        args.negative_prompt.as_deref(),
        &[],
        &PromptEncodeOptions {
            prompt_embeds_path: None,
            save_prompt_embeds_path: Some(&args.output),
            text_encoder: Some(&live_te),
            tokenizer: None,
            include_uncond: args.include_uncond,
            raw_prompt: args.raw_prompt,
        },
    )
    .map_err(|e| e.to_string())?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let pos_rms = (embeds.prompt_embeds.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
        / embeds.prompt_embeds.len().max(1) as f64)
        .sqrt();
    println!(
        "encoded prompt -> {} (pos=[{}, {}] rms={:.4}, uncond_seq={}, {:.1} ms)",
        args.output.display(),
        embeds.seq_len,
        embeds.hidden_dim,
        pos_rms,
        embeds.null_seq_len,
        ms,
    );
    Ok(())
}

fn cmd_generate(args: &GenerateArgs) -> Result<(), String> {
    if args.gpus == 0 {
        return Err("--gpus must be >= 1".to_owned());
    }
    if args.text_encoder.is_some() && args.prompt_embeds.is_some() {
        return Err("pass either --text-encoder OR --prompt-embeds, not both".to_owned());
    }

    #[cfg(feature = "cuda")]
    {
        let driver = strassen::internal::cuda_ffi::CudaDriver::load().map_err(|e| e.to_string())?;
        let visible = driver.device_count().map_err(|e| e.to_string())? as usize;
        if args.gpus > visible {
            return Err(format!(
                "requested --gpus {}, but CUDA reports only {visible} visible GPU(s)",
                args.gpus
            ));
        }
        if args.gpus > 1 {
            // Verify NCCL dynamic library is loadable up front for multi-GPU Ulysses + Head-EP.
            let _nccl = strassen::internal::nccl_ffi::NcclLib::load()
                .map_err(|e| format!("multi-GPU --gpus {} requires libnccl.so.2: {e}", args.gpus))?;
        }
    }

    let vram_cap_bytes = args
        .vram_cap_gib
        .filter(|&g| g.is_finite() && g > 0.0)
        .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64);
    let engine = build_engine(0, vram_cap_bytes, args.sidecar.as_deref())?;

    // If live Qwen3.5-27B text encoding is requested, run it FIRST and drop the text-encoder
    // service immediately so all ~17 GiB of Qwen3.5 VRAM is freed before loading the 114B/482B DiT.
    let mut temp_embeds_cleanup: Option<PathBuf> = None;
    let effective_prompt_embeds = if let Some(te_path) = args.text_encoder.as_deref() {
        let variant: Magi2Variant = args.variant.into();
        let include_uncond = matches!(variant, Magi2Variant::Preview114B);
        let raw_prompt = matches!(variant, Magi2Variant::Preview114B | Magi2Variant::Refiner7B);
        let save_path = match args.save_prompt_embeds.clone() {
            Some(p) => p,
            None => {
                let p = std::env::temp_dir().join(format!(
                    "magi2_prompt_embeds_{}.safetensors",
                    std::process::id()
                ));
                temp_embeds_cleanup = Some(p.clone());
                p
            }
        };
        let live_te = open_live_qwen35_text_encoder(te_path, Arc::clone(&engine), vram_cap_bytes)?;
        let _ = encode_prompt_or_load_file(
            &args.prompt,
            args.negative_prompt.as_deref(),
            &[],
            &PromptEncodeOptions {
                prompt_embeds_path: None,
                save_prompt_embeds_path: Some(&save_path),
                text_encoder: Some(&live_te),
                tokenizer: None,
                include_uncond,
                raw_prompt,
            },
        )
        .map_err(|e| e.to_string())?;
        drop(live_te);
        Some(save_path)
    } else {
        args.prompt_embeds.clone()
    };

    let attestation = args
        .byo_non_commercial
        .as_deref()
        .map(NonCommercialAttestation::byo_non_commercial);

    let default_contact_sheet = args.contact_sheet.clone().or_else(|| {
        let stem = args
            .output
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("magi2_out");
        Some(args.output.with_file_name(format!("{stem}_keyframes.png")))
    });

    let req = Magi2GenerateRequest {
        variant: args.variant.into(),
        checkpoint: args.checkpoint.clone(),
        refiner_checkpoint: args.refiner.clone(),
        video_vae_path: args.video_vae.clone(),
        audio_vae_path: args.audio_vae.clone(),
        audio_stats_path: args.audio_stats.clone(),
        text_encoder_path: None,
        prompt_embeds_path: effective_prompt_embeds,
        save_prompt_embeds_path: if args.text_encoder.is_some() {
            None
        } else {
            args.save_prompt_embeds.clone()
        },
        prompt: args.prompt.clone(),
        negative_prompt: args.negative_prompt.clone(),
        output_mp4: args.output.clone(),
        wav_output: args.wav_output.clone(),
        contact_sheet_png: default_contact_sheet,
        gpus: args.gpus,
        vram_cap_gib: args.vram_cap_gib,
        steps: args.steps,
        refiner_steps: args.refiner_steps,
        height: args.height,
        width: args.width,
        refiner_height: args.refiner_height,
        refiner_width: args.refiner_width,
        seconds: args.seconds,
        fps: args.fps,
        seed: args.seed,
        noise_path: args.noise.clone(),
        capture_dir: args.capture.clone(),
        resume_path: args.resume.clone(),
        magcache: args.magcache,
        attestation: attestation.clone(),
    };

    let mut backend = RealMagi2GpuBackend::new(RealMagi2GpuConfig {
        sidecar_path: args.sidecar.clone(),
        attention_backend: args.attention_backend.into(),
        attestation,
        rank0_engine: Some(Arc::clone(&engine)),
        host_pinned_budget_bytes: args.host_gib.map(|g| (g * (1u64 << 30) as f64) as u64),
        states_dir: None,
    });
    let res = run_magi2_generate(&req, &mut backend, None, engine).map_err(|e| e.to_string());
    if let Some(tmp) = temp_embeds_cleanup {
        let _ = fs::remove_file(tmp);
    }
    let report = res?;

    if let Some(ref json_path) = args.json_report {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(json_path, body).map_err(|e| e.to_string())?;
    }
    print_generate_summary(&report);
    Ok(())
}

fn print_generate_summary(r: &Magi2GenerateReport) {
    println!(
        "MAGI-2 {:?} ({}) | {}x{} @ {:.2} fps ({} frames, {} audio samples @ {} Hz) | gpus={}",
        r.variant,
        r.backend_name,
        r.width,
        r.height,
        r.output_fps,
        r.output_frames,
        r.audio_samples,
        r.sample_rate,
        r.gpus,
    );
    println!(
        "  timings: prompt={:.1}ms base_denoise={:.1}ms ({:.1}ms/step x{}) refiner={:.1}ms (x{}) vvae={:.1}ms avae={:.1}ms mux={:.1}ms total={:.1}ms",
        r.prompt_encode_ms,
        r.base_denoise_ms,
        r.base_per_step_ms,
        r.base_steps,
        r.refiner_denoise_ms,
        r.refiner_steps,
        r.video_vae_ms,
        r.audio_vae_ms,
        r.mux_ms,
        r.total_ms,
    );
    println!(
        "  topology: ulysses_seq={:?} ulysses_heads={:?} moe_head_ep={:?} peak_vram={:.2} GiB ({:.1} MiB) magcache_skips={}",
        r.ulysses_seq_counts,
        r.ulysses_head_counts,
        r.moe_head_ep_counts,
        r.peak_vram_mib / 1024.0,
        r.peak_vram_mib,
        r.magcache_skips,
    );
    if let Some(ref m) = r.dit_metrics {
        let gib = 1024.0 * 1024.0 * 1024.0;
        println!(
            "  dit_gpu: step={:.1}ms attn={:.1}ms moe={:.1}ms comm={:.1}ms | disk={:.2} GiB ({:.1} ms a step waited) | pcie_h2d={:.2} GiB ({:.2} GB/s) | peak_vram={:.2} GiB | slabs[vram={}, ram={}, disk_streamed={}]",
            m.step_ms,
            m.attn_ms,
            m.moe_ms,
            m.comm_ms,
            m.disk_read_bytes as f64 / gib,
            r.disk_wait_ms_per_step,
            m.h2d_bytes as f64 / gib,
            r.h2d_pcie_gbps,
            m.peak_vram_bytes as f64 / gib,
            m.vram_resident_slabs,
            m.ram_resident_slabs,
            m.disk_streamed_slabs,
        );
    }
    println!("  output: {}", r.output_mp4.display());
    if let Some(ref sheet) = r.contact_sheet_png {
        println!("  contact_sheet: {}", sheet.display());
    }
}

fn cmd_kernel_parity(args: &KernelParityArgs) -> Result<(), String> {
    let backend = RealMagi2GpuBackend::new(RealMagi2GpuConfig {
        sidecar_path: args.sidecar.clone(),
        ..RealMagi2GpuConfig::default()
    });
    let mut report = run_kernel_parity_suite(args.device, args.sidecar.as_deref())?;
    let extra = backend
        .run_extra_kernel_parity(args.device)
        .map_err(|e| e.to_string())?;
    for item in extra {
        if !item.passed || !item.graph_replay_bit_exact {
            report.all_passed = false;
        }
        report.items.push(item);
    }

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "MAGI-2 Kernel Parity (device={}, sm={}, cuda={}): {}",
            report.device,
            report.sm_arch,
            report.cuda_enabled,
            if report.all_passed { "PASS" } else { "FAIL" }
        );
        for item in &report.items {
            println!(
                "  [{:<4}] {:<36} max_abs={:.3e} (tol={:.1e}) graph_exact={} | {}",
                if item.passed && item.graph_replay_bit_exact {
                    "PASS"
                } else {
                    "FAIL"
                },
                item.kernel,
                item.max_abs_diff,
                item.tolerance,
                item.graph_replay_bit_exact,
                item.detail,
            );
        }
    }

    if !report.cuda_enabled {
        return Err("kernel-parity GPU verification requires building cozy-runtime with `--features cuda`".to_owned());
    }
    if !report.all_passed {
        return Err("one or more MAGI-2 kernel parity or CUDA Graph replay checks failed".to_owned());
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_kernel_parity_suite(
    device: i32,
    _sidecar: Option<&Path>,
) -> Result<Magi2KernelParityReport, String> {
    use strassen::exec::dit_moe_kernels::{
        attention_apply_sinks_gate_bf16, f32_to_bf16_rn, mhc_post_update4_bf16,
        mhc_pre_mix4_bf16, mhc_sinkhorn20_4x4_f32, moe_topk_sigmoid_biased_f32, swiglu7_bf16,
        swiglu7_convrot256_quantize_int8_bf16,
    };

    let mut items = Vec::new();
    let r = moe_topk_sigmoid_biased_f32(&[0.2_f32; 4 * 8], Some(&[0.01_f32; 8]), 4, 8, 2, 4.9)
        .map_err(|e| e.to_string())?;
    items.push(Magi2KernelParityItem {
        kernel: "moe_topk_sigmoid_biased (cpu-ref)".into(),
        passed: r.topk_indices.len() == 8 && r.topk_weights.iter().all(|v| v.is_finite()),
        max_abs_diff: 0.0,
        tolerance: 0.0,
        graph_replay_bit_exact: false,
        detail: "CPU reference self-check only (--features cuda disabled)".into(),
    });
    let sk = mhc_sinkhorn20_4x4_f32(&[0.1_f32; 4 * 16], 4).map_err(|e| e.to_string())?;
    items.push(Magi2KernelParityItem {
        kernel: "mhc_sinkhorn20_4x4 (cpu-ref)".into(),
        passed: sk.len() == 64 && sk.iter().all(|v| v.is_finite()),
        max_abs_diff: 0.0,
        tolerance: 0.0,
        graph_replay_bit_exact: false,
        detail: "CPU reference self-check only (--features cuda disabled)".into(),
    });
    let pre = mhc_pre_mix4_bf16(&vec![f32_to_bf16_rn(0.5); 4 * 4 * 16], &[0.25; 16], 4, 16)
        .map_err(|e| e.to_string())?;
    items.push(Magi2KernelParityItem {
        kernel: "mhc_pre_mix4 (cpu-ref)".into(),
        passed: pre.len() == 64,
        max_abs_diff: 0.0,
        tolerance: 0.0,
        graph_replay_bit_exact: false,
        detail: "CPU reference self-check only".into(),
    });
    let post = mhc_post_update4_bf16(
        &vec![f32_to_bf16_rn(0.5); 4 * 4 * 16],
        &vec![f32_to_bf16_rn(0.1); 4 * 16],
        &sk,
        &[0.5; 16],
        4,
        16,
    )
    .map_err(|e| e.to_string())?;
    items.push(Magi2KernelParityItem {
        kernel: "mhc_post_update4 (cpu-ref)".into(),
        passed: post.len() == 256,
        max_abs_diff: 0.0,
        tolerance: 0.0,
        graph_replay_bit_exact: false,
        detail: "CPU reference self-check only".into(),
    });
    let sw = swiglu7_bf16(&vec![f32_to_bf16_rn(0.5); 4 * 512], None, 4, 256, true)
        .map_err(|e| e.to_string())?;
    items.push(Magi2KernelParityItem {
        kernel: "swiglu7_bf16 (cpu-ref)".into(),
        passed: sw.len() == 4 * 256,
        max_abs_diff: 0.0,
        tolerance: 0.0,
        graph_replay_bit_exact: false,
        detail: "CPU reference self-check only".into(),
    });
    let q = swiglu7_convrot256_quantize_int8_bf16(
        &vec![f32_to_bf16_rn(0.5); 4 * 512],
        None,
        4,
        256,
        true,
    )
    .map_err(|e| e.to_string())?;
    items.push(Magi2KernelParityItem {
        kernel: "swiglu7_convrot256_quantize_int8 (cpu-ref)".into(),
        passed: q.q.len() == 4 * 256 && q.scales.len() == 4,
        max_abs_diff: 0.0,
        tolerance: 0.0,
        graph_replay_bit_exact: false,
        detail: "CPU reference self-check only".into(),
    });
    let mut ao = vec![f32_to_bf16_rn(0.5); 4 * 4 * 16];
    attention_apply_sinks_gate_bf16(
        &mut ao,
        Some(&[2.0; 16]),
        Some(&[0.5; 4]),
        Some(&[0.2; 16]),
        true,
        false,
        1,
        4,
        4,
        16,
        64,
    )
    .map_err(|e| e.to_string())?;
    items.push(Magi2KernelParityItem {
        kernel: "attention_apply_sinks_gate (cpu-ref)".into(),
        passed: ao.len() == 256,
        max_abs_diff: 0.0,
        tolerance: 0.0,
        graph_replay_bit_exact: false,
        detail: "CPU reference self-check only".into(),
    });

    Ok(Magi2KernelParityReport {
        device,
        sm_arch: "cpu".into(),
        cuda_enabled: false,
        all_passed: false,
        items,
    })
}

#[cfg(feature = "cuda")]
fn run_kernel_parity_suite(
    device: i32,
    explicit_sidecar: Option<&Path>,
) -> Result<Magi2KernelParityReport, String> {
    use strassen::exec::dit_moe_kernels::{
        attention_apply_sinks_gate_bf16, mhc_post_update4_bf16, mhc_pre_mix4_bf16,
        mhc_sinkhorn20_4x4_f32, moe_topk_sigmoid_biased_f32, swiglu7_bf16,
        swiglu7_convrot256_quantize_int8_bf16,
    };
    use strassen::internal::cuda_ffi::{CudaBlockGraphRuntime, StrassenKernelOps};

    let sidecar_path = resolve_sidecar_path(device, explicit_sidecar)?;
    let kernels = StrassenKernelOps::load(&sidecar_path).map_err(|e| e.to_string())?;
    let mut rt = CudaBlockGraphRuntime::new_on_device(device, 8).map_err(|e| e.to_string())?;
    rt.make_current().map_err(|e| e.to_string())?;
    let sm = rt.sm_code().map_err(|e| e.to_string())?;
    let stream = rt.compute_stream_handle();

    let mut rng = ParityRng(0xC024_8050_2B00_0001);
    let mut items = Vec::with_capacity(7);

    // 1. moe_topk_sigmoid_biased (num_tokens=64, num_experts=256, top_k=8, route_scale=5.16)
    {
        let (nt, ne, tk, rscale) = (64usize, 256usize, 8usize, 5.16_f32);
        let logits = rng.f32_vec(nt * ne, 2.5);
        let bias = rng.f32_vec(ne, 0.25);
        let cpu = moe_topk_sigmoid_biased_f32(&logits, Some(&bias), nt, ne, tk, rscale)
            .map_err(|e| e.to_string())?;

        let d_logits = rt.alloc_buf(logits.len() * 4).map_err(|e| e.to_string())?;
        let d_bias = rt.alloc_buf(bias.len() * 4).map_err(|e| e.to_string())?;
        let d_idx = rt.alloc_buf(nt * tk * 4).map_err(|e| e.to_string())?;
        let d_wt = rt.alloc_buf(nt * tk * 4).map_err(|e| e.to_string())?;
        let d_cnt = rt.alloc_buf(ne * 4).map_err(|e| e.to_string())?;
        let zero_cnt = vec![0u8; ne * 4];
        d_logits.upload_sync(&f32_to_le_bytes(&logits), stream).map_err(|e| e.to_string())?;
        d_bias.upload_sync(&f32_to_le_bytes(&bias), stream).map_err(|e| e.to_string())?;
        d_cnt.upload_sync(&zero_cnt, stream).map_err(|e| e.to_string())?;

        kernels
            .moe_topk_sigmoid_biased(
                d_logits.ptr(),
                Some(d_bias.ptr()),
                d_idx.ptr(),
                d_wt.ptr(),
                Some(d_cnt.ptr()),
                nt as i32,
                ne as i32,
                tk as i32,
                rscale,
                stream,
            )
            .map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;

        let mut eager_idx_b = vec![0u8; nt * tk * 4];
        let mut eager_wt_b = vec![0u8; nt * tk * 4];
        let mut eager_cnt_b = vec![0u8; ne * 4];
        d_idx.download_sync(&mut eager_idx_b, stream).map_err(|e| e.to_string())?;
        d_wt.download_sync(&mut eager_wt_b, stream).map_err(|e| e.to_string())?;
        d_cnt.download_sync(&mut eager_cnt_b, stream).map_err(|e| e.to_string())?;

        // Capture & replay via CUDA Graph
        rt.capture_block_graph(0, |r| {
            kernels.moe_topk_sigmoid_biased(
                d_logits.ptr(),
                Some(d_bias.ptr()),
                d_idx.ptr(),
                d_wt.ptr(),
                Some(d_cnt.ptr()),
                nt as i32,
                ne as i32,
                tk as i32,
                rscale,
                r.compute_stream_handle(),
            )
        })
        .map_err(|e| e.to_string())?;
        d_cnt.upload_sync(&zero_cnt, stream).map_err(|e| e.to_string())?;
        rt.launch_block_graph(0).map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;

        let mut graph_idx_b = vec![0u8; nt * tk * 4];
        let mut graph_wt_b = vec![0u8; nt * tk * 4];
        let mut graph_cnt_b = vec![0u8; ne * 4];
        d_idx.download_sync(&mut graph_idx_b, stream).map_err(|e| e.to_string())?;
        d_wt.download_sync(&mut graph_wt_b, stream).map_err(|e| e.to_string())?;
        d_cnt.download_sync(&mut graph_cnt_b, stream).map_err(|e| e.to_string())?;

        let gpu_idx = le_bytes_to_i32(&eager_idx_b);
        let gpu_wt = le_bytes_to_f32(&eager_wt_b);
        let gpu_cnt = le_bytes_to_i32(&eager_cnt_b);
        let idx_exact = gpu_idx == cpu.topk_indices && gpu_cnt == cpu.expert_counts;
        let max_wt_diff = max_abs_diff_f32(&gpu_wt, &cpu.topk_weights);
        let graph_exact =
            eager_idx_b == graph_idx_b && eager_wt_b == graph_wt_b && eager_cnt_b == graph_cnt_b;
        let tol = 1e-5;
        items.push(Magi2KernelParityItem {
            kernel: "moe_topk_sigmoid_biased".into(),
            passed: idx_exact && max_wt_diff <= tol,
            max_abs_diff: max_wt_diff,
            tolerance: tol,
            graph_replay_bit_exact: graph_exact,
            detail: format!("nt={nt} E={ne} K={tk} idx_and_counts_exact={idx_exact}"),
        });
    }

    // 2. mhc_sinkhorn20_4x4 (num_tokens=128)
    let sinkhorn_out_cpu = {
        let nt = 128usize;
        let logits = rng.f32_vec(nt * 16, 2.0);
        let cpu = mhc_sinkhorn20_4x4_f32(&logits, nt).map_err(|e| e.to_string())?;
        let d_in = rt.alloc_buf(logits.len() * 4).map_err(|e| e.to_string())?;
        let d_out = rt.alloc_buf(logits.len() * 4).map_err(|e| e.to_string())?;
        d_in.upload_sync(&f32_to_le_bytes(&logits), stream).map_err(|e| e.to_string())?;

        kernels
            .mhc_sinkhorn20_4x4(d_in.ptr(), d_out.ptr(), nt as i64, false, stream)
            .map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut eager_b = vec![0u8; logits.len() * 4];
        d_out.download_sync(&mut eager_b, stream).map_err(|e| e.to_string())?;

        rt.capture_block_graph(1, |r| {
            kernels.mhc_sinkhorn20_4x4(
                d_in.ptr(),
                d_out.ptr(),
                nt as i64,
                false,
                r.compute_stream_handle(),
            )
        })
        .map_err(|e| e.to_string())?;
        rt.launch_block_graph(1).map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut graph_b = vec![0u8; logits.len() * 4];
        d_out.download_sync(&mut graph_b, stream).map_err(|e| e.to_string())?;

        let gpu = le_bytes_to_f32(&eager_b);
        let max_diff = max_abs_diff_f32(&gpu, &cpu);
        let tol = 1e-5;
        items.push(Magi2KernelParityItem {
            kernel: "mhc_sinkhorn20_4x4".into(),
            passed: max_diff <= tol,
            max_abs_diff: max_diff,
            tolerance: tol,
            graph_replay_bit_exact: eager_b == graph_b,
            detail: format!("nt={nt} 20-iter doubly-stochastic 4x4"),
        });
        cpu
    };

    // 3. mhc_pre_mix4 (nt=128, C=512)
    {
        let (nt, c) = (128usize, 512usize);
        let x_bf16 = rng.bf16_vec(nt * 4 * c, 1.5);
        let h_pre = rng.f32_vec(nt * 4, 0.5);
        let cpu = mhc_pre_mix4_bf16(&x_bf16, &h_pre, nt, c).map_err(|e| e.to_string())?;

        let d_x = rt.alloc_buf(x_bf16.len() * 2).map_err(|e| e.to_string())?;
        let d_hp = rt.alloc_buf(h_pre.len() * 4).map_err(|e| e.to_string())?;
        let d_out = rt.alloc_buf(nt * c * 2).map_err(|e| e.to_string())?;
        d_x.upload_sync(&u16_to_le_bytes(&x_bf16), stream).map_err(|e| e.to_string())?;
        d_hp.upload_sync(&f32_to_le_bytes(&h_pre), stream).map_err(|e| e.to_string())?;

        kernels
            .mhc_pre_mix4(d_x.ptr(), d_hp.ptr(), d_out.ptr(), nt as i64, c as i32, stream)
            .map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut eager_b = vec![0u8; nt * c * 2];
        d_out.download_sync(&mut eager_b, stream).map_err(|e| e.to_string())?;

        rt.capture_block_graph(2, |r| {
            kernels.mhc_pre_mix4(
                d_x.ptr(),
                d_hp.ptr(),
                d_out.ptr(),
                nt as i64,
                c as i32,
                r.compute_stream_handle(),
            )
        })
        .map_err(|e| e.to_string())?;
        rt.launch_block_graph(2).map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut graph_b = vec![0u8; nt * c * 2];
        d_out.download_sync(&mut graph_b, stream).map_err(|e| e.to_string())?;

        let max_diff = max_abs_diff_bf16(&le_bytes_to_u16(&eager_b), &cpu);
        let tol = 1e-2;
        items.push(Magi2KernelParityItem {
            kernel: "mhc_pre_mix4".into(),
            passed: max_diff <= tol,
            max_abs_diff: max_diff,
            tolerance: tol,
            graph_replay_bit_exact: eager_b == graph_b,
            detail: format!("nt={nt} C={c} BF16 4-stream pre-mix"),
        });
    }

    // 4. mhc_post_update4 (nt=128, C=512)
    {
        let (nt, c) = (128usize, 512usize);
        let x_bf16 = rng.bf16_vec(nt * 4 * c, 1.5);
        let br_bf16 = rng.bf16_vec(nt * c, 1.0);
        let h_post = rng.f32_vec(nt * 4, 0.5);
        let cpu = mhc_post_update4_bf16(&x_bf16, &br_bf16, &sinkhorn_out_cpu, &h_post, nt, c)
            .map_err(|e| e.to_string())?;

        let d_x = rt.alloc_buf(x_bf16.len() * 2).map_err(|e| e.to_string())?;
        let d_br = rt.alloc_buf(br_bf16.len() * 2).map_err(|e| e.to_string())?;
        let d_hres = rt.alloc_buf(sinkhorn_out_cpu.len() * 4).map_err(|e| e.to_string())?;
        let d_hp = rt.alloc_buf(h_post.len() * 4).map_err(|e| e.to_string())?;
        let d_out = rt.alloc_buf(x_bf16.len() * 2).map_err(|e| e.to_string())?;
        d_x.upload_sync(&u16_to_le_bytes(&x_bf16), stream).map_err(|e| e.to_string())?;
        d_br.upload_sync(&u16_to_le_bytes(&br_bf16), stream).map_err(|e| e.to_string())?;
        d_hres.upload_sync(&f32_to_le_bytes(&sinkhorn_out_cpu), stream).map_err(|e| e.to_string())?;
        d_hp.upload_sync(&f32_to_le_bytes(&h_post), stream).map_err(|e| e.to_string())?;

        kernels
            .mhc_post_update4(
                d_x.ptr(),
                d_br.ptr(),
                d_hres.ptr(),
                d_hp.ptr(),
                d_out.ptr(),
                nt as i64,
                c as i32,
                stream,
            )
            .map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut eager_b = vec![0u8; x_bf16.len() * 2];
        d_out.download_sync(&mut eager_b, stream).map_err(|e| e.to_string())?;

        rt.capture_block_graph(3, |r| {
            kernels.mhc_post_update4(
                d_x.ptr(),
                d_br.ptr(),
                d_hres.ptr(),
                d_hp.ptr(),
                d_out.ptr(),
                nt as i64,
                c as i32,
                r.compute_stream_handle(),
            )
        })
        .map_err(|e| e.to_string())?;
        rt.launch_block_graph(3).map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut graph_b = vec![0u8; x_bf16.len() * 2];
        d_out.download_sync(&mut graph_b, stream).map_err(|e| e.to_string())?;

        let max_diff = max_abs_diff_bf16(&le_bytes_to_u16(&eager_b), &cpu);
        let tol = 1e-2;
        items.push(Magi2KernelParityItem {
            kernel: "mhc_post_update4".into(),
            passed: max_diff <= tol,
            max_abs_diff: max_diff,
            tolerance: tol,
            graph_replay_bit_exact: eager_b == graph_b,
            detail: format!("nt={nt} C={c} BF16 4-stream post-update"),
        });
    }

    // 5. swiglu7_bf16 (rows=64, inner_dim=512)
    {
        let (rows, k) = (64usize, 512usize);
        let gu_bf16 = rng.bf16_vec(rows * 2 * k, 4.0);
        let cpu = swiglu7_bf16(&gu_bf16, None, rows, k, true).map_err(|e| e.to_string())?;

        let d_gu = rt.alloc_buf(gu_bf16.len() * 2).map_err(|e| e.to_string())?;
        let d_out = rt.alloc_buf(rows * k * 2).map_err(|e| e.to_string())?;
        d_gu.upload_sync(&u16_to_le_bytes(&gu_bf16), stream).map_err(|e| e.to_string())?;

        kernels
            .swiglu7_bf16(
                d_gu.ptr(),
                None,
                d_out.ptr(),
                rows as i64,
                k as i32,
                (2 * k) as i64,
                k as i64,
                true,
                stream,
            )
            .map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut eager_b = vec![0u8; rows * k * 2];
        d_out.download_sync(&mut eager_b, stream).map_err(|e| e.to_string())?;

        rt.capture_block_graph(4, |r| {
            kernels.swiglu7_bf16(
                d_gu.ptr(),
                None,
                d_out.ptr(),
                rows as i64,
                k as i32,
                (2 * k) as i64,
                k as i64,
                true,
                r.compute_stream_handle(),
            )
        })
        .map_err(|e| e.to_string())?;
        rt.launch_block_graph(4).map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut graph_b = vec![0u8; rows * k * 2];
        d_out.download_sync(&mut graph_b, stream).map_err(|e| e.to_string())?;

        let max_diff = max_abs_diff_bf16(&le_bytes_to_u16(&eager_b), &cpu);
        let tol = 2e-2;
        items.push(Magi2KernelParityItem {
            kernel: "swiglu7_bf16".into(),
            passed: max_diff <= tol,
            max_abs_diff: max_diff,
            tolerance: tol,
            graph_replay_bit_exact: eager_b == graph_b,
            detail: format!("rows={rows} inner_dim={k} clamped SwiGLU7"),
        });
    }

    // 6. swiglu7_convrot256_quantize_int8 (m=64, k=512)
    {
        let (m, k) = (64usize, 512usize);
        let gu_bf16 = rng.bf16_vec(m * 2 * k, 3.0);
        let cpu = swiglu7_convrot256_quantize_int8_bf16(&gu_bf16, None, m, k, true)
            .map_err(|e| e.to_string())?;

        let d_gu = rt.alloc_buf(gu_bf16.len() * 2).map_err(|e| e.to_string())?;
        let d_q = rt.alloc_buf(m * k).map_err(|e| e.to_string())?;
        let d_sc = rt.alloc_buf(m * 4).map_err(|e| e.to_string())?;
        d_gu.upload_sync(&u16_to_le_bytes(&gu_bf16), stream).map_err(|e| e.to_string())?;

        kernels
            .swiglu7_convrot256_quantize_int8(
                d_gu.ptr(),
                None,
                false,
                d_q.ptr(),
                d_sc.ptr(),
                m as i32,
                k as i32,
                true,
                stream,
            )
            .map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut eager_q_b = vec![0u8; m * k];
        let mut eager_sc_b = vec![0u8; m * 4];
        d_q.download_sync(&mut eager_q_b, stream).map_err(|e| e.to_string())?;
        d_sc.download_sync(&mut eager_sc_b, stream).map_err(|e| e.to_string())?;

        rt.capture_block_graph(5, |r| {
            kernels.swiglu7_convrot256_quantize_int8(
                d_gu.ptr(),
                None,
                false,
                d_q.ptr(),
                d_sc.ptr(),
                m as i32,
                k as i32,
                true,
                r.compute_stream_handle(),
            )
        })
        .map_err(|e| e.to_string())?;
        rt.launch_block_graph(5).map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut graph_q_b = vec![0u8; m * k];
        let mut graph_sc_b = vec![0u8; m * 4];
        d_q.download_sync(&mut graph_q_b, stream).map_err(|e| e.to_string())?;
        d_sc.download_sync(&mut graph_sc_b, stream).map_err(|e| e.to_string())?;

        let max_q_diff = eager_q_b
            .iter()
            .zip(cpu.q.iter())
            .map(|(&g, &c)| ((g as i8) as i32 - (c as i32)).abs() as f64)
            .fold(0.0_f64, f64::max);
        let gpu_sc = le_bytes_to_f32(&eager_sc_b);
        let max_sc_diff = max_abs_diff_f32(&gpu_sc, &cpu.scales);
        let graph_exact = eager_q_b == graph_q_b && eager_sc_b == graph_sc_b;
        items.push(Magi2KernelParityItem {
            kernel: "swiglu7_convrot256_quantize_int8".into(),
            passed: max_q_diff <= 1.0 && max_sc_diff <= 1e-4,
            max_abs_diff: max_q_diff.max(max_sc_diff),
            tolerance: 1.0,
            graph_replay_bit_exact: graph_exact,
            detail: format!("m={m} k={k} max_q_lsb={max_q_diff:.0} max_scale_diff={max_sc_diff:.3e}"),
        });
    }

    // 7. attention_apply_sinks_gate (batch=1, seq_q=32, heads=24, head_dim=128)
    {
        let (batch, seq_q, heads, hd) = (1usize, 32usize, 24usize, 128usize);
        let o_init = rng.bf16_vec(batch * seq_q * heads * hd, 1.5);
        let lse = rng.f32_vec(batch * seq_q * heads, 3.0);
        let sinks = rng.f32_vec(heads, 1.0);
        let gate = rng.f32_vec(batch * seq_q * heads, 2.0);
        let mut cpu_o = o_init.clone();
        attention_apply_sinks_gate_bf16(
            &mut cpu_o,
            Some(&lse),
            Some(&sinks),
            Some(&gate),
            true,
            false,
            batch,
            seq_q,
            heads,
            hd,
            heads * hd,
        )
        .map_err(|e| e.to_string())?;

        let o_init_b = u16_to_le_bytes(&o_init);
        let d_o = rt.alloc_buf(o_init_b.len()).map_err(|e| e.to_string())?;
        let d_lse = rt.alloc_buf(lse.len() * 4).map_err(|e| e.to_string())?;
        let d_sinks = rt.alloc_buf(sinks.len() * 4).map_err(|e| e.to_string())?;
        let d_gate = rt.alloc_buf(gate.len() * 4).map_err(|e| e.to_string())?;
        d_o.upload_sync(&o_init_b, stream).map_err(|e| e.to_string())?;
        d_lse.upload_sync(&f32_to_le_bytes(&lse), stream).map_err(|e| e.to_string())?;
        d_sinks.upload_sync(&f32_to_le_bytes(&sinks), stream).map_err(|e| e.to_string())?;
        d_gate.upload_sync(&f32_to_le_bytes(&gate), stream).map_err(|e| e.to_string())?;

        kernels
            .attention_apply_sinks_gate(
                d_o.ptr(),
                Some(d_lse.ptr()),
                Some(d_sinks.ptr()),
                Some(d_gate.ptr()),
                true,
                true,
                false,
                batch as i32,
                seq_q as i32,
                heads as i32,
                hd as i32,
                (heads * hd) as i64,
                stream,
            )
            .map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut eager_b = vec![0u8; o_init_b.len()];
        d_o.download_sync(&mut eager_b, stream).map_err(|e| e.to_string())?;

        rt.capture_block_graph(6, |r| {
            kernels.attention_apply_sinks_gate(
                d_o.ptr(),
                Some(d_lse.ptr()),
                Some(d_sinks.ptr()),
                Some(d_gate.ptr()),
                true,
                true,
                false,
                batch as i32,
                seq_q as i32,
                heads as i32,
                hd as i32,
                (heads * hd) as i64,
                r.compute_stream_handle(),
            )
        })
        .map_err(|e| e.to_string())?;
        d_o.upload_sync(&o_init_b, stream).map_err(|e| e.to_string())?;
        rt.launch_block_graph(6).map_err(|e| e.to_string())?;
        rt.sync_compute().map_err(|e| e.to_string())?;
        let mut graph_b = vec![0u8; o_init_b.len()];
        d_o.download_sync(&mut graph_b, stream).map_err(|e| e.to_string())?;

        let max_diff = max_abs_diff_bf16(&le_bytes_to_u16(&eager_b), &cpu_o);
        let tol = 1e-2;
        items.push(Magi2KernelParityItem {
            kernel: "attention_apply_sinks_gate".into(),
            passed: max_diff <= tol,
            max_abs_diff: max_diff,
            tolerance: tol,
            graph_replay_bit_exact: eager_b == graph_b,
            detail: format!("B={batch} S={seq_q} H={heads} D={hd} in-place sinks+gate"),
        });
    }

    // Destroy captured CUgraphExec handles strictly BEFORE unloading `kernels` sidecar!
    rt.destroy_block_graphs();

    let all_passed = items
        .iter()
        .all(|i| i.passed && i.graph_replay_bit_exact);
    Ok(Magi2KernelParityReport {
        device,
        sm_arch: format!("sm_{sm}"),
        cuda_enabled: true,
        all_passed,
        items,
    })
}

#[cfg(feature = "cuda")]
fn resolve_sidecar_path(device: i32, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("sidecar library not found at {}", p.display()));
    }
    let runtime = strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device(device, 0)
        .map_err(|e| e.to_string())?;
    let sm = runtime.sm_code().map_err(|e| e.to_string())?;
    let arch = SmArch::from_sm_code(sm);
    if let Some(arch) = arch
        && let Some(found) = strassen::internal::kernels::discover_sidecar_path(arch)
    {
        return Ok(found);
    }
    let name = arch.map_or_else(
        || format!("libstrassen_kernels_sm{sm}.so"),
        SmArch::sidecar_filename,
    );
    for dir in [
        PathBuf::from("."),
        PathBuf::from("target/release"),
        PathBuf::from("crates/strassen/kernels"),
    ] {
        let candidate = dir.join(&name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "could not auto-discover {name}; pass `--sidecar ./{name}` explicitly"
    ))
}

#[cfg(feature = "cuda")]
struct ParityRng(u64);

#[cfg(feature = "cuda")]
impl ParityRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_sym(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u - 0.5) * 2.0 * scale
    }

    fn f32_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_sym(scale)).collect()
    }

    fn bf16_vec(&mut self, len: usize, scale: f32) -> Vec<u16> {
        use strassen::exec::dit_moe_kernels::f32_to_bf16_rn;
        (0..len)
            .map(|_| f32_to_bf16_rn(self.next_sym(scale)))
            .collect()
    }
}

#[cfg(feature = "cuda")]
fn f32_to_le_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[cfg(feature = "cuda")]
fn u16_to_le_bytes(xs: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[cfg(feature = "cuda")]
fn le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[cfg(feature = "cuda")]
fn le_bytes_to_i32(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[cfg(feature = "cuda")]
fn le_bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

#[cfg(feature = "cuda")]
fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0_f64, f64::max)
}

#[cfg(feature = "cuda")]
fn max_abs_diff_bf16(a: &[u16], b: &[u16]) -> f64 {
    use strassen::exec::dit_moe_kernels::bf16_to_f32;
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((bf16_to_f32(x) - bf16_to_f32(y)).abs()))
        .fold(0.0_f64, f64::max)
}
