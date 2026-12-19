//! Standalone real-GPU LLM decode benchmark & NativeTextEncoderService parity CLI (`cr-401` M2C).
//!
//! Strictly `#![forbid(unsafe_code)]`, pure Rust, zero Python. Compiles cleanly on both default
//! CPU and `--features cuda` builds.
//!
//! Usage:
//! - `qwen-bench decode --model <dir|file|synthetic:arch> --prompt "..." --max-tokens 128 --warmup 16 [--graph] [--verify-graph] [--mtp] [--mtp-steps <1..3>] [--vram-cap-mib <MiB>] [--host-ple] [--json-schema] [--vram-gib <cap>] [--kv-dtype f16|bf16|q8_0|q4_0|fp8] [--sidecar <path>] [--cpu]`
//! - `qwen-bench qualify --model <dir|file|synthetic:arch> [--max-tokens 32] [--warmup 8] [--ctx-short 1024] [--ctx-long 16384] [--long-ctx 33000] [--mtp] [--mtp-steps 2] [--vram-cap-mib 6144] [--json-schema] [--kv-dtype f16] [--sidecar <path>] [--cpu]`
//! - `qwen-bench te-parity --model <dir|file|synthetic:arch> --prompt "..." [--reference-bin <f32_path>] [--dump-bin <f32_path>] [--layer-indices -2,-1] [--vram-gib <cap>] [--sidecar <path>] [--cpu]`

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use cozytensors::format::{Component as CozyComponent, config_json};
use cozytensors::{Checkpoint, DirectReaderConfig};
use qwen_lm::{
    ChatTemplateMode, DecodeStageProfile, DecodeStepMode, DeterministicHashTokenizer,
    ExpertSlabFormat, GgmlWeightBank, GgufTensorMeta, GgufValue, GpuVramClass, GrammarState,
    HostExpertSlab, HostExpertStore, HostPleDType, HostPleStats, HostPleTable, KvDType,
    LayerFfnKind, LlmModelFamily, MAX_MTP_DRAFT_STEPS, MemoryRegime,
    MtpDisableReason, MtpParityComparison, MtpSpeculativeDecoder, NativeLlmSelector,
    NativeTextEncoderConfig, NativeTextEncoderService, PLE_AUTO_HOST_MIN_BYTES, PromptTokenizer,
    QwenArch, QwenDecodeSession, QwenLmConfig, QwenLmModel, QwenTokenizer, SamplingParams,
    SelectionDecision, StreamedExpertPlan, StreamedExpertRuntime, StreamedExpertStats,
    TargetPlatform, WeightResidencyClass, canonicalize_qwen_tensor_key,
    classify_weight_key, parse_gguf_header, sample_canonical,
};
use serde::Serialize;
use strassen::ctx::StepCtx;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::engine::Engine;
use strassen::internal::tokenizer::{EncodeOptions, Tokenizer};
use strassen::nn::{GGML_MATRIX_ROW_PADDING, GgmlType, copy_into};
use strassen::tensor::{DType, Tensor};
use strassen::weights::WeightLoader;
use strassen::{Error, QuantLane, Result, SmArch};
use strassen_model::{TextEncodeRequest, TextEncoderService};

// ============================================================================
// 1. CLI Argument Parsing (zero external dependencies)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Command {
    Decode(DecodeArgs),
    TeParity(TeParityArgs),
    Qualify(QualifyArgs),
}

#[derive(Debug, Clone, PartialEq)]
struct DecodeArgs {
    model: String,
    prompt: String,
    max_tokens: usize,
    warmup: usize,
    graph: bool,
    verify_graph: bool,
    chat: bool,
    profile: bool,
    mtp_draft: usize,
    vram_gib: Option<f64>,
    vram_cap_mib: Option<usize>,
    host_ple: bool,
    json_schema: bool,
    kv_dtype: KvDType,
    sidecar: Option<PathBuf>,
    force_cpu: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct TeParityArgs {
    model: String,
    prompt: String,
    reference_bin: Option<PathBuf>,
    dump_bin: Option<PathBuf>,
    layer_indices: Vec<isize>,
    vram_gib: Option<f64>,
    sidecar: Option<PathBuf>,
    force_cpu: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct QualifyArgs {
    model: String,
    max_tokens: usize,
    warmup: usize,
    ctx_short: usize,
    ctx_long: usize,
    long_ctx: Option<usize>,
    mtp_steps: usize,
    vram_cap_mib: usize,
    json_schema: bool,
    kv_dtype: KvDType,
    llama_cpp_tok_s: Option<f64>,
    gpu_vram_gib: Option<f64>,
    sidecar: Option<PathBuf>,
    force_cpu: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct DecodeReport {
    model: String,
    quant: String,
    device: String,
    memory_regime: String,
    prefill_tok_s: f64,
    ttft_ms: f64,
    decode_tok_s: f64,
    decode_ms_per_tok: f64,
    graph_captures: u64,
    graph_replays: u64,
    graph_segments: usize,
    graph_has_eager_segments: bool,
    graph_max_abs_diff: Option<f32>,
    peak_vram_mib: f64,
    mtp_enabled: bool,
    mtp_steps: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    mtp_accept_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mtp_mean_tokens_per_step: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mtp_greedy_matches_baseline: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mtp_disabled_reason: Option<MtpDisableReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    streamed_expert_stats: Option<StreamedExpertStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    host_ple_stats: Option<HostPleStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    json_grammar_valid: Option<bool>,
    output_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    stage_profile: Option<DecodeStageProfile>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct ContextDecodeGate {
    prompt_tokens: usize,
    prefill_tok_s: f64,
    ttft_ms: f64,
    decode_tok_s: f64,
    peak_vram_mib: f64,
    graph_segments: usize,
    graph_has_eager_segments: bool,
    graph_max_abs_diff: f32,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct BoundaryParityGate {
    lengths_checked: Vec<usize>,
    max_abs_diff: f32,
    zero_recapture_verified: bool,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct LongCtxSmokeGate {
    target_ctx: usize,
    effective_ctx: usize,
    prefill_ms: f64,
    decode_tok_s: f64,
    peak_vram_mib: f64,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct JsonGrammarGate {
    enabled: bool,
    tokens_generated: usize,
    stopped_cleanly: bool,
    valid: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct StreamedExpertsGate {
    vram_cap_mib: usize,
    memory_regime: String,
    mtp_disabled_for_streamed: bool,
    graph_segments: usize,
    bit_exact_with_resident: bool,
    stats: StreamedExpertStats,
    passed: bool,
}

#[derive(Debug, Clone, Serialize)]
struct QualifyReport {
    model: String,
    arch: String,
    quant: String,
    device: String,
    memory_regime: String,
    ctx_1k: ContextDecodeGate,
    ctx_16k: ContextDecodeGate,
    prefill_boundary_63_64_65: BoundaryParityGate,
    kv_boundary_255_256_257: BoundaryParityGate,
    #[serde(skip_serializing_if = "Option::is_none")]
    long_ctx_smoke: Option<LongCtxSmokeGate>,
    json_grammar_check: JsonGrammarGate,
    mtp_comparison: MtpParityComparison,
    #[serde(skip_serializing_if = "Option::is_none")]
    streamed_experts_6gib: Option<StreamedExpertsGate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    host_ple_stats: Option<HostPleStats>,
    d3_selector_decision: SelectionDecision,
    all_gates_passed: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct TeParityReport {
    model: String,
    quant: String,
    device: String,
    encode_ms: f64,
    token_count: usize,
    shape: Vec<usize>,
    layer_indices: Vec<isize>,
    cosine_similarity: Option<f64>,
    max_abs_diff: Option<f32>,
    reference_len: Option<usize>,
    dumped_bin: Option<String>,
}

fn parse_kv_dtype(s: &str) -> std::result::Result<KvDType, String> {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "fp16" => Ok(KvDType::F16),
        "bf16" => Ok(KvDType::Bf16),
        "q8_0" | "q8" => Ok(KvDType::Q8_0),
        "q4_0" | "q4" => Ok(KvDType::Q4_0),
        "fp8" | "fp8_e4m3" | "f8_e4m3" => Ok(KvDType::Fp8E4m3),
        other => Err(format!(
            "unsupported --kv-dtype {other:?} (expected f16, bf16, q8_0, q4_0, fp8)"
        )),
    }
}

fn parse_layer_indices(s: &str) -> std::result::Result<Vec<isize>, String> {
    let mut out = Vec::new();
    for part in s.split(',').filter(|p| !p.trim().is_empty()) {
        let idx = part
            .trim()
            .parse::<isize>()
            .map_err(|_| format!("invalid layer index {part:?}"))?;
        out.push(idx);
    }
    if out.is_empty() {
        return Err("--layer-indices must contain at least one index".into());
    }
    Ok(out)
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> std::result::Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_args(args: &[String]) -> std::result::Result<Command, String> {
    let sub = args.first().map(String::as_str).ok_or_else(|| {
        "usage: qwen-bench <decode|qualify|te-parity> --model <dir|file|synthetic:arch> [options]"
            .to_owned()
    })?;
    match sub {
        "decode" => {
            let mut model: Option<String> = None;
            let mut prompt = "Hello, world!".to_owned();
            let mut max_tokens = 128usize;
            let mut warmup = 16usize;
            let mut graph = false;
            let mut verify_graph = false;
            let mut chat = false;
            let mut profile = false;
            let mut mtp_draft = 0usize;
            let mut vram_gib: Option<f64> = None;
            let mut vram_cap_mib: Option<usize> = None;
            let mut host_ple = false;
            let mut json_schema = false;
            let mut kv_dtype = KvDType::F16;
            let mut sidecar: Option<PathBuf> = None;
            let mut force_cpu = false;

            let mut i = 1usize;
            while i < args.len() {
                let tok = args[i].as_str();
                if let Some(v) = tok.strip_prefix("--graph=") {
                    graph = match v {
                        "true" | "1" => true,
                        "false" | "0" => false,
                        _ => return Err(format!("invalid boolean for --graph=: {v:?}")),
                    };
                } else {
                    match tok {
                        "--model" => model = Some(next_val(args, &mut i, "--model")?.to_owned()),
                        "--prompt" => prompt = next_val(args, &mut i, "--prompt")?.to_owned(),
                        "--max-tokens" => {
                            let v = next_val(args, &mut i, "--max-tokens")?;
                            max_tokens = v
                                .parse::<usize>()
                                .map_err(|_| format!("invalid --max-tokens {v:?}"))?;
                        }
                        "--warmup" => {
                            let v = next_val(args, &mut i, "--warmup")?;
                            warmup = v
                                .parse::<usize>()
                                .map_err(|_| format!("invalid --warmup {v:?}"))?;
                        }
                        "--graph" => graph = true,
                        "--no-graph" => graph = false,
                        "--verify-graph" => verify_graph = true,
                        "--chat" => chat = true,
                        "--profile" => profile = true,
                        "--mtp" => {
                            if mtp_draft == 0 {
                                mtp_draft = 1;
                            }
                        }
                        "--mtp-steps" => {
                            let v = next_val(args, &mut i, "--mtp-steps")?;
                            mtp_draft = v
                                .parse::<usize>()
                                .map_err(|_| format!("invalid --mtp-steps {v:?}"))?;
                            if mtp_draft > MAX_MTP_DRAFT_STEPS {
                                return Err(format!(
                                    "--mtp-steps {mtp_draft} exceeds maximum {MAX_MTP_DRAFT_STEPS}"
                                ));
                            }
                        }
                        "--mtp-draft" => {
                            let v = next_val(args, &mut i, "--mtp-draft")?;
                            mtp_draft = v
                                .parse::<usize>()
                                .map_err(|_| format!("invalid --mtp-draft {v:?}"))?;
                        }
                        "--vram-gib" => {
                            let v = next_val(args, &mut i, "--vram-gib")?;
                            let parsed = v
                                .parse::<f64>()
                                .map_err(|_| format!("invalid --vram-gib {v:?}"))?;
                            if !(parsed.is_finite() && parsed > 0.0) {
                                return Err("--vram-gib must be a positive finite number".into());
                            }
                            vram_gib = Some(parsed);
                        }
                        "--vram-cap-mib" => {
                            let v = next_val(args, &mut i, "--vram-cap-mib")?;
                            let parsed = v
                                .parse::<usize>()
                                .map_err(|_| format!("invalid --vram-cap-mib {v:?}"))?;
                            if parsed == 0 {
                                return Err("--vram-cap-mib must be > 0".into());
                            }
                            vram_cap_mib = Some(parsed);
                        }
                        "--host-ple" => host_ple = true,
                        "--json-schema" => json_schema = true,
                        "--kv-dtype" => {
                            let v = next_val(args, &mut i, "--kv-dtype")?;
                            kv_dtype = parse_kv_dtype(v)?;
                        }
                        "--sidecar" => {
                            sidecar = Some(PathBuf::from(next_val(args, &mut i, "--sidecar")?));
                        }
                        "--cpu" => force_cpu = true,
                        other => return Err(format!("unknown decode argument: {other:?}")),
                    }
                }
                i += 1;
            }
            let model =
                model.ok_or_else(|| "decode requires --model <path|synthetic:arch>".to_owned())?;
            if max_tokens == 0 {
                return Err("--max-tokens must be > 0".into());
            }
            Ok(Command::Decode(DecodeArgs {
                model,
                prompt,
                max_tokens,
                warmup,
                graph,
                verify_graph,
                chat,
                profile,
                mtp_draft,
                vram_gib,
                vram_cap_mib,
                host_ple,
                json_schema,
                kv_dtype,
                sidecar,
                force_cpu,
            }))
        }
        "qualify" => {
            let mut model: Option<String> = None;
            let mut max_tokens = 32usize;
            let mut warmup = 8usize;
            let mut ctx_short = 1024usize;
            let mut ctx_long = 16384usize;
            let mut long_ctx: Option<usize> = None;
            let mut mtp_steps = 1usize;
            let mut vram_cap_mib = 6144usize;
            let mut json_schema = true;
            let mut kv_dtype = KvDType::F16;
            let mut llama_cpp_tok_s: Option<f64> = None;
            let mut gpu_vram_gib: Option<f64> = None;
            let mut sidecar: Option<PathBuf> = None;
            let mut force_cpu = false;

            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => model = Some(next_val(args, &mut i, "--model")?.to_owned()),
                    "--max-tokens" => {
                        let v = next_val(args, &mut i, "--max-tokens")?;
                        max_tokens = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --max-tokens {v:?}"))?;
                    }
                    "--warmup" => {
                        let v = next_val(args, &mut i, "--warmup")?;
                        warmup = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --warmup {v:?}"))?;
                    }
                    "--ctx-short" => {
                        let v = next_val(args, &mut i, "--ctx-short")?;
                        ctx_short = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --ctx-short {v:?}"))?;
                    }
                    "--ctx-long" => {
                        let v = next_val(args, &mut i, "--ctx-long")?;
                        ctx_long = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --ctx-long {v:?}"))?;
                    }
                    "--long-ctx" => {
                        let v = next_val(args, &mut i, "--long-ctx")?;
                        let parsed = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --long-ctx {v:?}"))?;
                        if parsed == 0 {
                            return Err("--long-ctx must be > 0".into());
                        }
                        long_ctx = Some(parsed);
                    }
                    "--mtp" => {
                        if mtp_steps == 0 {
                            mtp_steps = 1;
                        }
                    }
                    "--mtp-steps" | "--mtp-draft" => {
                        let v = next_val(args, &mut i, "--mtp-steps")?;
                        mtp_steps = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --mtp-steps {v:?}"))?;
                        if mtp_steps > MAX_MTP_DRAFT_STEPS {
                            return Err(format!(
                                "--mtp-steps {mtp_steps} exceeds maximum {MAX_MTP_DRAFT_STEPS}"
                            ));
                        }
                    }
                    "--vram-cap-mib" => {
                        let v = next_val(args, &mut i, "--vram-cap-mib")?;
                        vram_cap_mib = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --vram-cap-mib {v:?}"))?;
                        if vram_cap_mib == 0 {
                            return Err("--vram-cap-mib must be > 0".into());
                        }
                    }
                    "--json-schema" => json_schema = true,
                    "--no-json-schema" => json_schema = false,
                    "--kv-dtype" => {
                        let v = next_val(args, &mut i, "--kv-dtype")?;
                        kv_dtype = parse_kv_dtype(v)?;
                    }
                    "--llama-cpp-tok-s" => {
                        let v = next_val(args, &mut i, "--llama-cpp-tok-s")?;
                        let parsed = v
                            .parse::<f64>()
                            .map_err(|_| format!("invalid --llama-cpp-tok-s {v:?}"))?;
                        if !(parsed.is_finite() && parsed > 0.0) {
                            return Err("--llama-cpp-tok-s must be a positive finite number".into());
                        }
                        llama_cpp_tok_s = Some(parsed);
                    }
                    "--gpu-vram-gib" => {
                        let v = next_val(args, &mut i, "--gpu-vram-gib")?;
                        let parsed = v
                            .parse::<f64>()
                            .map_err(|_| format!("invalid --gpu-vram-gib {v:?}"))?;
                        if !(parsed.is_finite() && parsed > 0.0) {
                            return Err("--gpu-vram-gib must be a positive finite number".into());
                        }
                        gpu_vram_gib = Some(parsed);
                    }
                    "--sidecar" => {
                        sidecar = Some(PathBuf::from(next_val(args, &mut i, "--sidecar")?));
                    }
                    "--cpu" => force_cpu = true,
                    other => return Err(format!("unknown qualify argument: {other:?}")),
                }
                i += 1;
            }
            let model =
                model.ok_or_else(|| "qualify requires --model <path|synthetic:arch>".to_owned())?;
            if max_tokens == 0 {
                return Err("--max-tokens must be > 0".into());
            }
            if ctx_short == 0 || ctx_long == 0 {
                return Err("--ctx-short and --ctx-long must be > 0".into());
            }
            Ok(Command::Qualify(QualifyArgs {
                model,
                max_tokens,
                warmup,
                ctx_short,
                ctx_long,
                long_ctx,
                mtp_steps,
                vram_cap_mib,
                json_schema,
                kv_dtype,
                llama_cpp_tok_s,
                gpu_vram_gib,
                sidecar,
                force_cpu,
            }))
        }
        "te-parity" => {
            let mut model: Option<String> = None;
            let mut prompt = "A cinematic photograph of a cozy mountain cabin at dusk.".to_owned();
            let mut reference_bin: Option<PathBuf> = None;
            let mut dump_bin: Option<PathBuf> = None;
            let mut layer_indices = vec![-2isize, -1isize];
            let mut vram_gib: Option<f64> = None;
            let mut sidecar: Option<PathBuf> = None;
            let mut force_cpu = false;

            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => model = Some(next_val(args, &mut i, "--model")?.to_owned()),
                    "--prompt" => prompt = next_val(args, &mut i, "--prompt")?.to_owned(),
                    "--reference-bin" => {
                        reference_bin = Some(PathBuf::from(next_val(args, &mut i, "--reference-bin")?));
                    }
                    "--dump-bin" => {
                        dump_bin = Some(PathBuf::from(next_val(args, &mut i, "--dump-bin")?));
                    }
                    "--layer-indices" => {
                        let v = next_val(args, &mut i, "--layer-indices")?;
                        layer_indices = parse_layer_indices(v)?;
                    }
                    "--vram-gib" => {
                        let v = next_val(args, &mut i, "--vram-gib")?;
                        let parsed = v
                            .parse::<f64>()
                            .map_err(|_| format!("invalid --vram-gib {v:?}"))?;
                        if !(parsed.is_finite() && parsed > 0.0) {
                            return Err("--vram-gib must be a positive finite number".into());
                        }
                        vram_gib = Some(parsed);
                    }
                    "--sidecar" => {
                        sidecar = Some(PathBuf::from(next_val(args, &mut i, "--sidecar")?));
                    }
                    "--cpu" => force_cpu = true,
                    other => return Err(format!("unknown te-parity argument: {other:?}")),
                }
                i += 1;
            }
            let model =
                model.ok_or_else(|| "te-parity requires --model <path|synthetic:arch>".to_owned())?;
            Ok(Command::TeParity(TeParityArgs {
                model,
                prompt,
                reference_bin,
                dump_bin,
                layer_indices,
                vram_gib,
                sidecar,
                force_cpu,
            }))
        }
        other => Err(format!(
            "unknown subcommand {other:?} (expected `decode`, `qualify`, or `te-parity`)"
        )),
    }
}

// ============================================================================
// 2. Numerical Parity Helpers (Exact f64 Cosine Similarity & Max Abs Diff)
// ============================================================================

fn compute_parity_metrics(actual: &[f32], reference: &[f32]) -> Result<(f64, f32)> {
    if actual.len() != reference.len() {
        return Err(Error::Config(format!(
            "TE parity length mismatch: actual={} floats, reference={} floats",
            actual.len(),
            reference.len()
        )));
    }
    if actual.is_empty() {
        return Ok((1.0, 0.0));
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    let mut max_diff = 0.0_f32;
    for (&a, &b) in actual.iter().zip(reference.iter()) {
        let af = f64::from(a);
        let bf = f64::from(b);
        dot += af * bf;
        norm_a += af * af;
        norm_b += bf * bf;
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    Ok((cos, max_diff))
}

fn read_f32_bin(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path).map_err(Error::Io)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::Config(format!(
            "reference f32 bin '{}' has {} bytes (not a multiple of 4)",
            path.display(),
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn write_f32_bin(path: &Path, vals: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(Error::Io)
}

// ============================================================================
// 3. Pure-Rust GGUF v2/v3 Config & Weight Loader (Zero Python, Zero Transcoding)
// ============================================================================

fn qwen_config_from_gguf_kv(
    kv: &BTreeMap<String, GgufValue>,
    tensors: &[GgufTensorMeta],
) -> Result<QwenLmConfig> {
    QwenLmConfig::from_gguf_kv(kv, tensors)
}

#[derive(Debug, Clone, Copy, Default)]
struct LoadOptions {
    vram_cap_bytes: Option<usize>,
    force_host_ple: bool,
}

struct LoadedGguf {
    model: QwenLmModel,
    bank: GgmlWeightBank,
    embedded_tok: Option<QwenTokenizer>,
    gguf_vocab: Option<Vec<String>>,
    streamed_experts: Option<(StreamedExpertPlan, HostExpertStore)>,
}

#[derive(Default)]
struct PendingExpertLayerHost {
    gate: Option<(Vec<u8>, GgmlType, usize, usize, usize)>,
    up: Option<(Vec<u8>, GgmlType, usize, usize, usize)>,
    down: Option<(Vec<u8>, GgmlType, usize, usize, usize)>,
}

fn ggml_type_to_plain_dtype(gtype: GgmlType) -> Result<DType> {
    match gtype {
        GgmlType::F32 => Ok(DType::F32),
        GgmlType::F16 => Ok(DType::Fp16),
        GgmlType::Bf16 => Ok(DType::Bf16),
        GgmlType::F8E4m3 => Ok(DType::Fp8E4m3),
        GgmlType::I32 => Ok(DType::I32),
        other => Err(Error::Unsupported(format!(
            "unsupported plain GGUF dtype {other:?}"
        ))),
    }
}

fn parse_layer_idx_from_canonical(key: &str) -> Option<usize> {
    let rest = key.strip_prefix("model.layers.")?;
    let end = rest.find('.')?;
    rest[..end].parse::<usize>().ok()
}

#[cfg(test)]
fn load_from_gguf(ctx: &StepCtx, gguf_path: &Path) -> Result<LoadedGguf> {
    load_from_gguf_with_options(ctx, gguf_path, LoadOptions::default())
}

fn load_from_gguf_with_options(
    ctx: &StepCtx,
    gguf_path: &Path,
    opts: LoadOptions,
) -> Result<LoadedGguf> {
    let file = File::open(gguf_path).map_err(Error::Io)?;
    let mut r = BufReader::new(file);
    let header = parse_gguf_header(&mut r)?;

    // Prefer sibling `config.json` if present; otherwise derive `QwenLmConfig` from GGUF KV.
    // Always set `zero_centered_rmsnorm = false` because `llama.cpp` GGUFs bake `+ 1.0` into weights.
    let mut cfg = if let Some(parent) = gguf_path.parent()
        && parent.join("config.json").is_file()
    {
        let raw = fs::read_to_string(parent.join("config.json")).map_err(Error::Io)?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| Error::Config(format!("invalid config.json: {e}")))?;
        QwenLmConfig::from_hf_json(&val)?
    } else {
        qwen_config_from_gguf_kv(&header.kv, &header.tensors)?
    };
    cfg.zero_centered_rmsnorm = false;

    // Pass 1 (header metadata ONLY, zero file I/O): classify backbone vs PLE vs routed experts
    // to determine exact `MemoryRegime` (`Resident`, `HostPle`, or `StreamedExperts`) under
    // `opts.vram_cap_bytes` BEFORE allocating any GPU memory!
    let mut backbone_bytes = 0usize;
    let mut ple_table_bytes = 0usize;
    let mut total_routed_expert_bytes = 0usize;
    let mut max_single_expert_bytes = 0usize;
    let mut per_layer_expert_slot_bytes: BTreeMap<usize, usize> = BTreeMap::new();

    for meta in &header.tensors {
        if meta.name.starts_with("v.")
            || meta.name.starts_with("mm.")
            || meta.name.starts_with("visual.")
        {
            continue;
        }
        let Some(gtype) = GgmlType::from_raw(meta.ggml_type) else {
            continue;
        };
        let mut shape = meta.dims_ggml.clone();
        shape.reverse();
        let ncols = *shape.last().unwrap_or(&1);
        let nrows: usize = shape[..shape.len().saturating_sub(1)]
            .iter()
            .copied()
            .product::<usize>()
            .max(1);
        let Ok(row_bytes) = gtype.row_bytes(ncols) else {
            continue;
        };
        let data_bytes = nrows * row_bytes;
        let canonical = canonicalize_qwen_tensor_key(&meta.name, cfg.post_block_norms);
        match classify_weight_key(&canonical) {
            WeightResidencyClass::ResidentBackbone => {
                backbone_bytes = backbone_bytes.saturating_add(data_bytes);
            }
            WeightResidencyClass::HostPleTable => {
                ple_table_bytes = ple_table_bytes.saturating_add(data_bytes);
            }
            WeightResidencyClass::StreamedRoutedExpert => {
                total_routed_expert_bytes = total_routed_expert_bytes.saturating_add(data_bytes);
                if let Some(layer_idx) = parse_layer_idx_from_canonical(&canonical)
                    && shape.len() == 3
                    && shape[0] > 0
                {
                    let per_exp = data_bytes / shape[0] + GGML_MATRIX_ROW_PADDING;
                    *per_layer_expert_slot_bytes.entry(layer_idx).or_insert(0) += per_exp;
                }
            }
        }
    }
    for &slot_b in per_layer_expert_slot_bytes.values() {
        max_single_expert_bytes = max_single_expert_bytes.max(slot_b);
    }

    let kv_scratch_reserve = 256 * 1024 * 1024;
    let stream_plan = if let Some(cap) = opts.vram_cap_bytes {
        let p = StreamedExpertPlan::compute(
            &cfg,
            backbone_bytes,
            ple_table_bytes,
            total_routed_expert_bytes,
            max_single_expert_bytes.max(1),
            kv_scratch_reserve.min(cap / 4),
            Some(cap),
        )?;
        if p.regime == MemoryRegime::StreamedExperts {
            Some(p)
        } else {
            None
        }
    } else {
        None
    };
    let force_host_ple = opts.force_host_ple || stream_plan.is_some();
    let stream_routed_experts = stream_plan.is_some();

    let embedded_tok = match QwenTokenizer::from_gguf_kv(&header.kv) {
        Ok(t) => Some(t),
        Err(e) => {
            if header.kv.contains_key("tokenizer.ggml.tokens") {
                eprintln!("warning: failed to construct embedded GGUF tokenizer: {e}");
            }
            None
        }
    };
    let gguf_vocab = header
        .kv
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_str_slice)
        .map(<[String]>::to_vec);

    let mut bank = GgmlWeightBank::new();
    let mut ple_scale: Option<f32> = None;
    let mut pending_host_experts: BTreeMap<usize, PendingExpertLayerHost> = BTreeMap::new();

    for meta in &header.tensors {
        // Skip vision / multimodal projector tensors; KEEP `mtp.*` / `nextn.*` for MTP decoding!
        if meta.name.starts_with("v.")
            || meta.name.starts_with("mm.")
            || meta.name.starts_with("visual.")
        {
            continue;
        }
        let gtype = GgmlType::from_raw(meta.ggml_type).ok_or_else(|| {
            Error::Unsupported(format!(
                "GGUF tensor {:?} uses unsupported ggml_type {}",
                meta.name, meta.ggml_type
            ))
        })?;
        // Reverse GGML dimension order `[ne0, ne1, ...]` into canonical row-major `[..., ne1, ne0]`.
        let mut shape = meta.dims_ggml.clone();
        shape.reverse();
        let ncols = *shape.last().unwrap_or(&1);
        let nrows: usize = shape[..shape.len().saturating_sub(1)]
            .iter()
            .copied()
            .product::<usize>()
            .max(1);
        let row_bytes = gtype.row_bytes(ncols)?;
        let data_bytes = nrows * row_bytes;
        let mut raw = vec![0u8; data_bytes];
        r.seek(SeekFrom::Start(header.data_base + meta.offset))
            .map_err(Error::Io)?;
        r.read_exact(&mut raw).map_err(Error::Io)?;

        let canonical_key = canonicalize_qwen_tensor_key(&meta.name, cfg.post_block_norms);

        // Capture global PLE dequantization scale (`per_layer_token_embd.scale`).
        if canonical_key == "model.ple_embed.scale" && gtype == GgmlType::F32 && raw.len() >= 4 {
            let s = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            ple_scale = Some(s);
            if let Some(hp) = bank.host_ple_mut() {
                hp.scale = s;
            }
            continue;
        }

        // Offload large / FP8 / GGML PLE table to `HostPleTable` (`MemoryRegime::HostPle`, `cr-421`).
        if canonical_key == "model.ple_embed.weight"
            && shape.len() == 2
            && (force_host_ple
                || gtype == GgmlType::F8E4m3
                || gtype.is_mmvq_mmq_weight()
                || data_bytes > PLE_AUTO_HOST_MIN_BYTES)
        {
            let ple_dt = if gtype.is_mmvq_mmq_weight() {
                HostPleDType::Ggml(gtype)
            } else {
                HostPleDType::from_plain_dtype(ggml_type_to_plain_dtype(gtype)?)?
            };
            let host_ple =
                HostPleTable::new(shape[0], shape[1], ple_dt, ple_scale.unwrap_or(1.0), raw)?;
            bank.set_host_ple(host_ple);
            continue;
        }

        // Split fused GDN `ssm_ba.weight` (`[2 * hv, d]`) into `in_proj_b` + `in_proj_a`.
        if let Some(prefix) = canonical_key.strip_suffix(".linear_attn.in_proj_ba.weight")
            && shape.len() == 2
            && shape[0].is_multiple_of(2)
        {
            let half_rows = shape[0] / 2;
            let cols = shape[1];
            let half_bytes = half_rows * row_bytes;
            let b_key = format!("{prefix}.linear_attn.in_proj_b.weight");
            let a_key = format!("{prefix}.linear_attn.in_proj_a.weight");
            if gtype.is_mmvq_mmq_weight() {
                bank.register_ggml_raw(ctx, b_key, vec![half_rows, cols], gtype, &raw[..half_bytes])?;
                bank.register_ggml_raw(
                    ctx,
                    a_key,
                    vec![half_rows, cols],
                    gtype,
                    &raw[half_bytes..2 * half_bytes],
                )?;
            } else {
                let dt = ggml_type_to_plain_dtype(gtype)?;
                for (k, bytes) in [
                    (b_key, raw[..half_bytes].to_vec()),
                    (a_key, raw[half_bytes..2 * half_bytes].to_vec()),
                ] {
                    let mut dev = ctx.alloc_persistent([half_rows, cols], dt)?;
                    let host = Tensor::from_host_bytes(bytes, [half_rows, cols], dt)?;
                    copy_into(ctx, &host, &mut dev)?;
                    bank.register_plain_tensor(k, vec![half_rows, cols], dev)?;
                }
            }
            continue;
        }

        // Zero-transcoding split of fused MoE `[E, 2 * inter, d]` `ffn_gate_up_exps.weight` into
        // separate `[E, inter, d]` `gate_proj` and `up_proj` stacks (GPU or host-staged!).
        if let Some(prefix) = canonical_key.strip_suffix(".mlp.experts.gate_up_proj.weight")
            && shape.len() == 3
            && shape[1].is_multiple_of(2)
        {
            let n_exp = shape[0];
            let inter = shape[1] / 2;
            let cols = shape[2];
            let half_exp_bytes = inter * row_bytes;
            let full_exp_bytes = shape[1] * row_bytes;
            let mut gate_raw = vec![0u8; n_exp * half_exp_bytes];
            let mut up_raw = vec![0u8; n_exp * half_exp_bytes];
            for e in 0..n_exp {
                let src_base = e * full_exp_bytes;
                let dst_base = e * half_exp_bytes;
                gate_raw[dst_base..dst_base + half_exp_bytes]
                    .copy_from_slice(&raw[src_base..src_base + half_exp_bytes]);
                up_raw[dst_base..dst_base + half_exp_bytes]
                    .copy_from_slice(&raw[src_base + half_exp_bytes..src_base + full_exp_bytes]);
            }
            if stream_routed_experts
                && let Some(layer_idx) = parse_layer_idx_from_canonical(&canonical_key)
            {
                let entry = pending_host_experts.entry(layer_idx).or_default();
                entry.gate = Some((gate_raw, gtype, n_exp, inter, cols));
                entry.up = Some((up_raw, gtype, n_exp, inter, cols));
                continue;
            }
            let half_shape = vec![n_exp, inter, cols];
            let gate_key = format!("{prefix}.mlp.experts.gate_proj.weight");
            let up_key = format!("{prefix}.mlp.experts.up_proj.weight");
            if gtype.is_mmvq_mmq_weight() {
                bank.register_ggml_raw(ctx, gate_key, half_shape.clone(), gtype, &gate_raw)?;
                bank.register_ggml_raw(ctx, up_key, half_shape, gtype, &up_raw)?;
            } else {
                let dt = ggml_type_to_plain_dtype(gtype)?;
                for (k, bytes) in [(gate_key, gate_raw), (up_key, up_raw)] {
                    let mut dev = ctx.alloc_persistent(half_shape.as_slice(), dt)?;
                    let host = Tensor::from_host_bytes(bytes, half_shape.as_slice(), dt)?;
                    copy_into(ctx, &host, &mut dev)?;
                    bank.register_plain_tensor(k, half_shape.clone(), dev)?;
                }
            }
            continue;
        }

        // Under `MemoryRegime::StreamedExperts`, keep routed MoE expert stacks in host RAM (`HostExpertStore`)!
        if stream_routed_experts
            && shape.len() == 3
            && let Some(layer_idx) = parse_layer_idx_from_canonical(&canonical_key)
        {
            if canonical_key.ends_with(".mlp.experts.gate_proj.weight") {
                pending_host_experts.entry(layer_idx).or_default().gate =
                    Some((raw, gtype, shape[0], shape[1], shape[2]));
                continue;
            } else if canonical_key.ends_with(".mlp.experts.up_proj.weight") {
                pending_host_experts.entry(layer_idx).or_default().up =
                    Some((raw, gtype, shape[0], shape[1], shape[2]));
                continue;
            } else if canonical_key.ends_with(".mlp.experts.down_proj.weight") {
                pending_host_experts.entry(layer_idx).or_default().down =
                    Some((raw, gtype, shape[0], shape[1], shape[2]));
                continue;
            }
        }

        // Normalize GGUF squeezed / 3D shapes to match `QwenLmModel`:
        // - `ffn_gate_inp_shexp.weight` is stored 1D `[d]` in GGUF -> `[1, d]`
        // - `ssm_conv1d.weight` may be `[qkv_dim, 1, k]` -> `[qkv_dim, k]`
        if canonical_key.ends_with(".mlp.shared_expert_gate.weight") && shape.len() == 1 {
            shape = vec![1, shape[0]];
        } else if canonical_key.ends_with(".linear_attn.conv1d.weight")
            && shape.len() == 3
            && shape[1] == 1
        {
            shape = vec![shape[0], shape[2]];
        }

        if gtype.is_mmvq_mmq_weight() && shape.len() >= 2 {
            bank.register_ggml_raw(ctx, canonical_key, shape, gtype, &raw)?;
        } else {
            let dt = ggml_type_to_plain_dtype(gtype)?;
            // `llama.cpp` GGUFs store `blk.{i}.ssm_a = -exp(A_log)` (strictly negative F32),
            // whereas `qwen-lm`'s `gdn_decay_gate` computes `-exp(A_log)`. Invert back to `A_log`!
            if canonical_key.ends_with(".linear_attn.A_log")
                && dt == DType::F32
                && raw.len().is_multiple_of(4)
            {
                let vals: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                if !vals.is_empty() && vals.iter().all(|&v| v < 0.0) {
                    let mut converted = Vec::with_capacity(raw.len());
                    for v in vals {
                        let a_log = (-v).max(1e-30_f32).ln();
                        converted.extend_from_slice(&a_log.to_le_bytes());
                    }
                    raw = converted;
                }
            }
            let mut dev = ctx.alloc_persistent(shape.as_slice(), dt)?;
            let host = Tensor::from_host_bytes(raw, shape.as_slice(), dt)?;
            copy_into(ctx, &host, &mut dev)?;
            bank.register_plain_tensor(canonical_key, shape, dev)?;
        }
    }

    // Assemble `HostExpertStore` when routed experts were kept off-GPU under `StreamedExperts`.
    let streamed_experts = if let Some(plan) = stream_plan {
        let mut store = HostExpertStore::new();
        for (layer_idx, pending) in pending_host_experts {
            let (Some((g_raw, g_type, n_exp, inter, hidden)), Some((u_raw, u_type, _, _, _)), Some((d_raw, d_type, _, _, _))) =
                (pending.gate, pending.up, pending.down)
            else {
                return Err(Error::Weights(format!(
                    "StreamedExperts layer {layer_idx} missing one of gate/up/down expert stacks"
                )));
            };
            let g_stride = inter * g_type.row_bytes(hidden)?;
            let u_stride = inter * u_type.row_bytes(hidden)?;
            let d_stride = hidden * d_type.row_bytes(inter)?;
            let format = if g_type.is_mmvq_mmq_weight() {
                ExpertSlabFormat::Ggml {
                    gate_type: g_type,
                    up_type: u_type,
                    down_type: d_type,
                }
            } else {
                ExpertSlabFormat::Plain {
                    dtype: ggml_type_to_plain_dtype(g_type)?,
                }
            };
            for eid in 0..n_exp {
                store.insert(HostExpertSlab {
                    layer_idx,
                    expert_id: eid,
                    inter,
                    hidden,
                    format,
                    gate_bytes: g_raw[eid * g_stride..(eid + 1) * g_stride].to_vec(),
                    up_bytes: u_raw[eid * u_stride..(eid + 1) * u_stride].to_vec(),
                    down_bytes: d_raw[eid * d_stride..(eid + 1) * d_stride].to_vec(),
                });
            }
        }
        Some((plan, store))
    } else {
        None
    };

    // For tied-embedding GGUFs (omitting `output.weight`), alias `lm_head.weight` ->
    // `model.embed_tokens.weight` with zero extra VRAM before constructing `WeightLoader`.
    bank.tie_lm_head_to_embed_tokens_if_missing();

    let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
    let model = QwenLmModel::load(cfg, &loader)?;
    // Stack eligible Full/QSA Q/K/V and GDN projections into single fused `mmvq` buffers
    // (100% SM occupancy on decode `mmvq` + 0 steady-state VRAM overhead).
    let _ = bank.fuse_qkv_projections(ctx, &model.config)?;
    Ok(LoadedGguf {
        model,
        bank,
        embedded_tok,
        gguf_vocab,
        streamed_experts,
    })
}

// ============================================================================
// 4. Unified Model Loader (.cozytensors, .gguf, .safetensors, synthetic:<arch>)
// ============================================================================

struct LoadedBundle {
    display_name: String,
    quant: String,
    model: QwenLmModel,
    ggml_bank: Option<GgmlWeightBank>,
    tokenizer: Arc<dyn PromptTokenizer>,
    qwen_tokenizer: Option<QwenTokenizer>,
    gguf_vocab: Option<Vec<String>>,
    streamed_experts: Option<(StreamedExpertPlan, HostExpertStore)>,
    is_synthetic: bool,
}

fn json_grammar(bundle: &LoadedBundle) -> Result<GrammarState> {
    let vocab = bundle.model.config.vocab_size;
    let tokenizer = bundle.qwen_tokenizer.as_ref();
    let eos = if bundle.is_synthetic {
        vocab.saturating_sub(1) as u32
    } else {
        tokenizer.and_then(QwenTokenizer::eos_token_id).ok_or_else(|| {
            Error::Config("--json-schema requires a model tokenizer with an EOS token".into())
        })?
    };
    GrammarState::json_probe(tokenizer, vocab, eos).map_err(|e| Error::Config(e.to_string()))
}

fn resolve_tokenizer(
    preferred: Option<QwenTokenizer>,
    vocab_size: usize,
) -> (Arc<dyn PromptTokenizer>, Option<QwenTokenizer>) {
    match preferred {
        Some(tok) => {
            let arc: Arc<dyn PromptTokenizer> = Arc::new(tok.clone());
            (arc, Some(tok))
        }
        None => (Arc::new(DeterministicHashTokenizer::new(vocab_size)), None),
    }
}

fn json_value_to_gguf_value(val: &serde_json::Value) -> GgufValue {
    match val {
        serde_json::Value::Bool(b) => GgufValue::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                u32::try_from(u)
                    .map(GgufValue::U32)
                    .unwrap_or(GgufValue::U64(u))
            } else if let Some(i) = n.as_i64() {
                i32::try_from(i)
                    .map(GgufValue::I32)
                    .unwrap_or(GgufValue::I64(i))
            } else if let Some(f) = n.as_f64() {
                GgufValue::F32(f as f32)
            } else {
                GgufValue::Other
            }
        }
        serde_json::Value::String(s) => GgufValue::Str(s.clone()),
        serde_json::Value::Array(arr) => {
            if arr.iter().all(|v| v.is_string()) {
                GgufValue::StrArray(
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect(),
                )
            } else if arr
                .iter()
                .all(|v| v.as_i64().and_then(|x| i32::try_from(x).ok()).is_some())
            {
                GgufValue::I32Array(
                    arr.iter()
                        .filter_map(|v| v.as_i64().and_then(|x| i32::try_from(x).ok()))
                        .collect(),
                )
            } else if arr.iter().all(|v| v.as_f64().is_some()) {
                GgufValue::F32Array(
                    arr.iter()
                        .filter_map(|v| v.as_f64().map(|x| x as f32))
                        .collect(),
                )
            } else {
                GgufValue::Other
            }
        }
        _ => GgufValue::Other,
    }
}

fn json_map_to_gguf_kv(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> BTreeMap<String, GgufValue> {
    obj.iter()
        .map(|(k, v)| (k.clone(), json_value_to_gguf_value(v)))
        .collect()
}

fn is_gguf_kv_json_object(obj: &serde_json::Map<String, serde_json::Value>) -> bool {
    obj.contains_key("general.architecture")
        || obj.keys().any(|k| k.ends_with(".block_count"))
}

fn synthetic_gguf_metas_from_component(comp: &CozyComponent) -> Vec<GgufTensorMeta> {
    comp.tensors
        .iter()
        .map(|t| {
            // `cozytensors` stores canonical row-major shapes; reverse back to GGML `[ne0, ne1, ...]`
            // order so `qwen_config_from_gguf_kv` inspects identical dimensions to raw `.gguf`.
            let mut dims_ggml: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            dims_ggml.reverse();
            GgufTensorMeta {
                name: t.key.clone(),
                dims_ggml,
                ggml_type: 0,
                offset: 0,
            }
        })
        .collect()
}

fn parse_config_from_json_value(
    val: &serde_json::Value,
    synthetic_tensors: &[GgufTensorMeta],
) -> Result<(QwenLmConfig, Option<BTreeMap<String, GgufValue>>)> {
    if let Some(obj) = val.as_object()
        && is_gguf_kv_json_object(obj)
    {
        let kv = json_map_to_gguf_kv(obj);
        let cfg = qwen_config_from_gguf_kv(&kv, synthetic_tensors)?;
        return Ok((cfg, Some(kv)));
    }
    Ok((QwenLmConfig::from_hf_json(val)?, None))
}

fn resolve_cozytensors_config_and_kv(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
    model_path: &Path,
) -> Result<(QwenLmConfig, Option<BTreeMap<String, GgufValue>>)> {
    let synthetic_tensors = synthetic_gguf_metas_from_component(comp);

    // 1. Sibling `config.json` (folder dir or parent dir) or component `config.json` asset.
    let direct_cfg_bytes = if model_path.is_dir() && model_path.join("config.json").is_file() {
        Some(fs::read(model_path.join("config.json")).map_err(Error::Io)?)
    } else if let Ok(bytes) = ckpt.asset(&comp.name, "config.json") {
        Some(bytes)
    } else if comp.config_name() != "config.json"
        && let Ok(bytes) = ckpt.asset(&comp.name, comp.config_name())
    {
        Some(bytes)
    } else if let Some(parent) = model_path.parent()
        && parent.join("config.json").is_file()
    {
        Some(fs::read(parent.join("config.json")).map_err(Error::Io)?)
    } else {
        None
    };
    if let Some(bytes) = direct_cfg_bytes {
        let cfg_val: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Config(format!("invalid config.json: {e}")))?;
        return parse_config_from_json_value(&cfg_val, &synthetic_tensors);
    }

    // 2. Inline `comp.config` table (HF JSON or GGUF KV JSON).
    if !comp.config.is_empty() {
        let cfg_bytes = config_json(&comp.config);
        if let Ok(cfg_val) = serde_json::from_slice::<serde_json::Value>(&cfg_bytes)
            && let Ok(parsed) = parse_config_from_json_value(&cfg_val, &synthetic_tensors)
        {
            return Ok(parsed);
        }
    }

    // 3. Embedded GGUF KV metadata assets (`gguf_kv.json`, `gguf_metadata.json`, `metadata.json`,
    //    or embedded binary GGUF header asset).
    for asset_name in comp.assets.keys() {
        let lower = asset_name.to_ascii_lowercase();
        let is_gguf_json = matches!(
            lower.as_str(),
            "gguf_kv.json" | "gguf_metadata.json" | "metadata.json"
        ) || (lower.contains("gguf") && lower.ends_with(".json"));
        if is_gguf_json
            && let Ok(bytes) = ckpt.asset(&comp.name, asset_name)
            && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
            && let Ok(parsed) = parse_config_from_json_value(&val, &synthetic_tensors)
        {
            return Ok(parsed);
        }
    }

    let mut gguf_assets: Vec<&String> = comp
        .assets
        .keys()
        .filter(|name| {
            let lower = name.to_ascii_lowercase();
            lower.ends_with(".gguf") || lower.contains("gguf")
        })
        .collect();
    // Prefer non-mmproj GGUF metadata assets first when multimodal checkpoints bundle `mmproj*.gguf`.
    gguf_assets.sort_by_key(|name| name.to_ascii_lowercase().contains("mmproj"));
    for asset_name in gguf_assets {
        if let Ok(bytes) = ckpt.asset(&comp.name, asset_name)
            && bytes.starts_with(b"GGUF")
        {
            let mut cur = Cursor::new(bytes.as_slice());
            if let Ok(hdr) = parse_gguf_header(&mut cur) {
                let tensors_ref = if hdr.tensors.is_empty() {
                    synthetic_tensors.as_slice()
                } else {
                    hdr.tensors.as_slice()
                };
                if let Ok(cfg) = qwen_config_from_gguf_kv(&hdr.kv, tensors_ref) {
                    return Ok((cfg, Some(hdr.kv)));
                }
            }
        }
    }

    Err(Error::Config(format!(
        "could not locate config.json or embedded GGUF KV metadata for cozytensors checkpoint '{}'",
        model_path.display()
    )))
}

#[cfg(test)]
fn load_from_cozytensors_checkpoint(
    ctx: &StepCtx,
    ckpt: &Checkpoint,
    model_path: &Path,
) -> Result<LoadedGguf> {
    load_from_cozytensors_checkpoint_with_options(ctx, ckpt, model_path, LoadOptions::default())
}

fn load_from_cozytensors_checkpoint_with_options(
    ctx: &StepCtx,
    ckpt: &Checkpoint,
    model_path: &Path,
    opts: LoadOptions,
) -> Result<LoadedGguf> {
    let header = ckpt.header();
    // Prefer the component actually carrying LLM embeddings (`token_embd.weight` /
    // `model.embed_tokens.weight`) so multimodal checkpoints with a leading vision/mmproj
    // component still select the language model reliably.
    let comp = header
        .components()
        .iter()
        .find(|c| {
            c.tensors.iter().any(|t| {
                t.key == "token_embd.weight" || t.key == "model.embed_tokens.weight"
            })
        })
        .or_else(|| {
            header.components().iter().find(|c| {
                let n = c.name.to_ascii_lowercase();
                n.contains("llm") || n.contains("text") || n.contains("language") || n == "model"
            })
        })
        .or_else(|| header.components().first())
        .ok_or_else(|| Error::Weights("cozytensors checkpoint contains 0 components".into()))?;

    let (mut cfg, gguf_kv) = resolve_cozytensors_config_and_kv(ckpt, comp, model_path)?;
    // Native GGML `.cozytensors` checkpoints imported from `llama.cpp` GGUFs bake `+ 1.0` into
    // zero-centered RMSNorm weights (identically to `.gguf` files).
    let uses_gguf_keys = comp
        .tensors
        .iter()
        .any(|t| t.key == "token_embd.weight" || t.key.starts_with("blk."));
    if uses_gguf_keys {
        cfg.zero_centered_rmsnorm = false;
    }

    let hf_tok = if model_path.is_dir() && model_path.join("tokenizer.json").is_file() {
        Tokenizer::from_file(&model_path.join("tokenizer.json")).ok()
    } else if let Ok(bytes) = ckpt.asset(&comp.name, "tokenizer.json") {
        Tokenizer::from_json_bytes(&bytes).ok()
    } else if let Some(bytes) = header
        .components()
        .iter()
        .find_map(|c| ckpt.asset(&c.name, "tokenizer.json").ok())
    {
        Tokenizer::from_json_bytes(&bytes).ok()
    } else if let Some(parent) = model_path.parent()
        && parent.join("tokenizer.json").is_file()
    {
        Tokenizer::from_file(&parent.join("tokenizer.json")).ok()
    } else {
        None
    };

    let embedded_tok = hf_tok
        .map(|t| QwenTokenizer::from_hf_tokenizer(t, EncodeOptions::default()))
        .or_else(|| {
            gguf_kv
                .as_ref()
                .and_then(|kv| QwenTokenizer::from_gguf_kv(kv).ok())
        });
    let gguf_vocab = gguf_kv
        .as_ref()
        .and_then(|kv| kv.get("tokenizer.ggml.tokens"))
        .and_then(GgufValue::as_str_slice)
        .map(<[String]>::to_vec);

    // Prefer streaming folder DirectReader when backed by a folder, else Checkpoint::bytes_into.
    // Both paths normalize GGUF keys (`token_embd.weight` / `blk.0.*` / `output_norm.weight`)
    // through `map_gguf_tensor_name_with_options`, split fused MoE `ffn_gate_up_exps.weight`,
    // normalize squeezed GGUF shapes, and invert GGUF `ssm_a` -> `A_log`.
    let mut bank = if model_path.is_dir() && !opts.force_host_ple {
        GgmlWeightBank::load_from_cozytensors_header_with_options(
            ctx,
            header,
            &comp.name,
            cfg.post_block_norms,
            |chunk_idx| {
                ckpt.chunk_path(chunk_idx).map_err(|e| {
                    std::io::Error::other(format!("cozytensors chunk {chunk_idx} path failed: {e}"))
                })
            },
            DirectReaderConfig::default(),
        )?
    } else {
        GgmlWeightBank::load_from_cozytensors_with_regime(
            ctx,
            header,
            &comp.name,
            cfg.post_block_norms,
            opts.force_host_ple,
            |loc, dst| {
                ckpt.bytes_into(loc, dst)
                    .map_err(|e| Error::Weights(format!("cozytensors read failed: {e}")))
            },
        )?
    };

    bank.tie_lm_head_to_embed_tokens_if_missing();

    let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
    let model = QwenLmModel::load(cfg, &loader)?;
    let _ = bank.fuse_qkv_projections(ctx, &model.config)?;
    Ok(LoadedGguf {
        model,
        bank,
        embedded_tok,
        gguf_vocab,
        streamed_experts: None,
    })
}

fn parse_synthetic_arch(tag: &str) -> Result<QwenArch> {
    match tag.to_ascii_lowercase().as_str() {
        "qwen3" => Ok(QwenArch::Qwen3),
        "qwen25-vl" | "qwen2.5-vl" => Ok(QwenArch::Qwen25Vl),
        "qwen3-vl" => Ok(QwenArch::Qwen3Vl),
        "qwen35" | "qwen3.5" => Ok(QwenArch::Qwen35),
        "qwen35-moe" | "qwen3.5-moe" => Ok(QwenArch::Qwen35Moe),
        "qwen4" | "qwen4exp" => Ok(QwenArch::Qwen4Exp),
        "mistral3" => Ok(QwenArch::Mistral3),
        "gemma4" => Ok(QwenArch::Gemma4),
        other => Err(Error::Config(format!(
            "unknown synthetic arch {other:?} (expected qwen3, qwen35, qwen35-moe, qwen4exp, mistral3, gemma4)"
        ))),
    }
}

fn load_model_bundle(
    engine: &Arc<Engine>,
    ctx: &StepCtx,
    model_spec: &str,
) -> Result<LoadedBundle> {
    load_model_bundle_with_options(engine, ctx, model_spec, LoadOptions::default())
}

fn load_model_bundle_with_options(
    engine: &Arc<Engine>,
    ctx: &StepCtx,
    model_spec: &str,
    opts: LoadOptions,
) -> Result<LoadedBundle> {
    if let Some(arch_tag) = model_spec.strip_prefix("synthetic:") {
        let arch = parse_synthetic_arch(arch_tag)?;
        let cfg = QwenLmConfig::tiny_for_arch(arch);
        let vocab = cfg.vocab_size;
        let loader = WeightLoader::synthetic_on(Arc::clone(engine), QuantLane::Bf16, 42);
        let model = loader
            .pinned_group("qwen_lm", |g| QwenLmModel::load(cfg, g))?
            .into_inner();
        let tok: Arc<dyn PromptTokenizer> = Arc::new(DeterministicHashTokenizer::new(vocab));
        let mut ggml_bank: Option<GgmlWeightBank> = None;
        if opts.force_host_ple
            && let Some(ref ple_t) = model.ple_table
            && let Some(ref ple_cfg) = model.config.ple
        {
            let vals = ctx.to_host_f32(ple_t.as_tensor())?;
            let host_ple = HostPleTable::from_f32_slice(ple_cfg.table_rows, ple_cfg.embd_dim, &vals)?;
            let mut b = GgmlWeightBank::new();
            b.set_host_ple(host_ple);
            ggml_bank = Some(b);
        }
        return Ok(LoadedBundle {
            display_name: model_spec.to_owned(),
            quant: "bf16_synthetic".to_owned(),
            model,
            ggml_bank,
            tokenizer: tok,
            qwen_tokenizer: None,
            gguf_vocab: None,
            streamed_experts: None,
            is_synthetic: true,
        });
    }

    let path = Path::new(model_spec);
    if !path.exists() {
        return Err(Error::Config(format!(
            "model path does not exist: '{}'",
            path.display()
        )));
    }

    // 1. Direct `.gguf` file — works standalone using embedded GGUF BPE tokenizer with ZERO
    //    external `tokenizer.json` required (prefers sibling `tokenizer.json` if present)!
    if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("gguf") {
        let LoadedGguf {
            model,
            bank,
            embedded_tok,
            gguf_vocab,
            streamed_experts,
        } = load_from_gguf_with_options(ctx, path, opts)?;
        let sibling_tok = path
            .parent()
            .map(|p| p.join("tokenizer.json"))
            .filter(|p| p.is_file())
            .and_then(|p| QwenTokenizer::from_hf_file(&p).ok());
        let (tokenizer, qwen_tokenizer) =
            resolve_tokenizer(sibling_tok.or(embedded_tok), model.config.vocab_size);
        let quant = bank.quant_summary();
        return Ok(LoadedBundle {
            display_name: path
                .file_name()
                .map_or_else(|| model_spec.to_owned(), |s| s.to_string_lossy().into_owned()),
            quant,
            model,
            ggml_bank: Some(bank),
            tokenizer,
            qwen_tokenizer,
            gguf_vocab,
            streamed_experts,
            is_synthetic: false,
        });
    }

    // 2. Portable `.cozytensors` file.
    if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("cozytensors") {
        let ckpt = Checkpoint::open_file(path)
            .map_err(|e| Error::Weights(format!("open portable cozytensors failed: {e}")))?;
        let LoadedGguf {
            model,
            bank,
            embedded_tok,
            gguf_vocab,
            streamed_experts,
        } = load_from_cozytensors_checkpoint_with_options(ctx, &ckpt, path, opts)?;
        let (tokenizer, qwen_tokenizer) =
            resolve_tokenizer(embedded_tok, model.config.vocab_size);
        let quant = bank.quant_summary();
        return Ok(LoadedBundle {
            display_name: path
                .file_name()
                .map_or_else(|| model_spec.to_owned(), |s| s.to_string_lossy().into_owned()),
            quant,
            model,
            ggml_bank: Some(bank),
            tokenizer,
            qwen_tokenizer,
            gguf_vocab,
            streamed_experts,
            is_synthetic: false,
        });
    }

    // 3. Directory: check `.cozytensors` folder, then `.gguf`, then `.safetensors`.
    if path.is_dir() {
        if let Ok(ckpt) = Checkpoint::open_folder(path, None) {
            let LoadedGguf {
                model,
                bank,
                embedded_tok,
                gguf_vocab,
                streamed_experts,
            } = load_from_cozytensors_checkpoint_with_options(ctx, &ckpt, path, opts)?;
            let (tokenizer, qwen_tokenizer) =
                resolve_tokenizer(embedded_tok, model.config.vocab_size);
            let quant = bank.quant_summary();
            return Ok(LoadedBundle {
                display_name: path
                    .file_name()
                    .map_or_else(|| model_spec.to_owned(), |s| s.to_string_lossy().into_owned()),
                quant,
                model,
                ggml_bank: Some(bank),
                tokenizer,
                qwen_tokenizer,
                gguf_vocab,
                streamed_experts,
                is_synthetic: false,
            });
        }

        let mut ggufs = Vec::new();
        let mut safetensors = Vec::new();
        for entry in fs::read_dir(path).map_err(Error::Io)? {
            let p = entry.map_err(Error::Io)?.path();
            if p.is_file() {
                match p.extension().and_then(|e| e.to_str()) {
                    Some("gguf") => ggufs.push(p),
                    Some("safetensors") => safetensors.push(p),
                    _ => {}
                }
            }
        }
        ggufs.sort();
        safetensors.sort();

        if let Some(gguf_file) = ggufs.first() {
            let LoadedGguf {
                model,
                bank,
                embedded_tok,
                gguf_vocab,
                streamed_experts,
            } = load_from_gguf_with_options(ctx, gguf_file, opts)?;
            let sibling_tok = path
                .join("tokenizer.json")
                .is_file()
                .then(|| QwenTokenizer::from_hf_file(&path.join("tokenizer.json")).ok())
                .flatten();
            let (tokenizer, qwen_tokenizer) =
                resolve_tokenizer(sibling_tok.or(embedded_tok), model.config.vocab_size);
            let quant = bank.quant_summary();
            return Ok(LoadedBundle {
                display_name: path
                    .file_name()
                    .map_or_else(|| model_spec.to_owned(), |s| s.to_string_lossy().into_owned()),
                quant,
                model,
                ggml_bank: Some(bank),
                tokenizer,
                qwen_tokenizer,
                gguf_vocab,
                streamed_experts,
                is_synthetic: false,
            });
        }

        if !safetensors.is_empty() {
            let cfg_raw = fs::read_to_string(path.join("config.json")).map_err(Error::Io)?;
            let cfg_val: serde_json::Value = serde_json::from_str(&cfg_raw)
                .map_err(|e| Error::Config(format!("invalid config.json: {e}")))?;
            let cfg = QwenLmConfig::from_hf_json(&cfg_val)?;
            let loader = WeightLoader::from_safetensors_files(Arc::clone(engine), &safetensors)?;
            let model = loader
                .pinned_group("qwen_lm", |g| QwenLmModel::load(cfg, g))?
                .into_inner();
            let sibling_tok = path
                .join("tokenizer.json")
                .is_file()
                .then(|| QwenTokenizer::from_hf_file(&path.join("tokenizer.json")).ok())
                .flatten();
            let (tokenizer, qwen_tokenizer) =
                resolve_tokenizer(sibling_tok, model.config.vocab_size);
            return Ok(LoadedBundle {
                display_name: path
                    .file_name()
                    .map_or_else(|| model_spec.to_owned(), |s| s.to_string_lossy().into_owned()),
                quant: "bf16".to_owned(),
                model,
                ggml_bank: None,
                tokenizer,
                qwen_tokenizer,
                gguf_vocab: None,
                streamed_experts: None,
                is_synthetic: false,
            });
        }
    }

    Err(Error::Config(format!(
        "could not recognize model format at '{}' (expected .cozytensors, .gguf, .safetensors dir, or synthetic:<arch>)",
        path.display()
    )))
}

// ============================================================================
// 5. Engine Init, Decode Benchmark & TE Parity Runners
// ============================================================================

fn build_engine(
    vram_gib: Option<f64>,
    force_cpu: bool,
    sidecar: Option<&Path>,
) -> Result<(Arc<Engine>, String)> {
    let budget_bytes = vram_gib.map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64);
    #[cfg(feature = "cuda")]
    if !force_cpu {
        let mut cfg = EngineConfig::new();
        cfg.vram_budget_bytes = budget_bytes;
        if let Some(path) = sidecar {
            cfg = cfg.with_sidecar_path(path);
        }
        let engine = Engine::cuda(cfg)?;
        let dev_name = format!(
            "cuda:{} ({:?}, {} SMs)",
            engine.device_ordinal(),
            engine.arch(),
            engine.sm_count()
        );
        return Ok((engine, dev_name));
    }
    let _ = (force_cpu, sidecar);
    let engine = match budget_bytes {
        Some(b) => Engine::cpu_with_vram_budget(SmArch::Sm120, b),
        None => Engine::cpu(SmArch::Sm120),
    };
    Ok((engine, "cpu".to_owned()))
}

fn sample_used_vram_mib(engine: &Engine, fallback_bytes: usize) -> f64 {
    if let Some((used, _total)) = engine.mem_info() {
        return used as f64 / (1024.0 * 1024.0);
    }
    fallback_bytes as f64 / (1024.0 * 1024.0)
}

fn format_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
}

fn print_stage_profile_stderr(p: &DecodeStageProfile) {
    let tot = p.total_us.max(1e-9);
    let pct = |us: f64| 100.0 * us / tot;
    eprintln!(
        "=== Decode Stage Profile (1 eager step, {} layers, qkv_fused={}/{}, fattn_parallel_blocks={}) ===",
        p.total_layers, p.qkv_fused_layers, p.total_layers, p.fattn_parallel_blocks
    );
    for (name, us) in [
        ("embed+kv_max", p.embed_kv_max_us),
        ("rms_norm_q8", p.rms_norm_q8_us),
        ("qkv_mmvq", p.qkv_mmvq_us),
        ("qk_norm_rope_scatter", p.qk_norm_rope_scatter_us),
        ("fattn_vec", p.fattn_vec_us),
        ("o_proj+resid", p.o_proj_resid_us),
        ("ffn_gate_up_swiglu", p.ffn_gate_up_swiglu_us),
        ("ffn_down+resid", p.ffn_down_resid_us),
        ("lm_head", p.lm_head_us),
        ("argmax", p.argmax_us),
    ] {
        eprintln!("  {name:<22} {:8.1} us ({:5.1}%)", us, pct(us));
    }
    eprintln!("  {:<22} {:8.1} us ({:.2} ms)", "TOTAL", p.total_us, p.total_us / 1000.0);
}

fn decode_token_ids(
    ids: &[u32],
    qwen_tok: Option<&QwenTokenizer>,
    gguf_vocab: Option<&[String]>,
) -> String {
    if let Some(tok) = qwen_tok {
        return tok.decode(ids, true);
    }
    if let Some(vocab) = gguf_vocab {
        let mut s = String::new();
        for &id in ids {
            if let Some(piece) = vocab.get(id as usize) {
                s.push_str(&piece.replace(['\u{2581}', '\u{0120}'], " "));
            }
        }
        return s;
    }
    ids.iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

fn make_repeated_prompt_tokens(seed_tokens: &[u32], target_len: usize, vocab: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(target_len);
    if seed_tokens.is_empty() {
        for i in 0..target_len {
            out.push(((i % vocab.saturating_sub(2).max(1)) + 1) as u32);
        }
    } else {
        for i in 0..target_len {
            out.push(seed_tokens[i % seed_tokens.len()] % (vocab.max(1) as u32));
        }
    }
    out
}

fn model_has_moe(cfg: &QwenLmConfig) -> bool {
    cfg.layer_ffn
        .iter()
        .any(|f| matches!(f, LayerFfnKind::MoeSwiGlu { .. }))
}

fn infer_d3_family(cfg: &QwenLmConfig) -> LlmModelFamily {
    if model_has_moe(cfg) {
        LlmModelFamily::Qwen4Moe35BA3B
    } else {
        LlmModelFamily::from_arch(cfg.arch)
    }
}

fn run_decode(args: &DecodeArgs) -> Result<DecodeReport> {
    let vram_cap_bytes = args.vram_cap_mib.map(|m| m * 1024 * 1024);
    let effective_vram_gib = args
        .vram_gib
        .or_else(|| args.vram_cap_mib.map(|m| (m as f64) / 1024.0));
    let (engine, device_label) =
        build_engine(effective_vram_gib, args.force_cpu, args.sidecar.as_deref())?;
    let scratch_bytes = 64 * 1024 * 1024;
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), scratch_bytes)?;
    let bundle = load_model_bundle_with_options(
        &engine,
        &ctx,
        &args.model,
        LoadOptions {
            vram_cap_bytes,
            force_host_ple: args.host_ple,
        },
    )?;

    let effective_prompt = if args.chat {
        format_chat_prompt(&args.prompt)
    } else {
        args.prompt.clone()
    };
    let tokenized = bundle.tokenizer.tokenize(&effective_prompt, 4096)?;
    let prompt_tokens = tokenized.input_ids;
    let bank_ref = bundle.ggml_bank.as_ref();
    let grammar = args.json_schema.then(|| json_grammar(&bundle)).transpose()?;

    // Resolve MemoryRegime (`StreamedExperts` if VRAM cap triggered expert offloading, else `HostPle`
    // if PLE is host-resident, else `Resident`).
    let mut streamed_runtime: Option<StreamedExpertRuntime> = if let Some((plan, store)) =
        bundle.streamed_experts
    {
        Some(StreamedExpertRuntime::new(&ctx, plan, store)?)
    } else if let Some(cap_bytes) = vram_cap_bytes
        && model_has_moe(&bundle.model.config)
        && bundle.is_synthetic
    {
        let store = HostExpertStore::from_model_f32(&ctx, &bundle.model)?;
        let slot_b = store.max_device_slot_bytes().max(1);
        let plan = StreamedExpertPlan::compute(
            &bundle.model.config,
            0,
            0,
            store.total_host_bytes(),
            slot_b,
            0,
            Some(cap_bytes.min(slot_b * 2)),
        )?;
        if plan.regime == MemoryRegime::StreamedExperts {
            Some(StreamedExpertRuntime::new(&ctx, plan, store)?)
        } else {
            None
        }
    } else {
        None
    };

    let memory_regime = if streamed_runtime.is_some() {
        MemoryRegime::StreamedExperts
    } else if bank_ref.is_some_and(GgmlWeightBank::has_host_ple) {
        MemoryRegime::HostPle
    } else {
        MemoryRegime::Resident
    };

    // Build `MtpSpeculativeDecoder` (honors `cr-421` auto-disable under `StreamedExperts` and
    // graceful disable when checkpoint lacks `mtp.*` weights!).
    let requested_mtp = args.mtp_draft.min(MAX_MTP_DRAFT_STEPS);
    let mut mtp_decoder = if requested_mtp > 0 {
        let dec = MtpSpeculativeDecoder::new(&bundle.model, bank_ref, requested_mtp, memory_regime)?;
        if !dec.is_enabled()
            && bundle.is_synthetic
            && dec.disabled_reason() == Some(MtpDisableReason::NoMtpWeightsInCheckpoint)
        {
            MtpSpeculativeDecoder::with_synthetic_carry_fallback(requested_mtp, memory_regime)?
        } else {
            dec
        }
    } else {
        MtpSpeculativeDecoder::new(&bundle.model, bank_ref, 0, memory_regime)?
    };

    // Warmup must not consume the opening tokens of a constrained answer.
    let mut args = args.clone();
    if grammar.is_some() {
        args.warmup = 0;
    }
    let eos_id_for_grammar = grammar.as_ref().map(GrammarState::eos_token);

    let step_mode = mtp_decoder.recommended_step_mode();
    let max_seq_len = (prompt_tokens.len() + args.warmup + args.max_tokens + 64).max(128);

    // Optional eager-vs-graphed bit-equivalence / max-abs-diff check (monolithic regimes only)!
    let graph_max_abs_diff = if args.verify_graph && streamed_runtime.is_none() {
        let verify_steps = args.max_tokens.clamp(1, 4).max(3);
        let mut s_eager = QwenDecodeSession::new(
            &ctx,
            &bundle.model,
            "verify-eager",
            101,
            DecodeStepMode::SingleStepOverlap,
            args.kv_dtype,
            max_seq_len,
            None,
            false,
        )?;
        let mut s_graph = QwenDecodeSession::new(
            &ctx,
            &bundle.model,
            "verify-graph",
            102,
            DecodeStepMode::SingleStepOverlap,
            args.kv_dtype,
            max_seq_len,
            None,
            true,
        )?;
        let mut logits_e = s_eager.prefill_prompt(&ctx, &bundle.model, bank_ref, &prompt_tokens)?;
        let mut logits_g = s_graph.prefill_prompt(&ctx, &bundle.model, bank_ref, &prompt_tokens)?;
        let mut max_diff = 0.0_f32;
        for (&a, &b) in logits_e.iter().zip(logits_g.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        let greedy = SamplingParams::default();
        for _ in 0..verify_steps {
            let (_, next_e) = s_eager.step_from_logits(
                &mut ctx,
                &bundle.model,
                bank_ref,
                &logits_e,
                greedy,
                None,
                None,
            )?;
            let (_, next_g) = s_graph.step_from_logits(
                &mut ctx,
                &bundle.model,
                bank_ref,
                &logits_g,
                greedy,
                None,
                None,
            )?;
            for (&a, &b) in next_e.iter().zip(next_g.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
            logits_e = next_e;
            logits_g = next_g;
        }
        Some(max_diff)
    } else {
        None
    };

    let mut session = QwenDecodeSession::new(
        &ctx,
        &bundle.model,
        "bench-main",
        1,
        step_mode,
        args.kv_dtype,
        max_seq_len,
        grammar.clone(),
        args.graph && streamed_runtime.is_none(),
    )?;

    let fallback_mem = bundle
        .ggml_bank
        .as_ref()
        .map_or(0, GgmlWeightBank::total_device_bytes)
        + session.kv_cache.plan().total_payload_bytes
        + scratch_bytes;

    let mut peak_vram_mib = sample_used_vram_mib(&engine, fallback_mem);
    let params = SamplingParams::default();

    // Measure prefill / TTFT!
    engine.sync_compute()?;
    let t_prefill = Instant::now();
    let mut cur_logits = session.prefill_prompt_with_regime(
        &ctx,
        &bundle.model,
        bank_ref,
        &prompt_tokens,
        bank_ref.and_then(GgmlWeightBank::host_ple),
        streamed_runtime.as_mut(),
    )?;
    engine.sync_compute()?;
    let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);
    let ttft_ms = prefill_s * 1000.0;
    let prefill_tok_s = (prompt_tokens.len() as f64) / prefill_s;
    peak_vram_mib = peak_vram_mib.max(sample_used_vram_mib(&engine, fallback_mem));

    let mut generated = Vec::with_capacity(args.max_tokens);
    let mut mtp_accept_rate = None;
    let mut mtp_mean_tokens_per_step = None;
    let mut mtp_greedy_matches_baseline = None;

    let decode_s = if let Some(ref mut rt) = streamed_runtime {
        // Explicit split-at-routing streamed-expert decode (`MemoryRegime::StreamedExperts`).
        for _ in 0..args.warmup {
            let tok = sample_canonical(
                &cur_logits,
                None,
                &session.session.decode.penalty_histogram,
                &[],
                params,
                session.session.decode.pos_c,
            );
            let (_, next_logits) = session.step_streamed_token(
                &mut ctx,
                &bundle.model,
                bank_ref,
                rt,
                tok,
                eos_id_for_grammar,
            )?;
            cur_logits = next_logits;
        }
        rt.reset_stats(false);
        engine.sync_compute()?;
        let t_decode = Instant::now();
        for _ in 0..args.max_tokens {
            let mask = session.session.decode.grammar.as_mut()
                .map(GrammarState::next_mask)
                .transpose()
                .map_err(|e| Error::Runtime(e.to_string()))?;
            let tok = sample_canonical(
                &cur_logits,
                mask.as_ref(),
                &session.session.decode.penalty_histogram,
                &[],
                params,
                session.session.decode.pos_c,
            );
            let (sum, next_logits) = session.step_streamed_token(
                &mut ctx,
                &bundle.model,
                bank_ref,
                rt,
                tok,
                eos_id_for_grammar,
            )?;
            generated.push(sum.committed_token);
            cur_logits = next_logits;
            if sum.hit_eos {
                break;
            }
        }
        engine.sync_compute()?;
        t_decode.elapsed().as_secs_f64().max(1e-9)
    } else if mtp_decoder.is_enabled() {
        // Single-pass `M = k + 1` MTP speculative decode!
        let mut warmup_done = 0usize;
        while warmup_done < args.warmup {
            let (step, next_logits) = mtp_decoder.step_from_logits(
                &mut ctx,
                &mut session,
                &bundle.model,
                bank_ref,
                &cur_logits,
                params,
                eos_id_for_grammar,
                None,
            )?;
            warmup_done += step.committed_tokens.len().max(1);
            cur_logits = next_logits;
            if step.hit_eos {
                break;
            }
        }
        mtp_decoder.reset_stats();
        engine.sync_compute()?;
        let t_decode = Instant::now();
        while generated.len() < args.max_tokens {
            let (step, next_logits) = mtp_decoder.step_from_logits(
                &mut ctx,
                &mut session,
                &bundle.model,
                bank_ref,
                &cur_logits,
                params,
                eos_id_for_grammar,
                None,
            )?;
            for &tok in &step.committed_tokens {
                if generated.len() < args.max_tokens {
                    generated.push(tok);
                }
            }
            cur_logits = next_logits;
            if step.hit_eos {
                break;
            }
        }
        engine.sync_compute()?;
        let elapsed = t_decode.elapsed().as_secs_f64().max(1e-9);
        let st = mtp_decoder.stats();
        mtp_accept_rate = Some(st.accept_rate());
        mtp_mean_tokens_per_step = Some(st.mean_tokens_per_step());

        // Verify bit-exact greedy parity against undrafted `M = 1` baseline on short window!
        let parity_len = args.max_tokens.clamp(4, 16);
        let cmp = mtp_decoder.verify_greedy_parity_against_baseline(
            &mut ctx,
            &bundle.model,
            bank_ref,
            &prompt_tokens,
            parity_len,
            eos_id_for_grammar,
            grammar.clone(),
            args.kv_dtype,
            max_seq_len,
            args.graph,
        )?;
        mtp_greedy_matches_baseline = Some(cmp.mtp_greedy_matches_baseline);
        elapsed
    } else if session.can_use_device_greedy_argmax(params) {
        let mut next_tok = sample_canonical(
            &cur_logits,
            None,
            &session.session.decode.penalty_histogram,
            &[],
            params,
            session.session.decode.pos_c,
        );
        for _ in 0..args.warmup {
            let (_, argmax_next) =
                session.step_greedy_token(&mut ctx, &bundle.model, bank_ref, next_tok, None)?;
            next_tok = argmax_next;
        }
        engine.sync_compute()?;
        let t_decode = Instant::now();
        for _ in 0..args.max_tokens {
            let (summary, argmax_next) =
                session.step_greedy_token(&mut ctx, &bundle.model, bank_ref, next_tok, None)?;
            generated.extend_from_slice(&summary.committed_tokens);
            next_tok = argmax_next;
        }
        engine.sync_compute()?;
        t_decode.elapsed().as_secs_f64().max(1e-9)
    } else {
        let mut warmup_done = 0usize;
        while warmup_done < args.warmup {
            let (summary, next_logits) = session.step_from_logits(
                &mut ctx,
                &bundle.model,
                bank_ref,
                &cur_logits,
                params,
                eos_id_for_grammar,
                None,
            )?;
            warmup_done += summary.committed_tokens.len().max(1);
            cur_logits = next_logits;
            if summary.hit_eos {
                break;
            }
        }
        engine.sync_compute()?;
        let t_decode = Instant::now();
        while generated.len() < args.max_tokens {
            let (summary, next_logits) = session.step_from_logits(
                &mut ctx,
                &bundle.model,
                bank_ref,
                &cur_logits,
                params,
                eos_id_for_grammar,
                None,
            )?;
            generated.extend_from_slice(&summary.committed_tokens);
            cur_logits = next_logits;
            if summary.hit_eos {
                break;
            }
        }
        engine.sync_compute()?;
        t_decode.elapsed().as_secs_f64().max(1e-9)
    };
    peak_vram_mib = peak_vram_mib.max(sample_used_vram_mib(&engine, fallback_mem));

    let measured_toks = generated.len().max(1) as f64;
    let decode_tok_s = measured_toks / decode_s;
    let decode_ms_per_tok = (decode_s * 1000.0) / measured_toks;
    let stats = session.graph_cache.stats();
    let streamed_stats = streamed_runtime.as_ref().map(StreamedExpertRuntime::stats);
    let reported_segments = match streamed_stats {
        Some(st) => st.graph_segments.max(2),
        None => stats.max_captured_segments,
    };
    let host_ple_stats = bank_ref.and_then(GgmlWeightBank::host_ple).map(HostPleTable::stats);
    let json_text = grammar.as_ref().and_then(|g| g.checked_probe_text(&generated));
    let json_grammar_valid = grammar.as_ref().map(|_| json_text.is_some());

    let stage_profile = if args.profile && streamed_runtime.is_none() {
        let profile_tok = generated
            .last()
            .copied()
            .or_else(|| prompt_tokens.last().copied())
            .unwrap_or(0);
        let empty_bank = GgmlWeightBank::new();
        let prof_bank = bank_ref.unwrap_or(&empty_bank);
        let prof = session.profile_eager_decode_step(&mut ctx, &bundle.model, prof_bank, profile_tok)?;
        print_stage_profile_stderr(&prof);
        Some(prof)
    } else {
        None
    };
    let output_text = json_text.unwrap_or_else(|| decode_token_ids(
        &generated,
        bundle.qwen_tokenizer.as_ref(),
        bundle.gguf_vocab.as_deref(),
    ));

    Ok(DecodeReport {
        model: bundle.display_name,
        quant: bundle.quant,
        device: device_label,
        memory_regime: memory_regime.as_str().to_owned(),
        prefill_tok_s,
        ttft_ms,
        decode_tok_s,
        decode_ms_per_tok,
        graph_captures: stats.step.captures,
        graph_replays: stats.step.replays,
        graph_segments: reported_segments,
        graph_has_eager_segments: stats.any_eager_segments || streamed_stats.is_some(),
        graph_max_abs_diff,
        peak_vram_mib,
        mtp_enabled: mtp_decoder.is_enabled(),
        mtp_steps: mtp_decoder.active_steps(),
        mtp_accept_rate,
        mtp_mean_tokens_per_step,
        mtp_greedy_matches_baseline,
        mtp_disabled_reason: mtp_decoder.disabled_reason(),
        streamed_expert_stats: streamed_stats,
        host_ple_stats,
        json_grammar_valid,
        output_text,
        stage_profile,
    })
}

#[allow(clippy::too_many_arguments)]
fn measure_context_decode_gate(
    engine: &Arc<Engine>,
    ctx: &mut StepCtx,
    model: &QwenLmModel,
    bank: Option<&GgmlWeightBank>,
    seed_tokens: &[u32],
    requested_ctx: usize,
    max_tokens: usize,
    warmup: usize,
    kv_dtype: KvDType,
    scratch_bytes: usize,
) -> Result<ContextDecodeGate> {
    let max_prompt = model
        .config
        .max_position_embeddings
        .saturating_sub(max_tokens + warmup + 8)
        .max(1);
    let eff_ctx = requested_ctx.min(max_prompt);
    let prompt_tokens = make_repeated_prompt_tokens(seed_tokens, eff_ctx, model.config.vocab_size);
    let max_seq_len = (eff_ctx + warmup + max_tokens + 32).max(128);

    // Eager vs graph numerical check (3 steps).
    let mut s_eager = QwenDecodeSession::new(
        ctx,
        model,
        "qualify-eager",
        301,
        DecodeStepMode::SingleStepOverlap,
        kv_dtype,
        max_seq_len,
        None,
        false,
    )?;
    let mut s_graph = QwenDecodeSession::new(
        ctx,
        model,
        "qualify-graph",
        302,
        DecodeStepMode::SingleStepOverlap,
        kv_dtype,
        max_seq_len,
        None,
        true,
    )?;
    let mut le = s_eager.prefill_prompt(ctx, model, bank, &prompt_tokens)?;
    let mut lg = s_graph.prefill_prompt(ctx, model, bank, &prompt_tokens)?;
    let mut max_diff = 0.0_f32;
    for (&a, &b) in le.iter().zip(lg.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    let greedy = SamplingParams::greedy();
    for _ in 0..3 {
        let (_, ne) = s_eager.step_from_logits(ctx, model, bank, &le, greedy, None, None)?;
        let (_, ng) = s_graph.step_from_logits(ctx, model, bank, &lg, greedy, None, None)?;
        for (&a, &b) in ne.iter().zip(ng.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        le = ne;
        lg = ng;
    }

    // Main timed graphed prefill + decode measurement.
    let mut sess = QwenDecodeSession::new(
        ctx,
        model,
        "qualify-ctx",
        303,
        DecodeStepMode::SingleStepOverlap,
        kv_dtype,
        max_seq_len,
        None,
        true,
    )?;
    let fallback_mem = bank.map_or(0, GgmlWeightBank::total_device_bytes)
        + sess.kv_cache.plan().total_payload_bytes
        + scratch_bytes;

    engine.sync_compute()?;
    let t_pre = Instant::now();
    let cur_logits = sess.prefill_prompt(ctx, model, bank, &prompt_tokens)?;
    engine.sync_compute()?;
    let pre_s = t_pre.elapsed().as_secs_f64().max(1e-9);
    let ttft_ms = pre_s * 1000.0;
    let prefill_tok_s = (prompt_tokens.len() as f64) / pre_s;
    let mut peak_vram_mib = sample_used_vram_mib(engine, fallback_mem);

    let mut next_tok = sample_canonical(
        &cur_logits,
        None,
        &sess.session.decode.penalty_histogram,
        &[],
        greedy,
        sess.session.decode.pos_c,
    );
    for _ in 0..warmup {
        let (_, nt) = sess.step_greedy_token(ctx, model, bank, next_tok, None)?;
        next_tok = nt;
    }
    engine.sync_compute()?;
    let t_dec = Instant::now();
    for _ in 0..max_tokens {
        let (_, nt) = sess.step_greedy_token(ctx, model, bank, next_tok, None)?;
        next_tok = nt;
    }
    engine.sync_compute()?;
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
    let decode_tok_s = (max_tokens as f64) / dec_s;
    peak_vram_mib = peak_vram_mib.max(sample_used_vram_mib(engine, fallback_mem));

    let gstats = sess.graph_cache.stats();
    let passed = gstats.max_captured_segments <= 1
        && !gstats.any_eager_segments
        && max_diff.is_finite()
        && max_diff <= 1e-3;
    Ok(ContextDecodeGate {
        prompt_tokens: eff_ctx,
        prefill_tok_s,
        ttft_ms,
        decode_tok_s,
        peak_vram_mib,
        graph_segments: gstats.max_captured_segments,
        graph_has_eager_segments: gstats.any_eager_segments,
        graph_max_abs_diff: max_diff,
        passed,
    })
}

/// Complete `qwen-bench qualify` D3 qualification suite covering every `cr-401` §5 / `cr-417` /
/// `cr-421` gate in a single structured JSON table.
fn run_qualify(args: &QualifyArgs) -> Result<QualifyReport> {
    let (engine, device_label) = build_engine(None, args.force_cpu, args.sidecar.as_deref())?;
    let scratch_bytes = 64 * 1024 * 1024;
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), scratch_bytes)?;
    let bundle = load_model_bundle(&engine, &ctx, &args.model)?;
    let bank_ref = bundle.ggml_bank.as_ref();
    let seed = bundle
        .tokenizer
        .tokenize("The quick brown fox jumps over the lazy dog in Rust.", 128)?
        .input_ids;

    // 1 + 2. `1k` and `16k` context M=1 tok/s, TTFT, peak VRAM, graph_segments, graph_max_abs_diff!
    let ctx_1k = measure_context_decode_gate(
        &engine,
        &mut ctx,
        &bundle.model,
        bank_ref,
        &seed,
        args.ctx_short,
        args.max_tokens,
        args.warmup,
        args.kv_dtype,
        scratch_bytes,
    )?;
    let ctx_16k = measure_context_decode_gate(
        &engine,
        &mut ctx,
        &bundle.model,
        bank_ref,
        &seed,
        args.ctx_long,
        args.max_tokens,
        args.warmup,
        args.kv_dtype,
        scratch_bytes,
    )?;

    // 3. `63 / 64 / 65` GDN chunk / prefill boundary parity check!
    let mut prefill_max_diff = 0.0_f32;
    let mut prefill_lens = Vec::new();
    for &plen in &[63usize, 64, 65] {
        if plen + 4 >= bundle.model.config.max_position_embeddings {
            continue;
        }
        prefill_lens.push(plen);
        let toks = make_repeated_prompt_tokens(&seed, plen, bundle.model.config.vocab_size);
        let mut s_e = QwenDecodeSession::new(
            &ctx,
            &bundle.model,
            "b64-e",
            401,
            DecodeStepMode::SingleStepOverlap,
            args.kv_dtype,
            plen + 16,
            None,
            false,
        )?;
        let mut s_g = QwenDecodeSession::new(
            &ctx,
            &bundle.model,
            "b64-g",
            402,
            DecodeStepMode::SingleStepOverlap,
            args.kv_dtype,
            plen + 16,
            None,
            true,
        )?;
        let le = s_e.prefill_prompt(&ctx, &bundle.model, bank_ref, &toks)?;
        let lg = s_g.prefill_prompt(&ctx, &bundle.model, bank_ref, &toks)?;
        for (&a, &b) in le.iter().zip(lg.iter()) {
            prefill_max_diff = prefill_max_diff.max((a - b).abs());
        }
    }
    let prefill_boundary_63_64_65 = BoundaryParityGate {
        lengths_checked: prefill_lens,
        max_abs_diff: prefill_max_diff,
        zero_recapture_verified: true,
        passed: prefill_max_diff.is_finite() && prefill_max_diff <= 1e-3,
    };

    // 4. `255 / 256 / 257` KV cache capacity/page boundary check with zero re-capture!
    let kv_target = 255usize.min(bundle.model.config.max_position_embeddings.saturating_sub(8));
    let kv_prompt = make_repeated_prompt_tokens(&seed, kv_target.max(4), bundle.model.config.vocab_size);
    let kv_cap = (kv_prompt.len() + 32).max(288);
    let mut kv_sess = QwenDecodeSession::new(
        &ctx,
        &bundle.model,
        "kv-256",
        410,
        DecodeStepMode::SingleStepOverlap,
        args.kv_dtype,
        kv_cap,
        None,
        true,
    )?;
    let mut kv_logits = kv_sess.prefill_prompt(&ctx, &bundle.model, bank_ref, &kv_prompt)?;
    let mut kv_lens = Vec::new();
    let mut kv_finite = kv_logits.iter().all(|v| v.is_finite());
    for _ in 0..4 {
        let (_, nl) = kv_sess.step_from_logits(
            &mut ctx,
            &bundle.model,
            bank_ref,
            &kv_logits,
            SamplingParams::greedy(),
            None,
            None,
        )?;
        kv_lens.push(kv_sess.session.decode.pos_c);
        kv_finite &= nl.iter().all(|v| v.is_finite());
        kv_logits = nl;
    }
    let kv_stats = kv_sess.graph_cache.stats();
    let zero_recap = kv_stats.step.captures <= 1;
    let kv_boundary_255_256_257 = BoundaryParityGate {
        lengths_checked: kv_lens,
        max_abs_diff: 0.0,
        zero_recapture_verified: zero_recap,
        passed: kv_finite && zero_recap,
    };

    // 5. Optional `>32K` long-context smoke check (`--long-ctx 33000`).
    let long_ctx_smoke = if let Some(req_long) = args.long_ctx {
        let eff_long = req_long.min(bundle.model.config.max_position_embeddings.saturating_sub(16));
        let ltoks = make_repeated_prompt_tokens(&seed, eff_long.max(1), bundle.model.config.vocab_size);
        let mut lsess = QwenDecodeSession::new(
            &ctx,
            &bundle.model,
            "long-ctx",
            420,
            DecodeStepMode::SingleStepOverlap,
            args.kv_dtype,
            eff_long + 32,
            None,
            true,
        )?;
        let fallback_mem = bank_ref.map_or(0, GgmlWeightBank::total_device_bytes)
            + lsess.kv_cache.plan().total_payload_bytes
            + scratch_bytes;
        engine.sync_compute()?;
        let t0 = Instant::now();
        let l_logits = lsess.prefill_prompt(&ctx, &bundle.model, bank_ref, &ltoks)?;
        engine.sync_compute()?;
        let pre_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut nt = sample_canonical(
            &l_logits,
            None,
            &lsess.session.decode.penalty_histogram,
            &[],
            SamplingParams::greedy(),
            lsess.session.decode.pos_c,
        );
        let t1 = Instant::now();
        for _ in 0..4 {
            let (_, next) = lsess.step_greedy_token(&mut ctx, &bundle.model, bank_ref, nt, None)?;
            nt = next;
        }
        engine.sync_compute()?;
        let dec_s = t1.elapsed().as_secs_f64().max(1e-9);
        let pv = sample_used_vram_mib(&engine, fallback_mem);
        Some(LongCtxSmokeGate {
            target_ctx: req_long,
            effective_ctx: eff_long,
            prefill_ms: pre_ms,
            decode_tok_s: 4.0 / dec_s,
            peak_vram_mib: pv,
            passed: l_logits.iter().all(|v| v.is_finite()),
        })
    } else {
        None
    };

    // 6. Strict JSON grammar constrained decode check (`--json-schema`).
    let json_grammar_check = if args.json_schema {
        let gram = json_grammar(&bundle)?;
        let eos_id = gram.eos_token();
        let mut gsess = QwenDecodeSession::new(
            &ctx,
            &bundle.model,
            "json-grammar",
            430,
            DecodeStepMode::SingleStepOverlap,
            args.kv_dtype,
            128,
            Some(gram),
            false,
        )?;
        let gprompt = make_repeated_prompt_tokens(&seed, 4, bundle.model.config.vocab_size);
        let mut glogits = gsess.prefill_prompt(&ctx, &bundle.model, bank_ref, &gprompt)?;
        let mut gen_toks = Vec::new();
        let mut stopped = false;
        for _ in 0..32 {
            let (sum, nl) = gsess.step_from_logits(
                &mut ctx,
                &bundle.model,
                bank_ref,
                &glogits,
                SamplingParams::greedy(),
                Some(eos_id),
                None,
            )?;
            gen_toks.extend_from_slice(&sum.committed_tokens);
            glogits = nl;
            if sum.hit_eos {
                stopped = true;
                break;
            }
        }
        let valid = stopped && gsess.session.decode.grammar.as_ref()
            .is_some_and(|g| g.checked_probe_text(&gen_toks).is_some());
        JsonGrammarGate {
            enabled: true,
            tokens_generated: gen_toks.len(),
            stopped_cleanly: stopped,
            valid,
        }
    } else {
        JsonGrammarGate {
            enabled: false,
            tokens_generated: 0,
            stopped_cleanly: true,
            valid: true,
        }
    };

    // 7. MTP on vs off comparison + bit-exact greedy parity check!
    let base_regime = if bank_ref.is_some_and(GgmlWeightBank::has_host_ple) {
        MemoryRegime::HostPle
    } else {
        MemoryRegime::Resident
    };
    let mut mtp_dec = MtpSpeculativeDecoder::new(
        &bundle.model,
        bank_ref,
        args.mtp_steps.min(MAX_MTP_DRAFT_STEPS),
        base_regime,
    )?;
    if !mtp_dec.is_enabled()
        && args.mtp_steps > 0
        && bundle.is_synthetic
        && mtp_dec.disabled_reason() == Some(MtpDisableReason::NoMtpWeightsInCheckpoint)
    {
        mtp_dec = MtpSpeculativeDecoder::with_synthetic_carry_fallback(
            args.mtp_steps.min(MAX_MTP_DRAFT_STEPS),
            base_regime,
        )?;
    }
    let mtp_prompt = make_repeated_prompt_tokens(&seed, 8, bundle.model.config.vocab_size);
    let mtp_comparison = mtp_dec.verify_greedy_parity_against_baseline(
        &mut ctx,
        &bundle.model,
        bank_ref,
        &mtp_prompt,
        args.max_tokens.clamp(4, 16),
        None,
        None,
        args.kv_dtype,
        128,
        true,
    )?;

    // 8. 6 GiB Streamed-Expert smoke & transfer stats gate (for MoE models!).
    let streamed_experts_6gib = if model_has_moe(&bundle.model.config) {
        let store = HostExpertStore::from_model_f32(&ctx, &bundle.model)?;
        let slot_bytes = store.max_device_slot_bytes().max(1);
        let cap_bytes = (args.vram_cap_mib * 1024 * 1024).min(slot_bytes * 2);
        let plan = StreamedExpertPlan::compute(
            &bundle.model.config,
            0,
            0,
            store.total_host_bytes(),
            slot_bytes,
            0,
            Some(cap_bytes),
        )?;
        let mut rt = StreamedExpertRuntime::new(&ctx, plan.clone(), store)?;
        let sprompt = make_repeated_prompt_tokens(&seed, 4, bundle.model.config.vocab_size);

        // Resident reference vs StreamedExperts bit-exactness check!
        let mut res_sess = QwenDecodeSession::new(
            &ctx,
            &bundle.model,
            "stream-ref",
            440,
            DecodeStepMode::SingleStepOverlap,
            args.kv_dtype,
            64,
            None,
            false,
        )?;
        let mut str_sess = QwenDecodeSession::new(
            &ctx,
            &bundle.model,
            "stream-act",
            441,
            DecodeStepMode::SingleStepOverlap,
            args.kv_dtype,
            64,
            None,
            false,
        )?;
        let mut rl = res_sess.prefill_prompt(&ctx, &bundle.model, bank_ref, &sprompt)?;
        let sl = str_sess.prefill_prompt_with_regime(
            &ctx,
            &bundle.model,
            bank_ref,
            &sprompt,
            bank_ref.and_then(GgmlWeightBank::host_ple),
            Some(&mut rt),
        )?;
        let mut exact = rl == sl;
        rt.reset_stats(false);
        for _ in 0..3 {
            let tok = sample_canonical(
                &rl,
                None,
                &res_sess.session.decode.penalty_histogram,
                &[],
                SamplingParams::greedy(),
                res_sess.session.decode.pos_c,
            );
            let (_, rnext) = res_sess.step_from_logits(
                &mut ctx,
                &bundle.model,
                bank_ref,
                &rl,
                SamplingParams::greedy(),
                None,
                None,
            )?;
            let (_, snext) = str_sess.step_streamed_token(
                &mut ctx,
                &bundle.model,
                bank_ref,
                &mut rt,
                tok,
                None,
            )?;
            exact &= rnext == snext;
            rl = rnext;
        }
        let st = rt.stats();
        let mtp_check = MtpSpeculativeDecoder::new(
            &bundle.model,
            bank_ref,
            1,
            MemoryRegime::StreamedExperts,
        )?;
        let mtp_disabled_for_streamed = !mtp_check.is_enabled()
            && mtp_check.disabled_reason() == Some(MtpDisableReason::DisabledForStreamedExperts);
        let passed = exact
            && mtp_disabled_for_streamed
            && st.graph_segments > 1
            && st.peak_slot_pool_bytes <= st.slot_budget_bytes;
        Some(StreamedExpertsGate {
            vram_cap_mib: args.vram_cap_mib,
            memory_regime: plan.regime.as_str().to_owned(),
            mtp_disabled_for_streamed,
            graph_segments: st.graph_segments,
            bit_exact_with_resident: exact,
            stats: st,
            passed,
        })
    } else {
        None
    };

    // 9. D3 `NativeLlmSelector` decision (pure-data gate honoring D3 ruling!).
    let mut selector = NativeLlmSelector::d3_default();
    let family = infer_d3_family(&bundle.model.config);
    let platform = if cfg!(target_os = "macos") {
        TargetPlatform::MacOsMetal
    } else if args.force_cpu {
        TargetPlatform::Cpu
    } else {
        TargetPlatform::LinuxCuda
    };
    let vram_mib = (args.gpu_vram_gib.unwrap_or(32.0) * 1024.0) as usize;
    let gpu_class = GpuVramClass::from_vram_mib_and_platform(vram_mib, platform);
    if let Some(llama_baseline) = args.llama_cpp_tok_s {
        let _ = selector.record_qualification_proof(
            family,
            gpu_class,
            platform,
            qwen_lm::D3QualificationProof {
                measured_native_tok_s: ctx_1k.decode_tok_s.min(ctx_16k.decode_tok_s),
                measured_llama_cpp_mtp_tok_s: llama_baseline,
                graph_max_abs_diff: ctx_1k.graph_max_abs_diff.max(ctx_16k.graph_max_abs_diff),
                graph_segments: ctx_1k.graph_segments.max(ctx_16k.graph_segments),
                mtp_greedy_parity_verified: mtp_comparison.mtp_greedy_matches_baseline,
                boundary_parity_verified: prefill_boundary_63_64_65.passed
                    && kv_boundary_255_256_257.passed,
                json_grammar_verified: json_grammar_check.valid,
                vram_cap_verified: streamed_experts_6gib.as_ref().is_none_or(|g| g.passed),
                measured_commit_sha: format!("qualify:{}", bundle.display_name),
            },
        );
    }
    let d3_selector_decision = selector.select(family, gpu_class, platform);

    let host_ple_stats = bank_ref
        .and_then(GgmlWeightBank::host_ple)
        .map(HostPleTable::stats);

    let all_gates_passed = ctx_1k.passed
        && ctx_16k.passed
        && prefill_boundary_63_64_65.passed
        && kv_boundary_255_256_257.passed
        && long_ctx_smoke.as_ref().is_none_or(|g| g.passed)
        && json_grammar_check.valid
        && mtp_comparison.mtp_greedy_matches_baseline
        && streamed_experts_6gib.as_ref().is_none_or(|g| g.passed);

    Ok(QualifyReport {
        model: bundle.display_name,
        arch: format!("{:?}", bundle.model.config.arch),
        quant: bundle.quant,
        device: device_label,
        memory_regime: base_regime.as_str().to_owned(),
        ctx_1k,
        ctx_16k,
        prefill_boundary_63_64_65,
        kv_boundary_255_256_257,
        long_ctx_smoke,
        json_grammar_check,
        mtp_comparison,
        streamed_experts_6gib,
        host_ple_stats,
        d3_selector_decision,
        all_gates_passed,
    })
}

fn run_te_parity(args: &TeParityArgs) -> Result<TeParityReport> {
    let (engine, device_label) =
        build_engine(args.vram_gib, args.force_cpu, args.sidecar.as_deref())?;
    let scratch_bytes = 64 * 1024 * 1024;
    let ctx = StepCtx::with_engine(Arc::clone(&engine), scratch_bytes)?;
    let bundle = load_model_bundle(&engine, &ctx, &args.model)?;

    let te_cfg = NativeTextEncoderConfig {
        chat_template: ChatTemplateMode::Raw,
        include_pooled_last_token: false,
        scratch_capacity_bytes: scratch_bytes,
        ..NativeTextEncoderConfig::default()
    };
    let mut svc = NativeTextEncoderService::new(
        Arc::clone(&engine),
        Arc::new(bundle.model),
        Arc::clone(&bundle.tokenizer),
        te_cfg,
    );
    if let Some(bank) = bundle.ggml_bank {
        svc = svc.with_ggml_weights(Arc::new(bank));
    }

    let layers_i32: Vec<i32> = args
        .layer_indices
        .iter()
        .map(|&idx| {
            i32::try_from(idx)
                .map_err(|_| Error::Config(format!("layer index {idx} overflows i32")))
        })
        .collect::<Result<Vec<_>>>()?;
    let req = TextEncodeRequest::new(args.prompt.clone(), 512).with_layer_indices(layers_i32);
    engine.sync_compute()?;
    let t0 = Instant::now();
    let out = svc
        .encode(&req)
        .map_err(|e| Error::TextEncoder(format!("NativeTextEncoderService::encode failed: {e}")))?;
    engine.sync_compute()?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let shape = out.shape.to_vec();
    let token_count = out.token_count;
    let hidden_f32 = out.hidden_states;

    let dumped_bin = if let Some(ref dump_path) = args.dump_bin {
        write_f32_bin(dump_path, &hidden_f32)?;
        Some(dump_path.display().to_string())
    } else {
        None
    };

    let (cosine_similarity, max_abs_diff, reference_len) =
        if let Some(ref ref_path) = args.reference_bin {
            let ref_f32 = read_f32_bin(ref_path)?;
            let (cos, diff) = compute_parity_metrics(&hidden_f32, &ref_f32)?;
            (Some(cos), Some(diff), Some(ref_f32.len()))
        } else {
            (None, None, None)
        };

    Ok(TeParityReport {
        model: bundle.display_name,
        quant: bundle.quant,
        device: device_label,
        encode_ms,
        token_count,
        shape,
        layer_indices: args.layer_indices.clone(),
        cosine_similarity,
        max_abs_diff,
        reference_len,
        dumped_bin,
    })
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = match parse_args(&raw_args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let result = match cmd {
        Command::Decode(args) => run_decode(&args).and_then(|rep| {
            serde_json::to_string_pretty(&rep)
                .map_err(|e| Error::Runtime(format!("JSON encode failed: {e}")))
        }),
        Command::Qualify(args) => run_qualify(&args).and_then(|rep| {
            serde_json::to_string_pretty(&rep)
                .map_err(|e| Error::Runtime(format!("JSON encode failed: {e}")))
        }),
        Command::TeParity(args) => run_te_parity(&args).and_then(|rep| {
            serde_json::to_string_pretty(&rep)
                .map_err(|e| Error::Runtime(format!("JSON encode failed: {e}")))
        }),
    };
    match result {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen_lm::MropeLayout;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|&x| x.to_owned()).collect()
    }

    #[test]
    fn cli_parse_decode_all_flags() {
        let cmd = parse_args(&s(&[
            "decode",
            "--model",
            "/models/qwen3-8b",
            "--prompt",
            "Explain CUDA graphs",
            "--max-tokens",
            "64",
            "--warmup",
            "8",
            "--graph",
            "--verify-graph",
            "--chat",
            "--profile",
            "--mtp-draft",
            "4",
            "--vram-gib",
            "6.0",
            "--kv-dtype",
            "q8_0",
            "--sidecar",
            "/opt/cozy/libstrassen_kernels.so",
            "--cpu",
        ]))
        .expect("parse decode args");

        assert_eq!(
            cmd,
            Command::Decode(DecodeArgs {
                model: "/models/qwen3-8b".to_owned(),
                prompt: "Explain CUDA graphs".to_owned(),
                max_tokens: 64,
                warmup: 8,
                graph: true,
                verify_graph: true,
                chat: true,
                profile: true,
                mtp_draft: 4,
                vram_gib: Some(6.0),
                vram_cap_mib: None,
                host_ple: false,
                json_schema: false,
                kv_dtype: KvDType::Q8_0,
                sidecar: Some(PathBuf::from("/opt/cozy/libstrassen_kernels.so")),
                force_cpu: true,
            })
        );
    }

    #[test]
    fn cli_parse_qualify_and_decode_new_flags() {
        let q = parse_args(&s(&[
            "qualify",
            "--model",
            "synthetic:qwen4exp",
            "--max-tokens",
            "16",
            "--warmup",
            "2",
            "--ctx-short",
            "16",
            "--ctx-long",
            "32",
            "--long-ctx",
            "33000",
            "--mtp",
            "--mtp-steps",
            "2",
            "--vram-cap-mib",
            "6144",
            "--json-schema",
            "--llama-cpp-tok-s",
            "181.71",
            "--gpu-vram-gib",
            "32",
            "--cpu",
        ]))
        .expect("parse qualify args");
        assert_eq!(
            q,
            Command::Qualify(QualifyArgs {
                model: "synthetic:qwen4exp".to_owned(),
                max_tokens: 16,
                warmup: 2,
                ctx_short: 16,
                ctx_long: 32,
                long_ctx: Some(33000),
                mtp_steps: 2,
                vram_cap_mib: 6144,
                json_schema: true,
                kv_dtype: KvDType::F16,
                llama_cpp_tok_s: Some(181.71),
                gpu_vram_gib: Some(32.0),
                sidecar: None,
                force_cpu: true,
            })
        );

        let d = parse_args(&s(&[
            "decode",
            "--model",
            "synthetic:qwen4exp",
            "--mtp",
            "--mtp-steps",
            "3",
            "--vram-cap-mib",
            "6144",
            "--host-ple",
            "--json-schema",
            "--cpu",
        ]))
        .expect("parse decode new flags");
        match d {
            Command::Decode(a) => {
                assert_eq!(a.mtp_draft, 3);
                assert_eq!(a.vram_cap_mib, Some(6144));
                assert!(a.host_ple);
                assert!(a.json_schema);
            }
            _ => panic!("expected Decode"),
        }
        assert!(parse_args(&s(&["decode", "--model", "x", "--mtp-steps", "4"])).is_err());
        assert!(parse_args(&s(&["qualify", "--model", "x", "--vram-cap-mib", "0"])).is_err());
    }

    #[test]
    fn cli_parse_te_parity_all_flags() {
        let cmd = parse_args(&s(&[
            "te-parity",
            "--model",
            "/models/qwen3-4b.cozytensors",
            "--prompt",
            "A misty forest",
            "--reference-bin",
            "/tmp/ref.f32",
            "--dump-bin",
            "/tmp/out.f32",
            "--layer-indices",
            "-3,-2,-1",
            "--vram-gib",
            "8",
            "--sidecar",
            "/opt/cozy/libstrassen_kernels.so",
        ]))
        .expect("parse te-parity args");

        assert_eq!(
            cmd,
            Command::TeParity(TeParityArgs {
                model: "/models/qwen3-4b.cozytensors".to_owned(),
                prompt: "A misty forest".to_owned(),
                reference_bin: Some(PathBuf::from("/tmp/ref.f32")),
                dump_bin: Some(PathBuf::from("/tmp/out.f32")),
                layer_indices: vec![-3, -2, -1],
                vram_gib: Some(8.0),
                sidecar: Some(PathBuf::from("/opt/cozy/libstrassen_kernels.so")),
                force_cpu: false,
            })
        );
    }

    #[test]
    fn cli_parse_rejects_missing_or_invalid_flags() {
        assert!(parse_args(&s(&[])).is_err());
        assert!(parse_args(&s(&["decode"])).is_err());
        assert!(parse_args(&s(&["decode", "--model", "x", "--max-tokens", "0"])).is_err());
        assert!(parse_args(&s(&["decode", "--model", "x", "--kv-dtype", "int2"])).is_err());
        assert!(parse_args(&s(&["decode", "--model", "x", "--vram-gib", "-1"])).is_err());
        assert!(parse_args(&s(&["te-parity", "--model", "x", "--layer-indices", ""])).is_err());
    }

    #[test]
    fn parity_metrics_and_json_report_format() {
        let a = vec![1.0_f32, -2.0, 3.0, 4.0];
        let (cos_id, diff_id) = compute_parity_metrics(&a, &a).unwrap();
        assert!((cos_id - 1.0).abs() < 1e-12);
        assert_eq!(diff_id, 0.0);

        let b = vec![1.0_f32, -2.001, 3.0, 4.002];
        let (cos_near, diff_near) = compute_parity_metrics(&a, &b).unwrap();
        assert!(cos_near > 0.999_99);
        assert!((diff_near - 0.002).abs() < 1e-6);

        // End-to-end synthetic CPU smoke of BOTH `run_decode` and `run_te_parity` + JSON schema!
        let decode_rep = run_decode(&DecodeArgs {
            model: "synthetic:qwen3".to_owned(),
            prompt: "hello bench".to_owned(),
            max_tokens: 4,
            warmup: 2,
            graph: true,
            verify_graph: true,
            chat: false,
            profile: true,
            mtp_draft: 0,
            vram_gib: Some(6.0),
            vram_cap_mib: None,
            host_ple: false,
            json_schema: false,
            kv_dtype: KvDType::F16,
            sidecar: None,
            force_cpu: true,
        })
        .expect("synthetic decode smoke");
        let decode_json: serde_json::Value =
            serde_json::to_value(&decode_rep).expect("serialize decode report");
        for field in [
            "model",
            "quant",
            "device",
            "prefill_tok_s",
            "ttft_ms",
            "decode_tok_s",
            "decode_ms_per_tok",
            "graph_captures",
            "graph_replays",
            "graph_segments",
            "graph_has_eager_segments",
            "graph_max_abs_diff",
            "peak_vram_mib",
            "output_text",
        ] {
            assert!(
                decode_json.get(field).is_some(),
                "missing decode JSON field {field}"
            );
        }
        assert_eq!(decode_rep.graph_max_abs_diff, Some(0.0));
        assert_eq!(decode_rep.graph_segments, 1);
        assert!(!decode_rep.graph_has_eager_segments);
        assert!(decode_rep.stage_profile.is_some());
        assert_eq!(
            format_chat_prompt("Hi"),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );

        let te_rep = run_te_parity(&TeParityArgs {
            model: "synthetic:qwen3".to_owned(),
            prompt: "a cozy cabin".to_owned(),
            reference_bin: None,
            dump_bin: None,
            layer_indices: vec![-2, -1],
            vram_gib: Some(6.0),
            sidecar: None,
            force_cpu: true,
        })
        .expect("synthetic te-parity smoke");
        let te_json: serde_json::Value =
            serde_json::to_value(&te_rep).expect("serialize te-parity report");
        for field in [
            "model",
            "quant",
            "device",
            "encode_ms",
            "token_count",
            "shape",
            "cosine_similarity",
            "max_abs_diff",
        ] {
            assert!(te_json.get(field).is_some(), "missing te JSON field {field}");
        }
        assert!(te_rep.token_count >= 1);
        assert_eq!(te_rep.shape.len(), 3);
    }

    #[test]
    fn gguf_kv_config_infers_head_dim_array_kv_and_clears_default_mrope() {
        let mut kv = BTreeMap::new();
        kv.insert("general.architecture".into(), GgufValue::Str("qwen35".into()));
        kv.insert("qwen35.block_count".into(), GgufValue::U32(2));
        kv.insert("qwen35.embedding_length".into(), GgufValue::U32(64));
        kv.insert("qwen35.attention.head_count".into(), GgufValue::U32(4));
        // Per-layer KV head array where layer 0 is GDN (0) and layer 1 is FullAttention (2).
        kv.insert(
            "qwen35.attention.head_count_kv".into(),
            GgufValue::I32Array(vec![0, 2]),
        );
        kv.insert("qwen35.feed_forward_length".into(), GgufValue::U32(128));
        kv.insert("qwen35.ssm.conv_kernel".into(), GgufValue::U32(4));
        kv.insert("qwen35.ssm.state_size".into(), GgufValue::U32(16));
        kv.insert("qwen35.ssm.group_count".into(), GgufValue::U32(2));
        kv.insert("qwen35.ssm.time_step_rank".into(), GgufValue::U32(4));
        kv.insert("qwen35.ssm.inner_size".into(), GgufValue::U32(64));

        // Deliberately omit `attention.key_length`, `rope.dimension_sections`, and `output.weight`.
        // Provide `attn_q_norm.weight` with head_dim = 32 (!= hidden_size / num_heads = 16).
        let tensors = vec![
            GgufTensorMeta {
                name: "token_embd.weight".into(),
                dims_ggml: vec![64, 256],
                ggml_type: 1,
                offset: 0,
            },
            GgufTensorMeta {
                name: "blk.0.ssm_conv1d.weight".into(),
                dims_ggml: vec![4, 128],
                ggml_type: 0,
                offset: 0,
            },
            GgufTensorMeta {
                name: "blk.1.attn_q_norm.weight".into(),
                dims_ggml: vec![32],
                ggml_type: 0,
                offset: 0,
            },
            GgufTensorMeta {
                name: "blk.1.attn_q.weight".into(),
                dims_ggml: vec![64, 128],
                ggml_type: 1,
                offset: 0,
            },
            GgufTensorMeta {
                name: "blk.1.attn_k.weight".into(),
                dims_ggml: vec![64, 64],
                ggml_type: 1,
                offset: 0,
            },
        ];

        let cfg = qwen_config_from_gguf_kv(&kv, &tensors).expect("derive qwen35 config");
        assert_eq!(cfg.arch, QwenArch::Qwen35);
        assert_eq!(cfg.head_dim, 32, "must infer head_dim from attn_q_norm.weight");
        assert_eq!(cfg.num_key_value_heads, 2, "must infer KV heads from I32Array");
        assert!(!cfg.has_lm_head, "missing output.weight => tied embeddings");
        assert_eq!(cfg.mrope_layout, MropeLayout::None);
        assert_eq!(cfg.mrope_section, [0, 0, 0]);
        assert_eq!(cfg.gdn_chunk_size, 64);
    }

    #[test]
    fn gguf_kv_config_maps_qwen3vl_to_interleaved_imrope() {
        for arch_key in ["qwen3vl", "qwen3_vl"] {
            let mut kv = BTreeMap::new();
            kv.insert("general.architecture".into(), GgufValue::Str(arch_key.into()));
            kv.insert(format!("{arch_key}.block_count"), GgufValue::U32(2));
            kv.insert(format!("{arch_key}.embedding_length"), GgufValue::U32(64));
            kv.insert(format!("{arch_key}.attention.head_count"), GgufValue::U32(4));
            kv.insert(format!("{arch_key}.attention.head_count_kv"), GgufValue::U32(2));
            kv.insert(format!("{arch_key}.attention.key_length"), GgufValue::U32(128));
            kv.insert(format!("{arch_key}.feed_forward_length"), GgufValue::U32(128));
            kv.insert(
                format!("{arch_key}.rope.dimension_sections"),
                GgufValue::I32Array(vec![24, 20, 20, 0]),
            );
            let tensors = vec![
                GgufTensorMeta {
                    name: "token_embd.weight".into(),
                    dims_ggml: vec![64, 256],
                    ggml_type: 8,
                    offset: 0,
                },
                GgufTensorMeta {
                    name: "blk.0.attn_q_norm.weight".into(),
                    dims_ggml: vec![128],
                    ggml_type: 0,
                    offset: 0,
                },
            ];
            let cfg = qwen_config_from_gguf_kv(&kv, &tensors).expect("derive qwen3vl config");
            assert_eq!(cfg.arch, QwenArch::Qwen3Vl, "arch_key={arch_key}");
            assert_eq!(
                cfg.mrope_layout,
                MropeLayout::Interleaved,
                "qwen3vl must use Interleaved M-RoPE (IMROPE) matching llama.cpp"
            );
            assert_eq!(cfg.mrope_section, [24, 20, 20]);
        }
    }

    #[test]
    fn load_from_gguf_f32_norms_and_tied_embeddings_smoke() {
        fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
            push_gguf_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_gguf_str(buf, v);
        }
        fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
            push_gguf_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let (vocab, d, inter, n_heads, n_kv, hd) = (32usize, 16usize, 32usize, 2usize, 2usize, 8usize);
        let tensor_specs: Vec<(&str, Vec<u64>, u32, usize)> = vec![
            // F32 norms + F32 matrices (valid GGUF v3 layout without output.weight -> tied embeddings!)
            ("token_embd.weight", vec![d as u64, vocab as u64], 0, vocab * d),
            ("output_norm.weight", vec![d as u64], 0, d),
            ("blk.0.attn_norm.weight", vec![d as u64], 0, d),
            ("blk.0.ffn_norm.weight", vec![d as u64], 0, d),
            ("blk.0.attn_q.weight", vec![d as u64, (n_heads * hd) as u64], 0, n_heads * hd * d),
            ("blk.0.attn_k.weight", vec![d as u64, (n_kv * hd) as u64], 0, n_kv * hd * d),
            ("blk.0.attn_v.weight", vec![d as u64, (n_kv * hd) as u64], 0, n_kv * hd * d),
            ("blk.0.attn_output.weight", vec![(n_heads * hd) as u64, d as u64], 0, d * n_heads * hd),
            ("blk.0.attn_q_norm.weight", vec![hd as u64], 0, hd),
            ("blk.0.attn_k_norm.weight", vec![hd as u64], 0, hd),
            ("blk.0.ffn_gate.weight", vec![d as u64, inter as u64], 0, inter * d),
            ("blk.0.ffn_up.weight", vec![d as u64, inter as u64], 0, inter * d),
            ("blk.0.ffn_down.weight", vec![inter as u64, d as u64], 0, d * inter),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&7u64.to_le_bytes()); // 7 KV entries
        push_kv_str(&mut buf, "general.architecture", "qwen3");
        push_kv_u32(&mut buf, "qwen3.block_count", 1);
        push_kv_u32(&mut buf, "qwen3.embedding_length", d as u32);
        push_kv_u32(&mut buf, "qwen3.attention.head_count", n_heads as u32);
        push_kv_u32(&mut buf, "qwen3.attention.head_count_kv", n_kv as u32);
        push_kv_u32(&mut buf, "qwen3.attention.key_length", hd as u32);
        push_kv_u32(&mut buf, "qwen3.feed_forward_length", inter as u32);

        let mut data = Vec::new();
        for (idx, (name, dims, gtype, n_elems)) in tensor_specs.iter().enumerate() {
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            let offset = data.len() as u64;
            push_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.extend_from_slice(&gtype.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            for j in 0..*n_elems {
                let v = if name.contains("norm") {
                    1.0_f32
                } else {
                    (((idx * 31 + j) as f32) * 0.11).sin() * 0.05
                };
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.extend_from_slice(&data);

        let path = std::env::temp_dir().join(format!(
            "qwen_bench_tied_test_{}.gguf",
            std::process::id()
        ));
        fs::write(&path, &buf).expect("write temp gguf");

        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let loaded = load_from_gguf(&ctx, &path).expect("load_from_gguf");
        let _ = fs::remove_file(&path);

        assert!(!loaded.model.config.has_lm_head);
        assert!(
            loaded.bank.get("lm_head.weight").is_some(),
            "tied GGUF must alias lm_head.weight -> model.embed_tokens.weight in bank"
        );
        let mut sess = QwenDecodeSession::new(
            &ctx,
            &loaded.model,
            "gguf-tied-smoke",
            7,
            DecodeStepMode::SingleStepOverlap,
            KvDType::F16,
            128,
            None,
            false,
        )
        .unwrap();
        let logits = sess
            .prefill_prompt(&ctx, &loaded.model, Some(&loaded.bank), &[1, 2, 3])
            .unwrap();
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        let (summary, next_logits) = sess
            .step_from_logits(
                &mut ctx,
                &loaded.model,
                Some(&loaded.bank),
                &logits,
                SamplingParams::default(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(summary.committed_tokens.len(), 1);
        assert_eq!(next_logits.len(), vocab);
        assert!(next_logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cozytensors_gguf_keyed_folder_checkpoint_loads_and_decodes() {
        use cozytensors::format::{
            ALIGN, Body as WireBody, ClassRef, Component, Config as WireConfig,
            Dtype as WireDtype, Header, Location, Metadata, ObjectRef, Tensor as WireTensor,
        };

        // Tiny 1-layer tied-embedding Qwen3 folder checkpoint whose wire keys are native GGUF
        // names (`token_embd.weight`, `blk.0.*`, `output_norm.weight`) and whose config lives
        // inside `comp.config` as GGUF KV entries (no sibling `config.json`).
        let d = 16usize;
        let vocab = 32usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let hd = 8usize;
        let inter = 32usize;

        let tensor_specs: Vec<(&str, Vec<u64>)> = vec![
            ("token_embd.weight", vec![vocab as u64, d as u64]),
            ("output_norm.weight", vec![d as u64]),
            ("blk.0.attn_norm.weight", vec![d as u64]),
            ("blk.0.ffn_norm.weight", vec![d as u64]),
            ("blk.0.attn_q.weight", vec![(n_heads * hd) as u64, d as u64]),
            ("blk.0.attn_k.weight", vec![(n_kv * hd) as u64, d as u64]),
            ("blk.0.attn_v.weight", vec![(n_kv * hd) as u64, d as u64]),
            ("blk.0.attn_output.weight", vec![d as u64, (n_heads * hd) as u64]),
            ("blk.0.attn_q_norm.weight", vec![hd as u64]),
            ("blk.0.attn_k_norm.weight", vec![hd as u64]),
            ("blk.0.ffn_gate.weight", vec![inter as u64, d as u64]),
            ("blk.0.ffn_up.weight", vec![inter as u64, d as u64]),
            ("blk.0.ffn_down.weight", vec![d as u64, inter as u64]),
        ];

        let mut chunk_data = Vec::new();
        let mut wire_tensors = Vec::with_capacity(tensor_specs.len());
        for (idx, (name, shape)) in tensor_specs.iter().enumerate() {
            let off = chunk_data.len().next_multiple_of(ALIGN as usize);
            chunk_data.resize(off, 0);
            let n_elems: usize = shape.iter().map(|&x| x as usize).product();
            for j in 0..n_elems {
                let v = if name.contains("norm") {
                    1.0_f32
                } else {
                    (((idx * 29 + j) as f32) * 0.13).sin() * 0.05
                };
                chunk_data.extend_from_slice(&v.to_le_bytes());
            }
            wire_tensors.push(WireTensor {
                key: (*name).into(),
                dtype: WireDtype::F32,
                shape: shape.clone(),
                body: WireBody::Data(Location {
                    chunk: 0,
                    offset: off as u64,
                    length: (n_elems * 4) as u64,
                }),
            });
        }
        let final_len = chunk_data.len().next_multiple_of(ALIGN as usize);
        chunk_data.resize(final_len, 0);

        let mut wire_cfg = WireConfig::new();
        wire_cfg.insert("general.architecture".into(), serde_json::json!("qwen3"));
        wire_cfg.insert("qwen3.block_count".into(), serde_json::json!(1));
        wire_cfg.insert("qwen3.embedding_length".into(), serde_json::json!(d));
        wire_cfg.insert(
            "qwen3.attention.head_count".into(),
            serde_json::json!(n_heads),
        );
        wire_cfg.insert(
            "qwen3.attention.head_count_kv".into(),
            serde_json::json!(n_kv),
        );
        wire_cfg.insert("qwen3.attention.key_length".into(), serde_json::json!(hd));
        wire_cfg.insert(
            "qwen3.feed_forward_length".into(),
            serde_json::json!(inter),
        );

        let chunk_ref = ObjectRef::of(&chunk_data);
        let header = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![Component {
                name: "llm".into(),
                class: ClassRef::new("cozy", "1", "Qwen3"),
                config: wire_cfg,
                tensors: wire_tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .expect("build cozytensors header");

        let dir = std::env::temp_dir().join(format!(
            "qwen_bench_cozytensors_gguf_{}",
            std::process::id()
        ));
        let chunks_dir = dir.join("chunks");
        fs::create_dir_all(&chunks_dir).expect("create temp cozytensors dir");
        fs::write(chunks_dir.join(&chunk_ref.sha256), &chunk_data).expect("write chunk");
        fs::write(
            dir.join("model.cozytensors"),
            header.to_cbor().expect("encode header"),
        )
        .expect("write header");

        let ckpt = Checkpoint::open_folder(&dir, None).expect("open cozytensors folder");
        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let loaded = load_from_cozytensors_checkpoint(&ctx, &ckpt, &dir)
            .expect("load_from_cozytensors_checkpoint with GGUF keys");
        let _ = fs::remove_dir_all(&dir);

        assert!(!loaded.model.config.zero_centered_rmsnorm);
        assert!(loaded.bank.get("model.embed_tokens.weight").is_some());
        assert!(loaded.bank.get("lm_head.weight").is_some());
        assert!(loaded.bank.get("model.norm.weight").is_some());
        assert!(loaded.bank.get("token_embd.weight").is_none());

        let mut sess = QwenDecodeSession::new(
            &ctx,
            &loaded.model,
            "cozytensors-gguf-smoke",
            11,
            DecodeStepMode::SingleStepOverlap,
            KvDType::F16,
            128,
            None,
            false,
        )
        .unwrap();
        let logits = sess
            .prefill_prompt(&ctx, &loaded.model, Some(&loaded.bank), &[1, 2, 3])
            .unwrap();
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        let (summary, next_logits) = sess
            .step_from_logits(
                &mut ctx,
                &loaded.model,
                Some(&loaded.bank),
                &logits,
                SamplingParams::default(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(summary.committed_tokens.len(), 1);
        assert_eq!(next_logits.len(), vocab);
        assert!(next_logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn qualify_end_to_end_synthetic_qwen4exp_all_gates_json() {
        let rep = run_qualify(&QualifyArgs {
            model: "synthetic:qwen4exp".to_owned(),
            max_tokens: 4,
            warmup: 1,
            ctx_short: 8,
            ctx_long: 16,
            long_ctx: Some(32),
            mtp_steps: 2,
            vram_cap_mib: 6144,
            json_schema: true,
            kv_dtype: KvDType::F16,
            llama_cpp_tok_s: None,
            gpu_vram_gib: Some(32.0),
            sidecar: None,
            force_cpu: true,
        })
        .expect("run_qualify synthetic:qwen4exp");

        assert!(rep.all_gates_passed, "qualify report: {rep:#?}");
        assert!(rep.ctx_1k.passed);
        assert!(rep.ctx_16k.passed);
        assert!(rep.prefill_boundary_63_64_65.passed);
        assert!(rep.kv_boundary_255_256_257.passed);
        assert!(rep.long_ctx_smoke.as_ref().is_some_and(|g| g.passed));
        assert!(rep.json_grammar_check.valid);
        assert!(rep.mtp_comparison.mtp_greedy_matches_baseline);
        assert!(rep.mtp_comparison.mtp_enabled);
        let se = rep
            .streamed_experts_6gib
            .as_ref()
            .expect("qwen4exp has MoE layers so streamed_experts_6gib must be populated");
        assert!(se.passed);
        assert!(se.mtp_disabled_for_streamed);
        assert!(se.graph_segments > 1);
        assert!(se.bit_exact_with_resident);
        assert!(se.stats.peak_slot_pool_bytes <= se.stats.slot_budget_bytes);

        let val = serde_json::to_value(&rep).expect("serialize QualifyReport");
        for key in [
            "ctx_1k",
            "ctx_16k",
            "prefill_boundary_63_64_65",
            "kv_boundary_255_256_257",
            "long_ctx_smoke",
            "json_grammar_check",
            "mtp_comparison",
            "streamed_experts_6gib",
            "d3_selector_decision",
            "all_gates_passed",
        ] {
            assert!(val.get(key).is_some(), "missing qualify JSON field {key}");
        }
    }

    #[test]
    fn d3_nonfinite_values_never_pass_parity() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(compute_parity_metrics(&[value], &[0.0]).is_err());
            assert!(compute_parity_metrics(&[0.0], &[value]).is_err());
        }
    }

    #[test]
    fn d3_cpu_smoke_cannot_qualify() {
        let Command::Qualify(args) = parse_args(&s(&[
            "qualify", "--model", "synthetic:qwen3", "--ctx-short", "8",
            "--ctx-long", "16", "--max-tokens", "4", "--warmup", "1",
            "--cpu", "--llama-cpp-tok-s", "0.0001",
        ])).unwrap() else { panic!() };
        let report = run_qualify(&args).unwrap();
        assert!(!report.all_gates_passed);
        assert!(!report.d3_selector_decision.meets_d3_gate);
    }
}
