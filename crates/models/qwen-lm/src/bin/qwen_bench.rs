//! Standalone real-GPU LLM decode benchmark & NativeTextEncoderService parity CLI (`cr-401` M2C).
//!
//! Strictly `#![forbid(unsafe_code)]`, pure Rust, zero Python. Compiles cleanly on both default
//! CPU and `--features cuda` builds.
//!
//! Usage:
//! - `qwen-bench decode --model <dir|file|synthetic:arch> --prompt "..." --max-tokens 128 --warmup 16 [--graph] [--verify-graph] [--mtp] [--mtp-steps <1..3>] [--draft-model <gguf>] [--vram-cap-mib <MiB>] [--host-ple] [--json-schema] [--vram-gib <cap>] [--kv-dtype f16|bf16|q8_0|q4_0|fp8] [--sidecar <path>] [--cpu]`
//! - `qwen-bench qualify --model <dir|file|synthetic:arch> [--max-tokens 32] [--warmup 8] [--ctx-short 1024] [--ctx-long 16384] [--long-ctx 33000] [--mtp] [--mtp-steps 2] [--draft-model <gguf>] [--vram-cap-mib 6144] [--json-schema] [--kv-dtype f16] [--sidecar <path>] [--cpu]`
//!   Supply `--model-revision org/model@revision --commit-sha <40-hex> --stock-baseline <json>`
//!   for a D3 decision. JSON uses [`StockBaseline`] and the exact `d3_selector_decision.key`
//!   from the diagnostic report. `--swap-from <checkpoint>` also times dropping and loading.
//!   Qualification prints the report and exits unsuccessfully for missing or failed evidence.
//! - `qwen-bench te-parity --model <dir|file|synthetic:arch> --prompt "..." [--reference-bin <f32_path>] [--dump-bin <f32_path>] [--layer-indices -2,-1] [--vram-gib <cap>] [--sidecar <path>] [--cpu]`

#![forbid(unsafe_code)]

#[path = "qwen_bench/stream.rs"]
mod stream;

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
    ChatTemplateMode, DecodeGenerateRequest, DecodeStageProfile, DecodeStepMode,
    DeterministicHashTokenizer, ExpertSlabFormat, GgmlWeightBank, GgufTensorMeta, GgufValue,
    GrammarState, HostExpertSlab, HostExpertStore, HostPleDType, HostPleStats, HostPleTable,
    KvDType, LayerFfnKind, MAX_MTP_DRAFT_STEPS, MemoryRegime, MtpDisableReason,
    MtpParityComparison, MtpSpeculativeDecoder, NativeLlmSelector, NativeTextEncoderConfig,
    NativeTextEncoderService, PLE_AUTO_HOST_MIN_BYTES, PromptTokenizer, QualificationKey,
    QwenArch, QwenDecodeSession, QwenLmConfig, QwenLmModel, QwenTokenizer, SamplingParams,
    SelectionDecision, StopStreamBuffer, StreamedExpertPlan, StreamedExpertRuntime,
    StreamedExpertStats, TargetPlatform, ThinkStreamFilter, WeightResidencyClass,
    canonicalize_qwen_tensor_key, classify_weight_key, parse_gguf_header, sample_canonical,
};
use qwen_lm::selector::{ContextProof, StockBaseline};
use strassen::graph::GraphRunOutcome;
use serde::Serialize;
use strassen::ctx::StepCtx;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::engine::Engine;
use strassen::tokenizer::{EncodeOptions, Tokenizer};
use strassen::nn::{GGML_MATRIX_ROW_PADDING, GgmlType, copy_into};
use strassen::tensor::{DType, Tensor};
use strassen::weights::WeightLoader;
use strassen::{Error, QuantLane, Result, SmArch};
use strassen_model::{ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, LocalRunHarness, ModelPlugin, PrepareMeta, TextEncodeRequest, TextEncoderService, VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots};

// ============================================================================
// 1. CLI Argument Parsing (zero external dependencies)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Command {
    Decode(DecodeArgs),
    TeParity(TeParityArgs),
    Qualify(QualifyArgs),
    PluginRun(PluginRunArgs),
}

#[derive(Debug, Clone, PartialEq)]
struct PluginRunArgs {
    checkpoint: String, entrypoint: String, application: String, prompt: String, system: String,
    images: Vec<PathBuf>, videos: Vec<PathBuf>, schema: Option<String>, loras: Vec<String>,
    max_tokens: u32, temperature: Option<f64>, thinking: bool, vram_gib: Option<f64>, sidecar: Option<PathBuf>, force_cpu: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct DecodeArgs {
    model: String,
    draft_model: Option<PathBuf>,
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
    draft_model: Option<PathBuf>,
    max_tokens: usize,
    warmup: usize,
    ctx_short: usize,
    ctx_long: usize,
    long_ctx: Option<usize>,
    mtp_steps: usize,
    vram_cap_mib: Option<usize>,
    json_schema: bool,
    kv_dtype: KvDType,
    model_revision: Option<String>,
    commit_sha: Option<String>,
    stock_baseline: Option<PathBuf>,
    swap_from: Option<String>,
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
    session_init_ms: f64,
    ttft_ms: f64,
    first_internal_token_ms: Option<f64>,
    first_visible_delta_ms: Option<f64>,
    final_token_ms: f64,
    decode_tok_s: f64,
    decode_ms_per_tok: f64,
    graph_captures: u64,
    graph_replays: u64,
    host_readback_bytes: u64,
    graph_segments: usize,
    graph_has_eager_segments: bool,
    graph_max_abs_diff: Option<f32>,
    graph_mean_abs_diff: Option<f64>,
    verification_replays_by_width: Option<BTreeMap<usize, u64>>,
    load_ms: f64,
    peak_vram_mib: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    draft_identity: Option<String>,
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
    #[serde(flatten)]
    measurement: ContextProof,
    session_init_ms: f64,
    prefill_ms: f64,
    first_internal_token_ms: Option<f64>,
    first_visible_delta_ms: Option<f64>,
    final_token_ms: f64,
    graph_replays: u64,
    host_readback_bytes: u64,
    first_token: u32,
    prompt_text: Option<String>,
    decode_tokens: usize,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct BoundaryParityGate {
    lengths_checked: Vec<usize>,
    max_abs_diff: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    zero_recapture_verified: Option<bool>,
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
    load_ms: f64,
    swap_ms: Option<f64>,
    load_peak_vram_mib: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    draft_identity: Option<String>,
    legacy_baseline_tok_s: Option<f64>,
    d3_proof: Option<qwen_lm::D3QualificationProof>,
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
            let mut draft_model: Option<PathBuf> = None;
            let mut prompt = "Hello, world!".to_owned();
            let mut max_tokens = 128usize;
            let mut warmup = 16usize;
            let mut graph = false;
            let mut verify_graph = false;
            let mut chat = false;
            let mut profile = false;
            let mut mtp_draft = 0usize;
            let mut mtp_explicit = false;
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
                        "--draft-model" | "--mtp-model" => {
                            draft_model = Some(PathBuf::from(next_val(args, &mut i, tok)?));
                        }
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
                            mtp_explicit = true;
                            if mtp_draft == 0 {
                                mtp_draft = 1;
                            }
                        }
                        "--mtp-steps" => {
                            mtp_explicit = true;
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
                            mtp_explicit = true;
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
            if draft_model.is_some() && !mtp_explicit && mtp_draft == 0 {
                mtp_draft = 1;
            }
            Ok(Command::Decode(DecodeArgs {
                model,
                draft_model,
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
            let mut draft_model: Option<PathBuf> = None;
            let mut max_tokens = 32usize;
            let mut warmup = 8usize;
            let mut ctx_short = 1024usize;
            let mut ctx_long = 16384usize;
            let mut long_ctx: Option<usize> = None;
            let mut mtp_steps = 0usize;
            let mut mtp_explicit = false;
            let mut vram_cap_mib = None;
            let mut json_schema = true;
            let mut kv_dtype = KvDType::F16;
            let mut model_revision = None;
            let mut commit_sha = None;
            let mut stock_baseline = None;
            let mut swap_from = None;
            let mut llama_cpp_tok_s: Option<f64> = None;
            let mut gpu_vram_gib: Option<f64> = None;
            let mut sidecar: Option<PathBuf> = None;
            let mut force_cpu = false;

            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => model = Some(next_val(args, &mut i, "--model")?.to_owned()),
                    flag @ ("--draft-model" | "--mtp-model") => {
                        draft_model = Some(PathBuf::from(next_val(args, &mut i, flag)?));
                    }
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
                        mtp_explicit = true;
                        if mtp_steps == 0 {
                            mtp_steps = 1;
                        }
                    }
                    "--mtp-steps" | "--mtp-draft" => {
                        mtp_explicit = true;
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
                        let cap = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --vram-cap-mib {v:?}"))?;
                        if cap == 0 {
                            return Err("--vram-cap-mib must be > 0".into());
                        }
                        vram_cap_mib = Some(cap);
                    }
                    "--json-schema" => json_schema = true,
                    "--no-json-schema" => json_schema = false,
                    "--kv-dtype" => {
                        let v = next_val(args, &mut i, "--kv-dtype")?;
                        kv_dtype = parse_kv_dtype(v)?;
                    }
                    "--model-revision" => model_revision = Some(next_val(args, &mut i, "--model-revision")?.to_owned()),
                    "--commit-sha" => commit_sha = Some(next_val(args, &mut i, "--commit-sha")?.to_owned()),
                    "--stock-baseline" => stock_baseline = Some(PathBuf::from(next_val(args, &mut i, "--stock-baseline")?)),
                    "--swap-from" => swap_from = Some(next_val(args, &mut i, "--swap-from")?.to_owned()),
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
            if draft_model.is_some() && !mtp_explicit && mtp_steps == 0 {
                mtp_steps = 1;
            }
            Ok(Command::Qualify(QualifyArgs {
                model,
                draft_model,
                max_tokens,
                warmup,
                ctx_short,
                ctx_long,
                long_ctx,
                mtp_steps,
                vram_cap_mib,
                json_schema,
                kv_dtype,
                model_revision, commit_sha, stock_baseline, swap_from,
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
        "plugin-run" => parse_plugin_run_args(args),
        other => Err(format!(
            "unknown subcommand {other:?} (expected `decode`, `qualify`, `te-parity`, or `plugin-run`)"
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
    if actual.is_empty() || actual.iter().chain(reference).any(|v| !v.is_finite()) {
        return Err(Error::Config("empty or non-finite parity sample".into()));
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
        if !diff.is_finite() { return Err(Error::Config("parity difference overflow".into())); }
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
            bank.set_ple_scale(s);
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

        // Normalize GGUF squeezed / 3D / 2D grouped-norm shapes to match `QwenLmModel`:
        // - `ffn_gate_inp_shexp.weight` is stored 1D `[d]` in GGUF -> `[1, d]`
        // - `ssm_conv1d.weight` / `ple_conv1d.weight` may be `[C, 1, k]` -> `[C, k]`
        // - 2D HC / PLE grouped norms `[hc, d]` -> flat `[hc * d]`
        if canonical_key.ends_with(".mlp.shared_expert_gate.weight") && shape.len() == 1 {
            shape = vec![1, shape[0]];
        } else if (canonical_key.ends_with(".linear_attn.conv1d.weight")
            || canonical_key.ends_with(".ple.conv1d.weight"))
            && shape.len() == 3
            && shape[1] == 1
        {
            shape = vec![shape[0], shape[2]];
        } else if shape.len() == 2
            && (canonical_key.ends_with(".hc_attn.norm.weight")
                || canonical_key.ends_with(".hc_ffn.norm.weight")
                || canonical_key == "model.output_hc.norm.weight"
                || canonical_key.ends_with(".nextn.hc_head_norm.weight")
                || canonical_key.ends_with(".ple.norm_key.weight")
                || canonical_key.ends_with(".ple.norm_query.weight")
                || canonical_key.ends_with(".ple.norm_conv.weight"))
        {
            shape = vec![shape[0] * shape[1]];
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
    let mut model = QwenLmModel::load(cfg, &loader)?;
    model.ple_scale = bank.ple_scale();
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

/// Compute an immutable `sha256:<64-hex>` content fingerprint for an external `--draft-model` checkpoint.
fn compute_draft_identity(draft_path: &Path) -> Result<String> {
    if !draft_path.exists() { return Err(Error::Config(format!("draft model path does not exist: '{}'", draft_path.display()))); }
    if draft_path.is_dir() || draft_path.extension().and_then(|e| e.to_str()) == Some("cozytensors") {
        let ck = if draft_path.is_dir() { Checkpoint::open_folder(draft_path, None) } else { Checkpoint::open_file(draft_path) }
            .map_err(|e| Error::Weights(format!("open draft cozytensors failed: {e}")))?;
        let cbor = ck.header().to_cbor().map_err(|e| Error::Weights(format!("encode draft header failed: {e}")))?;
        return Ok(format!("sha256:{}", cozytensors::sha256::hex(&cozytensors::sha256::digest(&cbor))));
    }
    let (mut file, mut hasher, mut buf) = (File::open(draft_path).map_err(Error::Io)?, cozytensors::sha256::Sha256::new(), vec![0u8; 1 << 20]);
    loop {
        let n = file.read(&mut buf).map_err(Error::Io)?;
        if n == 0 { break; }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{}", cozytensors::sha256::hex(&hasher.finish())))
}

/// Load a standalone `--mtp-only` draft GGUF (or `.cozytensors`) into a [`GgmlWeightBank`] for
/// separate-file speculative drafting (`--draft-model` / `--mtp-model`, `qwen4exp.cpp` / `cr-401`).
fn load_draft_gguf_bank(
    ctx: &StepCtx,
    draft_path: &Path,
    target_cfg: &QwenLmConfig,
) -> Result<Arc<GgmlWeightBank>> {
    if !draft_path.exists() {
        return Err(Error::Config(format!(
            "draft model path does not exist: '{}'",
            draft_path.display()
        )));
    }
    if draft_path.is_dir()
        || draft_path.extension().and_then(|e| e.to_str()) == Some("cozytensors")
    {
        let ckpt = if draft_path.is_dir() {
            Checkpoint::open_folder(draft_path, None)
        } else {
            Checkpoint::open_file(draft_path)
        }
        .map_err(|e| Error::Weights(format!("open draft cozytensors failed: {e}")))?;
        let header = ckpt.header();
        let comp = header
            .components()
            .iter()
            .find(|c| {
                c.tensors
                    .iter()
                    .any(|t| t.key.contains("nextn") || t.key.contains("mtp"))
            })
            .or_else(|| header.components().first())
            .ok_or_else(|| Error::Weights("draft cozytensors contains 0 components".into()))?;
        let bank = GgmlWeightBank::load_from_cozytensors_with_regime(
            ctx,
            header,
            &comp.name,
            target_cfg.post_block_norms,
            false,
            |loc, dst| {
                ckpt.bytes_into(loc, dst)
                    .map_err(|e| Error::Weights(format!("draft cozytensors read failed: {e}")))
            },
        )?;
        return Ok(Arc::new(bank));
    }

    let file = File::open(draft_path).map_err(Error::Io)?;
    let mut r = BufReader::new(file);
    let header = parse_gguf_header(&mut r)?;
    let mut bank = GgmlWeightBank::new();

    for meta in &header.tensors {
        if meta.name.starts_with("v.")
            || meta.name.starts_with("mm.")
            || meta.name.starts_with("visual.")
        {
            continue;
        }
        let gtype = GgmlType::from_raw(meta.ggml_type).ok_or_else(|| {
            Error::Unsupported(format!(
                "draft GGUF tensor {:?} uses unsupported ggml_type {}",
                meta.name, meta.ggml_type
            ))
        })?;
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

        let canonical_key =
            canonicalize_qwen_tensor_key(&meta.name, target_cfg.post_block_norms);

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

        if canonical_key.ends_with(".mlp.shared_expert_gate.weight") && shape.len() == 1 {
            shape = vec![1, shape[0]];
        } else if (canonical_key.ends_with(".linear_attn.conv1d.weight")
            || canonical_key.ends_with(".ple.conv1d.weight"))
            && shape.len() == 3
            && shape[1] == 1
        {
            shape = vec![shape[0], shape[2]];
        } else if shape.len() == 2
            && (canonical_key.ends_with(".hc_attn.norm.weight")
                || canonical_key.ends_with(".hc_ffn.norm.weight")
                || canonical_key == "model.output_hc.norm.weight"
                || canonical_key.ends_with(".nextn.hc_head_norm.weight")
                || canonical_key.ends_with(".ple.norm_key.weight")
                || canonical_key.ends_with(".ple.norm_query.weight")
                || canonical_key.ends_with(".ple.norm_conv.weight"))
        {
            shape = vec![shape[0] * shape[1]];
        }

        if gtype.is_mmvq_mmq_weight() && shape.len() >= 2 {
            bank.register_ggml_raw(ctx, canonical_key, shape, gtype, &raw)?;
        } else {
            let dt = ggml_type_to_plain_dtype(gtype)?;
            let mut dev = ctx.alloc_persistent(shape.as_slice(), dt)?;
            let host = Tensor::from_host_bytes(raw, shape.as_slice(), dt)?;
            copy_into(ctx, &host, &mut dev)?;
            bank.register_plain_tensor(canonical_key, shape, dev)?;
        }
    }

    Ok(Arc::new(bank))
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
) -> Result<(Arc<dyn PromptTokenizer>, Option<QwenTokenizer>)> {
    let tok = preferred.ok_or_else(|| Error::Config(
        "real checkpoints require a usable tokenizer.json or embedded GGUF tokenizer".into()
    ))?;
    Ok((Arc::new(tok.clone()), Some(tok)))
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
            } else if arr.iter().all(|v| v.as_u64().is_some()) {
                GgufValue::U64Array(arr.iter().filter_map(|v| v.as_u64()).collect())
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
    let mut model = QwenLmModel::load(cfg, &loader)?;
    model.ple_scale = bank.ple_scale();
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
            resolve_tokenizer(sibling_tok.or(embedded_tok))?;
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
            resolve_tokenizer(embedded_tok)?;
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
                resolve_tokenizer(embedded_tok)?;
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
                resolve_tokenizer(sibling_tok.or(embedded_tok))?;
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
                resolve_tokenizer(sibling_tok)?;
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

/// Device-wide samples include other tenants. Never use a CPU allocation estimate as GPU evidence.
struct VramSamples {
    stop: std::sync::mpsc::Sender<()>,
    worker: std::thread::JoinHandle<Result<u64>>,
}

impl VramSamples {
    fn start(engine: &Arc<Engine>) -> Result<Option<Self>> {
        if !engine.is_cuda() { return Ok(None); }
        let engine = Arc::clone(engine);
        let (stop, rx) = std::sync::mpsc::channel();
        let worker = std::thread::Builder::new().name("qwen-vram".into()).spawn(move || {
            let mut peak = 0;
            loop {
                let (used, _) = engine.mem_info().ok_or_else(|| Error::Runtime("missing GPU memory telemetry".into()))?;
                peak = peak.max(used);
                if !matches!(rx.recv_timeout(std::time::Duration::from_millis(5)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)) {
                    return Ok(peak);
                }
            }
        }).map_err(Error::Io)?;
        Ok(Some(Self { stop, worker }))
    }

    fn finish(samples: Option<Self>, engine: &Engine) -> Result<f64> {
        let Some(Self { stop, worker }) = samples else { return Ok(0.0) };
        drop(stop);
        let peak = worker.join().map_err(|_| Error::Runtime("GPU sampling worker exited".into()))??;
        Ok(sample_used_vram_mib(engine, 0).max(peak as f64 / 1048576.0))
    }
}

fn weight_encoding(bundle: &LoadedBundle) -> String {
    let Some(bank) = bundle.ggml_bank.as_ref() else { return bundle.quant.clone() };
    // quant_summary() alone folds mixed q4_k_m and uniform q4_k into the same name.
    let mut hash = cozytensors::sha256::Sha256::new();
    for name in bank.keys() {
        if let Some(weight) = bank.get(name) {
            let format = match &weight.format {
                qwen_lm::LoadedWeightFormat::Ggml { ggml_type, .. } => format!("{ggml_type:?}"),
                other => format!("{other:?}"),
            };
            hash.update(format!("{name}\0{format}\n").as_bytes());
        }
    }
    format!("{}:{}", bundle.quant, cozytensors::sha256::hex(&hash.finish()))
}

#[derive(Default)]
struct LogitDiff {
    max: f32,
    sum: f64,
    count: usize,
}

impl LogitDiff {
    fn compare(&mut self, a: &[f32], b: &[f32], vocab: usize) -> Result<()> {
        if vocab == 0 || a.len() != vocab || b.len() != vocab {
            return Err(Error::Config(format!(
                "logit shape mismatch: {:?} vs {:?}, expected {vocab}", a.len(), b.len()
            )));
        }
        if a.iter().chain(b).any(|x| !x.is_finite()) {
            return Err(Error::Config("non-finite logits".into()));
        }
        for (x, y) in a.iter().zip(b) {
            let diff = (x - y).abs();
            if !diff.is_finite() {
                return Err(Error::Config("logit difference overflow".into()));
            }
            self.max = self.max.max(diff);
            self.sum += f64::from(diff);
        }
        self.count += vocab;
        Ok(())
    }

    fn mean(&self) -> f64 {
        self.sum / self.count as f64
    }
}

#[derive(Debug, Default, Serialize)]
struct GraphVerification {
    max_abs_diff: f32,
    mean_abs_diff: f64,
    replays_by_width: BTreeMap<usize, u64>,
}

impl GraphVerification {
    fn observe(&mut self, width: usize, cuda: bool, outcome: GraphRunOutcome) {
        let count = self.replays_by_width.entry(width).or_default();
        if cuda && outcome == GraphRunOutcome::Replayed {
            *count += 1;
        }
    }

    fn passed(&self, width: usize) -> bool {
        self.replays_by_width.contains_key(&width)
            && self.replays_by_width.values().all(|&n| n > 0)
            && (0.0..=1e-3).contains(&self.max_abs_diff)
            && (0.0..=1e-3).contains(&self.mean_abs_diff)
    }
}

fn decoder_for(
    model: &QwenLmModel,
    bank: Option<&GgmlWeightBank>,
    draft_bank: Option<Arc<GgmlWeightBank>>,
    synthetic: bool,
    steps: usize,
    regime: MemoryRegime,
) -> Result<MtpSpeculativeDecoder> {
    let has_external_draft = draft_bank.is_some();
    let decoder = MtpSpeculativeDecoder::new_with_draft(model, bank, draft_bank, steps, regime)?;
    if steps > 0 && synthetic && !has_external_draft
        && decoder.disabled_reason() == Some(MtpDisableReason::NoMtpWeightsInCheckpoint)
    {
        return MtpSpeculativeDecoder::with_synthetic_carry_fallback(steps, regime);
    }
    if (!synthetic || has_external_draft) && steps > 0 && regime.allows_mtp()
        && (!decoder.is_enabled() || decoder.weights().is_none() || decoder.active_steps() != steps)
    {
        return Err(Error::Config(format!("requested MTP unavailable: {:?}", decoder.disabled_reason())));
    }
    Ok(decoder)
}

/// Initial scratch reservation (16 MiB, grows on demand in 2 MiB VMM increments).
const INITIAL_SCRATCH_BYTES: usize = 16 * 1024 * 1024;

fn begin_prefill_ctx(engine: &Arc<Engine>, decode_ctx: &mut StepCtx) -> Result<StepCtx> {
    if engine.is_cuda() {
        decode_ctx.release_idle_run_leases()?;
        engine.release_ephemeral_buffers();
    }
    StepCtx::with_engine(Arc::clone(engine), INITIAL_SCRATCH_BYTES)
}

fn finish_prefill_ctx(engine: &Arc<Engine>, prefill_ctx: StepCtx, decode_ctx: &mut StepCtx) {
    drop(prefill_ctx);
    let _ = engine.trim_device_graph_mempool();
    decode_ctx.begin_step();
}

#[allow(clippy::too_many_arguments)]
fn verify_graph(
    ctx: &mut StepCtx, model: &QwenLmModel, bank: Option<&GgmlWeightBank>,
    decoder: &mut MtpSpeculativeDecoder, prompt: &[u32], kv_dtype: KvDType,
    capacity: usize, grammar: Option<GrammarState>, warmup: usize,
) -> Result<GraphVerification> {
    let mode = decoder.recommended_step_mode();
    let mut eager = QwenDecodeSession::new(
        ctx, model, "verify-eager", 101, mode, kv_dtype, capacity, grammar.clone(), false,
    )?;
    let eos = grammar.as_ref().map(GrammarState::eos_token);
    let mut graph = QwenDecodeSession::new(
        ctx, model, "verify-graph", 102, mode, kv_dtype, capacity, grammar, true,
    )?;
    if decoder.is_enabled() {
        eager.warm_nextn_with_draft(model, bank, decoder.draft_bank())?;
        graph.warm_nextn_with_draft(model, bank, decoder.draft_bank())?;
    }
    let engine = Arc::clone(ctx.engine());
    let prefill_ctx = begin_prefill_ctx(&engine, ctx)?;
    let mut left = eager.prefill_prompt(&prefill_ctx, model, bank, prompt)?;
    let mut right = graph.prefill_prompt(&prefill_ctx, model, bank, prompt)?;
    finish_prefill_ctx(&engine, prefill_ctx, ctx);
    let mut diff = LogitDiff::default();
    diff.compare(&left, &right, model.config.vocab_size)?;
    let mut result = GraphVerification::default();
    let cuda = ctx.engine().is_cuda() && bank.is_some() && strassen::nn::has_ggml_ops(ctx);
    let mut step = |s: &mut QwenDecodeSession, logits: &[f32]| -> Result<_> {
        let params = SamplingParams::greedy();
        if decoder.is_enabled() {
            let (out, next) = decoder.step_from_logits(ctx, s, model, bank, logits, params, eos, None)?;
            Ok((out.committed_tokens, out.drafts_proposed + 1, out.graph_outcome.step_outcome, out.hit_eos, next))
        } else {
            let (out, next) = s.step_from_logits(ctx, model, bank, logits, params, eos, None)?;
            Ok((out.committed_tokens, 1, out.graph_outcome.step_outcome, out.hit_eos, next))
        }
    };
    for _ in 0..warmup.max(4) {
        let (a, ma, _, stop, an) = step(&mut eager, &left)?;
        let (b, mb, outcome, stop_b, bn) = step(&mut graph, &right)?;
        if a != b || ma != mb || stop != stop_b || a.is_empty() {
            return Err(Error::Config("eager and graph token or verification width mismatch".into()));
        }
        result.observe(mb, cuda, outcome);
        diff.compare(&an, &bn, model.config.vocab_size)?;
        left = an;
        right = bn;
        if stop { break; }
    }
    let stats = graph.graph_cache.stats();
    if cuda && (stats.any_eager_segments || stats.max_captured_segments != 1) {
        return Err(Error::Config("verification did not capture a complete CUDA graph".into()));
    }
    decoder.reset_stats();
    result.max_abs_diff = diff.max;
    result.mean_abs_diff = diff.mean();
    Ok(result)
}


struct StreamedRunMetrics {
    generated: Vec<u32>, prefill_s: f64, ttft_ms: f64, first_internal_token_ms: Option<f64>,
    first_visible_delta_ms: Option<f64>, final_token_ms: f64, decode_s: f64, peak_vram_mib: f64,
    graph_replays: u64, graph_replays_by_width: BTreeMap<usize, u64>, host_readback_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
fn run_shared_streaming_timed(
    engine: &Arc<Engine>, ctx: &mut StepCtx, session: &mut QwenDecodeSession, model: &QwenLmModel,
    bank: Option<&GgmlWeightBank>, prompt_tokens: &[u32], limit: usize, eos: Option<u32>, params: SamplingParams,
    mut streamed_runtime: Option<&mut StreamedExpertRuntime>, mut mtp_decoder: Option<&mut MtpSpeculativeDecoder>,
    measured: bool, mut token_bytes: impl FnMut(u32) -> Vec<u8>,
) -> Result<StreamedRunMetrics> {
    if let Some(d) = mtp_decoder.as_deref_mut() { d.reset_stats(); }
    if let Some(rt) = streamed_runtime.as_deref_mut() { rt.reset_stats(false); }
    let (samples, rb0, mut pctx) = (if measured { VramSamples::start(engine)? } else { None }, session.host_readback_bytes(), Some(begin_prefill_ctx(engine, ctx)?));
    engine.sync_compute()?;
    let (t_req, mut probe, prefill) = (Instant::now(), Some(stream::NativeProbe::start(prompt_tokens, limit).map_err(Error::Io)?), Instant::now());
    let ptoks = probe.as_ref().expect("probe").prompt.clone();
    let logits = session.prefill_prompt_with_regime(pctx.as_ref().expect("pctx"), model, bank, &ptoks, bank.and_then(GgmlWeightBank::host_ple), streamed_runtime.as_deref_mut())?;
    engine.sync_compute()?;
    let prefill_s = prefill.elapsed().as_secs_f64().max(1e-9);
    let gen_req = DecodeGenerateRequest { max_new_tokens: limit, eos_token_id: eos, stop_sequence: None, draft_override: None, sampling: params };
    let (mut sbuf, mut tfilt, mut ttft_ms, mut fi_ms, mut fv_ms, mut dec_t0) = (StopStreamBuffer::new(&[]), ThinkStreamFilter::new(false), 0.0, None, None, None);
    let out = session.decode_streaming_from_logits(ctx, model, bank, logits, streamed_runtime, mtp_decoder, &gen_req, |tok| {
        if let Some(p) = probe.take() {
            ttft_ms = p.emit(tok).map_err(Error::Io)?.as_secs_f64() * 1000.0; fi_ms = Some(ttft_ms);
            if let Some(pc) = pctx.take() { drop(pc); let _ = engine.trim_device_graph_mempool(); }
            dec_t0 = Some(Instant::now());
        }
        let b = token_bytes(tok);
        if !b.is_empty() { let (c, _) = sbuf.push_bytes(&b); if !tfilt.push(&c).is_empty() && fv_ms.is_none() { fv_ms = Some(t_req.elapsed().as_secs_f64() * 1000.0); } }
        Ok(true)
    })?;
    if let Some(pc) = pctx.take() { finish_prefill_ctx(engine, pc, ctx); }
    let rem = sbuf.finish();
    if (!tfilt.push(&rem).is_empty() || !tfilt.finish().is_empty()) && fv_ms.is_none() { fv_ms = Some(t_req.elapsed().as_secs_f64() * 1000.0); }
    engine.sync_compute()?;
    Ok(StreamedRunMetrics {
        generated: out.generated_tokens, prefill_s, ttft_ms, first_internal_token_ms: fi_ms, first_visible_delta_ms: fv_ms,
        final_token_ms: t_req.elapsed().as_secs_f64() * 1000.0, decode_s: dec_t0.map_or(1e-9, |s| s.elapsed().as_secs_f64().max(1e-9)),
        peak_vram_mib: VramSamples::finish(samples, engine)?, graph_replays: out.graph_replays,
        graph_replays_by_width: out.graph_replays_by_width, host_readback_bytes: session.host_readback_bytes().saturating_sub(rb0),
    })
}

fn run_decode(args: &DecodeArgs) -> Result<DecodeReport> {
    let vram_cap_bytes = args.vram_cap_mib.map(|m| m.saturating_mul(1048576));
    let effective_vram_gib = args
        .vram_gib
        .or_else(|| args.vram_cap_mib.map(|m| (m as f64) / 1024.0));
    let (engine, device_label) =
        build_engine(effective_vram_gib, args.force_cpu, args.sidecar.as_deref())?;
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), INITIAL_SCRATCH_BYTES)?;
    engine.sync_compute()?;
    let load = Instant::now();
    let bundle = load_model_bundle_with_options(
        &engine,
        &ctx,
        &args.model,
        LoadOptions {
            vram_cap_bytes,
            force_host_ple: args.host_ple,
        },
    )?;
    let (draft_bank, draft_identity) = match args.draft_model.as_deref() {
        Some(p) => (Some(load_draft_gguf_bank(&ctx, p, &bundle.model.config)?), Some(compute_draft_identity(p)?)),
        None => (None, None),
    };
    engine.sync_compute()?;
    let load_ms = load.elapsed().as_secs_f64() * 1000.0;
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

    // Only the bounded streaming regime may disable MTP for a real model.
    let mut mtp_decoder = decoder_for(
        &bundle.model, bank_ref, draft_bank.clone(), bundle.is_synthetic, args.mtp_draft, memory_regime,
    )?;

    // An untimed, disposable session exercises the same model, sampling and grammar.
    // Nothing it commits may leak into the user's measured answer or TTFT.
    let eos = grammar.as_ref().map(GrammarState::eos_token);
    let mode = mtp_decoder.recommended_step_mode();
    let max_seq_len = (prompt_tokens.len() + args.warmup.max(args.max_tokens) + 64).max(128);
    let verification = if args.verify_graph {
        if streamed_runtime.is_some() || !engine.is_cuda() || mtp_decoder.active_steps() != args.mtp_draft {
            return Err(Error::Config("requested CUDA verification mode is unavailable".into()));
        }
        let result = verify_graph(
            &mut ctx, &bundle.model, bank_ref, &mut mtp_decoder, &prompt_tokens,
            args.kv_dtype, max_seq_len, grammar.clone(), 4,
        )?;
        if !result.passed(args.mtp_draft + 1) {
            return Err(Error::Config(format!("CUDA replay verification failed: {result:?}")));
        }
        Some(result)
    } else {
        None
    };
    if verification.is_some() && engine.is_cuda() {
        ctx.release_idle_run_leases()?;
        engine.release_ephemeral_buffers();
        let _ = engine.release_cudnn_scratch();
    }
    engine.sync_compute()?;
    let init_start = Instant::now();
    let mut session = QwenDecodeSession::new(
        &ctx, &bundle.model, "bench-main", 1, mode, args.kv_dtype, max_seq_len,
        grammar.clone(), args.graph && streamed_runtime.is_none(),
    )?;
    session.warm_nextn_with_draft(&bundle.model, bank_ref, draft_bank.as_deref())?;
    engine.sync_compute()?;
    let session_init_ms = init_start.elapsed().as_secs_f64() * 1000.0;
    let params = SamplingParams::default();
    let tok_bytes = |tok: u32| -> Vec<u8> {
        if let Some(qt) = bundle.qwen_tokenizer.as_ref() {
            let inner = qt.inner();
            if inner.is_special_token(tok) && !inner.id_to_token(tok).is_some_and(|s| matches!(s, "<think>" | "</think>" | "<|channel>" | "<channel|>" | "<|thought|>" | "<|/thought|>" | "<unused94>" | "<unused95>")) { Vec::new() }
            else { inner.decode_token_bytes(tok).unwrap_or_default() }
        } else { decode_token_ids(&[tok], None, bundle.gguf_vocab.as_deref()).into_bytes() }
    };
    if args.warmup > 0 {
        let _ = run_shared_streaming_timed(&engine, &mut ctx, &mut session, &bundle.model, bank_ref, &prompt_tokens, args.warmup.saturating_add(1), eos, params, streamed_runtime.as_mut(), mtp_decoder.is_enabled().then_some(&mut mtp_decoder), false, &tok_bytes)?;
        session.reset(&ctx, &bundle.model, grammar.clone())?;
    }
    let m = run_shared_streaming_timed(&engine, &mut ctx, &mut session, &bundle.model, bank_ref, &prompt_tokens, args.max_tokens, eos, params, streamed_runtime.as_mut(), mtp_decoder.is_enabled().then_some(&mut mtp_decoder), true, &tok_bytes)?;
    let (generated, prefill_tok_s, ttft_ms, first_internal_token_ms, first_visible_delta_ms, final_token_ms, decode_s, peak_vram_mib, timed_replays, host_readback_bytes) =
        (m.generated, prompt_tokens.len() as f64 / m.prefill_s, m.ttft_ms, m.first_internal_token_ms, m.first_visible_delta_ms, m.final_token_ms, m.decode_s, m.peak_vram_mib, m.graph_replays, m.host_readback_bytes);
    let measured = generated.len().saturating_sub(1) as f64;
    let decode_tok_s = measured / decode_s;
    let decode_ms_per_tok = if measured == 0.0 { 0.0 } else { 1000.0 * decode_s / measured };
    let mtp_stats = mtp_decoder.is_enabled().then(|| mtp_decoder.stats());
    let mtp_accept_rate = mtp_stats.map(|st| st.accept_rate());
    let mtp_mean_tokens_per_step = mtp_stats.map(|st| st.mean_tokens_per_step());
    let mtp_greedy_matches_baseline = if mtp_decoder.is_enabled() {
        let proof = mtp_decoder.verify_greedy_parity_against_baseline(
            &mut ctx, &bundle.model, bank_ref, &prompt_tokens, args.max_tokens,
            eos, grammar.clone(), args.kv_dtype, max_seq_len, args.graph,
        )?;
        // Compare the actual timed answer as well as both independent reruns.
        Some(proof.mtp_greedy_matches_baseline && proof.baseline_tokens == generated)
    } else { None };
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
        session_init_ms,
        ttft_ms,
        first_internal_token_ms,
        first_visible_delta_ms,
        final_token_ms,
        decode_tok_s,
        decode_ms_per_tok,
        graph_captures: stats.step.captures,
        graph_replays: timed_replays,
        host_readback_bytes,
        graph_segments: reported_segments,
        graph_has_eager_segments: stats.any_eager_segments || streamed_stats.is_some(),
        graph_max_abs_diff: verification.as_ref().map(|v| v.max_abs_diff),
        graph_mean_abs_diff: verification.as_ref().map(|v| v.mean_abs_diff),
        verification_replays_by_width: verification.map(|v| v.replays_by_width),
        load_ms,
        peak_vram_mib,
        draft_identity,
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
    engine: &Arc<Engine>, ctx: &mut StepCtx, model: &QwenLmModel,
    bank: Option<&GgmlWeightBank>, seed_tokens: &[u32], requested_ctx: usize,
    args: &QualifyArgs, decoder: &mut MtpSpeculativeDecoder, tokenizer: Option<&QwenTokenizer>,
) -> Result<ContextDecodeGate> {
    let warmup_tokens = args.warmup.max(4).saturating_mul(args.mtp_steps + 1);
    let capacity = requested_ctx.saturating_add(warmup_tokens.max(args.max_tokens)).saturating_add(32);
    if capacity > model.config.max_position_embeddings || args.max_tokens < 2 {
        return Err(Error::Config("qualification needs two or more tokens and sufficient context".into()));
    }
    let prompt = if let Some(tok) = tokenizer {
        // Encode a single text. Concatenating independently tokenized sentences
        // can change BPE boundaries when stock llama.cpp re-encodes the text.
        let corpus = "The quick brown fox jumps over the lazy dog in Rust. ".repeat(requested_ctx / 8 + 1);
        let mut ids = tok.encode(&corpus);
        ids.truncate(requested_ctx);
        if ids.len() != requested_ctx || ids.iter().any(|&id| id as usize >= model.config.vocab_size)
            || tok.encode(&tok.decode(&ids, false)) != ids
        {
            return Err(Error::Config("qualification prompt did not round-trip through the tokenizer".into()));
        }
        ids
    } else {
        make_repeated_prompt_tokens(seed_tokens, requested_ctx, model.config.vocab_size)
    };
    let verify = verify_graph(ctx, model, bank, decoder, &prompt, args.kv_dtype, capacity, None, args.warmup)?;
    let digest = |tokens: &[u32]| -> Result<String> {
        let ids = serde_json::to_vec(tokens).map_err(|e| Error::Config(e.to_string()))?;
        Ok(cozytensors::sha256::hex(&cozytensors::sha256::digest(&ids)))
    };
    // Verification sessions have dropped before measuring a single user's decode.
    if engine.is_cuda() {
        ctx.release_idle_run_leases()?;
        engine.release_ephemeral_buffers();
        let _ = engine.release_cudnn_scratch();
    }
    engine.sync_compute()?;
    let samples = VramSamples::start(engine)?;
    let init_start = Instant::now();
    let mut sess = QwenDecodeSession::new(
        ctx, model, "qualify-ctx", 303, decoder.recommended_step_mode(), args.kv_dtype,
        capacity, None, true,
    )?;
    sess.warm_nextn_with_draft(model, bank, decoder.draft_bank())?;
    let params = SamplingParams::greedy();
    let cuda = engine.is_cuda() && bank.is_some() && strassen::nn::has_ggml_ops(ctx);
    {
        let warm_prefill_ctx = begin_prefill_ctx(engine, ctx)?;
        let warm_logits = sess.prefill_prompt(&warm_prefill_ctx, model, bank, &prompt[..prompt.len().min(8)])?;
        finish_prefill_ctx(engine, warm_prefill_ctx, ctx);
        let warm_req = DecodeGenerateRequest { max_new_tokens: args.warmup.max(4).saturating_mul(args.mtp_steps + 1) + 1, eos_token_id: None, stop_sequence: None, draft_override: None, sampling: params };
        let _ = sess.decode_streaming_from_logits(ctx, model, bank, warm_logits, None, decoder.is_enabled().then_some(&mut *decoder), &warm_req, |_| Ok(true))?;
        sess.reset(ctx, model, None)?;
        decoder.reset_stats();
    }
    engine.sync_compute()?;
    let session_init_ms = init_start.elapsed().as_secs_f64() * 1000.0;
    let m = run_shared_streaming_timed(
        engine, ctx, &mut sess, model, bank, &prompt, args.max_tokens, None, params, None,
        decoder.is_enabled().then_some(&mut *decoder), false,
        |tok| tokenizer.map_or_else(|| tok.to_string().into_bytes(), |qt| qt.inner().decode_token_bytes(tok).unwrap_or_default()),
    )?;
    let generated = m.generated;
    let decode_tokens = generated.len().saturating_sub(1);
    let stats = sess.graph_cache.stats();
    let timed = GraphVerification { max_abs_diff: 0.0, mean_abs_diff: 0.0, replays_by_width: m.graph_replays_by_width };
    let width = args.mtp_steps + 1;
    let passed = decoder.active_steps() == args.mtp_steps && verify.passed(width)
        && timed.passed(width) && stats.max_captured_segments == 1 && !stats.any_eager_segments
        && (!cuda || stats.step.replays > 0);
    Ok(ContextDecodeGate {
        measurement: ContextProof {
            prompt_tokens: prompt.len(), generated_tokens: generated.len(),
            prompt_ids_sha256: digest(&prompt)?, generated_ids_sha256: digest(&generated)?,
            streamed_ttft: true, ttft_ms: m.ttft_ms,
            prefill_tok_s: prompt.len() as f64 / m.prefill_s, decode_tok_s: decode_tokens as f64 / m.decode_s,
            peak_vram_mib: VramSamples::finish(samples, engine)?,
            graph_segments: stats.max_captured_segments, graph_has_eager_segments: stats.any_eager_segments,
            graph_replays_by_width: verify.replays_by_width, timed_replays_by_width: timed.replays_by_width,
            graph_max_abs_diff: verify.max_abs_diff, graph_mean_abs_diff: verify.mean_abs_diff,
        },
        first_token: generated[0], session_init_ms, prefill_ms: m.prefill_s * 1000.0,
        first_internal_token_ms: m.first_internal_token_ms, first_visible_delta_ms: m.first_visible_delta_ms,
        final_token_ms: m.final_token_ms, graph_replays: m.graph_replays, host_readback_bytes: m.host_readback_bytes,
        decode_tokens, prompt_text: tokenizer.map(|t| t.decode(&prompt, false)), passed,
    })
}

/// Complete `qwen-bench qualify` D3 qualification suite covering every `cr-401` §5 / `cr-417` /
/// `cr-421` gate in a single structured JSON table.
fn run_qualify(args: &QualifyArgs) -> Result<QualifyReport> {
    let budget = args.vram_cap_mib.map(|m| m as f64 / 1024.0).into_iter()
        .chain(args.gpu_vram_gib).reduce(f64::min);
    let (engine, device_label) = build_engine(budget, args.force_cpu, args.sidecar.as_deref())?;
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), INITIAL_SCRATCH_BYTES)?;
    let previous = args.swap_from.as_deref().map(|path| load_model_bundle(&engine, &ctx, path)).transpose()?;
    engine.sync_compute()?;
    let swap = previous.as_ref().map(|_| Instant::now());
    drop(previous);
    engine.sync_compute()?;
    let samples = VramSamples::start(&engine)?;
    let load = Instant::now();
    let bundle = load_model_bundle_with_options(&engine, &ctx, &args.model, LoadOptions {
        vram_cap_bytes: budget.map(|g| (g * 1073741824.0) as usize), force_host_ple: false,
    })?;
    if bundle.streamed_experts.is_some() {
        return Err(Error::Config("streamed expert routing cannot qualify as a monolithic replay".into()));
    }
    // Q2: external draft checkpoint loading & content identity MUST sit INSIDE the load timer
    // and peak VRAM sampling boundary!
    let (draft_bank, draft_identity) = match args.draft_model.as_deref() {
        Some(p) => (Some(load_draft_gguf_bank(&ctx, p, &bundle.model.config)?), Some(compute_draft_identity(p)?)),
        None => (None, None),
    };
    engine.sync_compute()?;
    let load_ms = load.elapsed().as_secs_f64() * 1000.0;
    let swap_ms = swap.map(|t| t.elapsed().as_secs_f64() * 1000.0);
    let load_peak_vram_mib = VramSamples::finish(samples, &engine)?;
    let bank_ref = bundle.ggml_bank.as_ref();
    let seed = bundle.tokenizer.tokenize("The quick brown fox jumps over the lazy dog in Rust.", 128)?.input_ids;
    if seed.is_empty() || seed.iter().any(|&x| x as usize >= bundle.model.config.vocab_size) {
        return Err(Error::Config("invalid qualification prompt tokens".into()));
    }
    let base_regime = bank_ref.map_or(MemoryRegime::Resident, GgmlWeightBank::memory_regime);
    let mut mtp_dec = decoder_for(
        &bundle.model, bank_ref, draft_bank.clone(), bundle.is_synthetic, args.mtp_steps, base_regime,
    )?;
    if args.mtp_steps > 0 && base_regime.allows_mtp() && (!mtp_dec.is_enabled() || mtp_dec.active_steps() != args.mtp_steps) {
        return Err(Error::Config(format!("qualification requested --mtp-steps {} under {:?} but MTP downgraded ({:?})", args.mtp_steps, base_regime, mtp_dec.disabled_reason())));
    }
    let mut measure = |len| measure_context_decode_gate(
        &engine, &mut ctx, &bundle.model, bank_ref, &seed, len, args, &mut mtp_dec, bundle.qwen_tokenizer.as_ref(),
    );
    let ctx_1k = measure(args.ctx_short)?;
    let ctx_16k = measure(args.ctx_long)?;

    // 3. `63 / 64 / 65` GDN chunk / prefill boundary parity check!
    let mut prefill_diff = LogitDiff::default();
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
        prefill_diff.compare(&le, &lg, bundle.model.config.vocab_size)?;
    }
    let prefill_boundary_63_64_65 = BoundaryParityGate {
        passed: prefill_lens == [63, 64, 65] && prefill_diff.max <= 1e-3,
        lengths_checked: prefill_lens,
        max_abs_diff: prefill_diff.max,
        zero_recapture_verified: None, // prefill does not exercise decode graph reuse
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
    let mut kv_ref = QwenDecodeSession::new(
        &ctx, &bundle.model, "kv-reference", 411, DecodeStepMode::SingleStepOverlap,
        args.kv_dtype, kv_cap, None, false,
    )?;
    let mut ref_logits = kv_ref.prefill_prompt(&ctx, &bundle.model, bank_ref, &kv_prompt)?;
    let mut kv_diff = LogitDiff::default();
    kv_diff.compare(&kv_logits, &ref_logits, bundle.model.config.vocab_size)?;
    let mut kv_lens = vec![kv_sess.session.decode.pos_c];
    for _ in 0..4 {
        let mut step = |session: &mut QwenDecodeSession, logits: &[f32]| session.step_from_logits(
            &mut ctx, &bundle.model, bank_ref, logits, SamplingParams::greedy(), None, None,
        );
        let (expected, re) = step(&mut kv_ref, &ref_logits)?;
        let (observed, nl) = step(&mut kv_sess, &kv_logits)?;
        if expected.committed_tokens != observed.committed_tokens {
            return Err(Error::Config("KV boundary token mismatch".into()));
        }
        kv_lens.push(kv_sess.session.decode.pos_c);
        kv_diff.compare(&nl, &re, bundle.model.config.vocab_size)?;
        (kv_logits, ref_logits) = (nl, re);
    }
    let kv_stats = kv_sess.graph_cache.stats();
    let zero_recap = engine.is_cuda() && kv_stats.step.captures == 1 && kv_stats.step.replays > 0;
    let kv_boundary_255_256_257 = BoundaryParityGate {
        passed: zero_recap && kv_lens.starts_with(&[255, 256, 257]) && kv_diff.max <= 1e-3,
        lengths_checked: kv_lens,
        max_abs_diff: kv_diff.max,
        zero_recapture_verified: Some(zero_recap),
    };
    drop((kv_ref, kv_sess));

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
            + INITIAL_SCRATCH_BYTES;
        let prefill_ctx = begin_prefill_ctx(&engine, &mut ctx)?;
        engine.sync_compute()?;
        let t0 = Instant::now();
        let l_logits = lsess.prefill_prompt(&prefill_ctx, &bundle.model, bank_ref, &ltoks)?;
        engine.sync_compute()?;
        let pre_ms = t0.elapsed().as_secs_f64() * 1000.0;
        finish_prefill_ctx(&engine, prefill_ctx, &mut ctx);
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
            passed: eff_long == req_long && l_logits.len() == bundle.model.config.vocab_size && l_logits.iter().all(|v| v.is_finite()),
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
    mtp_dec.reset_stats();
    // Repeated throughput prompts can produce only accepted drafts. Also
    // exercise ordinary prose, rejection and the entire requested continuation.
    let mtp_prompt = match bundle.qwen_tokenizer.as_ref() {
        Some(tok) => tok.encode("In a small town beside the sea, the old clockmaker noticed"),
        None => make_repeated_prompt_tokens(&seed, 8, bundle.model.config.vocab_size),
    };
    let proof_tokens = args.max_tokens.max(4);
    let proof_capacity = mtp_prompt.len().saturating_add(proof_tokens)
        .saturating_add(mtp_dec.active_steps()).max(128);
    let mtp_comparison = mtp_dec.verify_greedy_parity_against_baseline(
        &mut ctx,
        &bundle.model,
        bank_ref,
        &mtp_prompt,
        proof_tokens,
        None,
        None,
        args.kv_dtype,
        proof_capacity,
        true,
    )?;
    if args.mtp_steps > 0 && base_regime.allows_mtp() && (!mtp_comparison.mtp_enabled || mtp_comparison.active_steps != args.mtp_steps) {
        return Err(Error::Config(format!("qualification requested --mtp-steps {} but MTP ran disabled ({:?})", args.mtp_steps, mtp_comparison.disabled_reason)));
    }

    // This bounded-slot fixture uses plain synthetic experts. It is never evidence of a
    // real checkpoint fitting a given cap. Real qualification measures the loaded regime.
    let streamed_experts_6gib = if bundle.is_synthetic && model_has_moe(&bundle.model.config) {
        let store = HostExpertStore::from_model_f32(&ctx, &bundle.model)?;
        let slot_bytes = store.max_device_slot_bytes().max(1);
        let vram_cap_mib = args.vram_cap_mib.unwrap_or(6144);
        let cap_bytes = vram_cap_mib.saturating_mul(1048576).min(slot_bytes * 2);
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
        let mut streamed_diff = LogitDiff::default();
        streamed_diff.compare(&rl, &sl, bundle.model.config.vocab_size)?;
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
            streamed_diff.compare(&rnext, &snext, bundle.model.config.vocab_size)?;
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
            vram_cap_mib,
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

    let host_ple_stats = bank_ref.and_then(GgmlWeightBank::host_ple).map(HostPleTable::stats);
    let key = QualificationKey {
        model_revision: if bundle.is_synthetic { args.model.clone() } else {
            args.model_revision.clone().unwrap_or_default()
        },
        weight_encoding: weight_encoding(&bundle),
        draft_identity: draft_identity.clone(),
        gpu_arch: if engine.is_cuda() { format!("{:?}", engine.arch()) } else { "cpu".into() },
        os: match (engine.is_cuda(), std::env::consts::OS) {
            (true, "windows") => TargetPlatform::WindowsCuda,
            (true, "linux") => TargetPlatform::LinuxCuda,
            _ => TargetPlatform::Cpu,
        },
        memory_regime: base_regime,
        execution_impl: qwen_lm::selector::ExecutionImpl {
            mode: mtp_dec.recommended_step_mode(), kv_dtype: args.kv_dtype,
            checkpoint_has_mtp: draft_bank.is_some()
                || bundle.model.config.mtp.is_some()
                || bank_ref.is_some_and(|bank| {
                    bank.keys().any(|k| k.split('.').any(|name| matches!(name, "mtp" | "nextn")))
                }),
        },
    };
    let cap = budget.map(|gib| gib * 1024.0)
        .or_else(|| engine.mem_info().map(|(_, total)| total as f64 / 1048576.0));
    let observed_peak = ctx_1k.measurement.peak_vram_mib.max(ctx_16k.measurement.peak_vram_mib)
        .max(load_peak_vram_mib);
    // The scalar --llama-cpp-tok-s is diagnostic only. It cannot identify the
    // pinned comparator, checkpoint, implementation or either context.
    let mut selector = NativeLlmSelector::default();
    let d3_proof = if let Some(path) = &args.stock_baseline {
        let baseline: StockBaseline = serde_json::from_slice(&fs::read(path).map_err(Error::Io)?)
            .map_err(|e| Error::Config(format!("invalid stock baseline: {e}")))?;
        if baseline.key != key {
            return Err(Error::Config(format!("stock baseline key mismatch, expected {key:?}")));
        }
        let proof = qwen_lm::D3QualificationProof {
            baseline, ctx_1k: ctx_1k.measurement.clone(), ctx_16k: ctx_16k.measurement.clone(),
            verify_width: args.mtp_steps + 1,
            mtp_greedy_parity_verified: mtp_comparison.mtp_greedy_matches_baseline
                && mtp_comparison.baseline_tokens.len() == proof_tokens
                && mtp_comparison.mtp_enabled && mtp_comparison.active_steps == args.mtp_steps
                && mtp_comparison.stats.total_drafts_proposed > 0,
            boundary_parity_verified: prefill_boundary_63_64_65.passed && kv_boundary_255_256_257.passed,
            json_grammar_verified: json_grammar_check.enabled && json_grammar_check.valid,
            vram_cap_verified: cap.is_some_and(|mib| observed_peak > 0.0 && observed_peak <= mib),
            measured_commit_sha: args.commit_sha.clone().unwrap_or_default(),
        };
        if proof.meets_d3_cutover_gate() && !bundle.is_synthetic && engine.is_cuda()
            && ctx_1k.passed && ctx_16k.passed
            && long_ctx_smoke.as_ref().is_none_or(|g| g.passed)
            && streamed_experts_6gib.as_ref().is_none_or(|g| g.passed)
        {
            selector.record_qualification_proof(&key, proof.clone())?;
        }
        Some(proof)
    } else {
        None
    };
    let d3_selector_decision = selector.select(&key);
    let all_gates_passed = d3_selector_decision.meets_d3_gate;

    Ok(QualifyReport {
        model: bundle.display_name,
        arch: format!("{:?}", bundle.model.config.arch),
        quant: bundle.quant,
        device: device_label,
        memory_regime: base_regime.as_str().to_owned(),
        load_ms, swap_ms, load_peak_vram_mib, draft_identity,
        legacy_baseline_tok_s: args.llama_cpp_tok_s, d3_proof,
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
    if raw_args.first().is_some_and(|arg| arg == "stock-stream") {
        return match stream::stock(&raw_args[1..]) {
            Ok(report) => {
                println!("{report}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("stock stream failed: {err}");
                ExitCode::FAILURE
            }
        };
    }
    let cmd = match parse_args(&raw_args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let mut exit_code = ExitCode::SUCCESS;
    let result = match cmd {
        Command::Decode(args) => run_decode(&args).and_then(|rep| {
            serde_json::to_string_pretty(&rep)
                .map_err(|e| Error::Runtime(format!("JSON encode failed: {e}")))
        }),
        Command::Qualify(args) => run_qualify(&args).and_then(|rep| {
            if !rep.all_gates_passed {
                exit_code = ExitCode::FAILURE;
            }
            serde_json::to_string_pretty(&rep)
                .map_err(|e| Error::Runtime(format!("JSON encode failed: {e}")))
        }),
        Command::TeParity(args) => run_te_parity(&args).and_then(|rep| {
            serde_json::to_string_pretty(&rep)
                .map_err(|e| Error::Runtime(format!("JSON encode failed: {e}")))
        }),
        Command::PluginRun(args) => run_plugin_run(&args).and_then(|r| serde_json::to_string_pretty(&r).map_err(|e| Error::Runtime(e.to_string()))),
    };
    match result {
        Ok(json) => {
            println!("{json}");
            exit_code
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn parse_plugin_run_args(args: &[String]) -> std::result::Result<Command, String> {
    let (mut ck, mut ep, mut app, mut prompt, mut system) = (None, "ask".to_owned(), String::new(), String::new(), String::new());
    let (mut images, mut videos, mut loras, mut schema, mut max_tokens, mut temperature, mut thinking, mut vram_gib, mut sidecar, mut force_cpu) = (Vec::new(), Vec::new(), Vec::new(), None, 256u32, None, false, None, None, false);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint" | "--model" => ck = Some(next_val(args, &mut i, "--checkpoint")?.to_owned()),
            "--entrypoint" => ep = next_val(args, &mut i, "--entrypoint")?.to_owned(),
            "--application" | "--app" => app = next_val(args, &mut i, "--application")?.to_owned(),
            "--prompt" => prompt = next_val(args, &mut i, "--prompt")?.to_owned(),
            "--system" => system = next_val(args, &mut i, "--system")?.to_owned(),
            "--image" => images.push(PathBuf::from(next_val(args, &mut i, "--image")?)),
            "--video" => videos.push(PathBuf::from(next_val(args, &mut i, "--video")?)),
            "--schema" => schema = Some(next_val(args, &mut i, "--schema")?.to_owned()),
            "--lora" => loras.push(next_val(args, &mut i, "--lora")?.to_owned()),
            "--max-tokens" => max_tokens = next_val(args, &mut i, "--max-tokens")?.parse().map_err(|_| "invalid --max-tokens")?,
            "--temperature" => temperature = Some(next_val(args, &mut i, "--temperature")?.parse().map_err(|_| "invalid --temperature")?),
            "--thinking" => thinking = true,
            "--vram-gib" => vram_gib = Some(next_val(args, &mut i, "--vram-gib")?.parse().map_err(|_| "invalid --vram-gib")?),
            "--sidecar" => sidecar = Some(PathBuf::from(next_val(args, &mut i, "--sidecar")?)),
            "--cpu" => force_cpu = true,
            o => return Err(format!("unknown plugin-run argument: {o:?}")),
        }
        i += 1;
    }
    Ok(Command::PluginRun(PluginRunArgs { checkpoint: ck.ok_or("plugin-run requires --checkpoint <folder|store::ref>")?, entrypoint: ep, application: app, prompt, system, images, videos, schema, loras, max_tokens, temperature, thinking, vram_gib, sidecar, force_cpu }))
}

fn open_tensorfs_checkpoint(spec: &str) -> Result<Arc<tensorfs::store::Checkpoint>> {
    let werr = |e: tensorfs::store::Error| Error::Weights(e.to_string());
    let Some((root, target)) = spec.split_once("::") else { return Ok(Arc::new(tensorfs::store::Checkpoint::folder(Path::new(spec), None).map_err(werr)?)); };
    let st = tensorfs::store::ReadOnlyStore::open(root).map_err(werr)?;
    let hex = target.strip_prefix("sha256:").unwrap_or(target);
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) { return Ok(Arc::new(st.checkpoint_by_digest(hex).map_err(werr)?)); }
    let (nv, lane) = target.split_once(':').map_or((target, None), |(a, b)| (a, Some(b)));
    let (name, ver) = nv.split_once('@').map_or((nv, None), |(a, b)| (a, Some(b)));
    let m = st.get_ref(name).map_err(werr)?.ok_or_else(|| Error::Weights(format!("ref `{name}` not found")))?;
    let rel = ver.and_then(|v| m.releases.iter().find(|r| r.version == v)).or_else(|| m.releases.last()).ok_or_else(|| Error::Weights("no release".into()))?;
    let obj = lane.and_then(|l| rel.lanes.get(l)).or_else(|| rel.lanes.values().next()).ok_or_else(|| Error::Weights("no lane".into()))?;
    Ok(Arc::new(st.checkpoint(obj).map_err(werr)?))
}

fn run_plugin_run(args: &PluginRunArgs) -> Result<serde_json::Value> {
    use cozy_plugin_spec::{MediaKind, ModelOutput, OutputArtifact, ResolvedStagedMedia, StagedInputs};
    let (engine, device) = build_engine(args.vram_gib, args.force_cpu, args.sidecar.as_deref())?;
    let mut weights = WeightSlots::new();
    weights.insert_checkpoint("model", open_tensorfs_checkpoint(&args.checkpoint)?, None);
    if let Some(g) = args.vram_gib { weights.insert_resource(VRAM_CAP_BYTES_RESOURCE_KEY, Arc::new((g * 1_073_741_824.0) as u64)); }
    if !args.loras.is_empty() {
        let slots: Vec<_> = args.loras.iter().enumerate().map(|(i, s)| Ok(AdapterCheckpointSlot { slot_name: format!("lora_{i}"), checkpoint: open_tensorfs_checkpoint(s)? })).collect::<Result<_>>()?;
        weights.insert_resource(ADAPTER_SLOTS_RESOURCE_KEY, Arc::new(slots));
    }
    let mut staged = StagedInputs::new();
    let mut stage = |paths: &[PathBuf], pfx: &str, k: MediaKind| paths.iter().enumerate().map(|(i, p)| { let id = format!("{pfx}_{i}"); staged.insert(ResolvedStagedMedia::from_path(&id, k, p.clone())); serde_json::Value::String(id) }).collect::<Vec<_>>();
    let (img_ids, vid_ids) = (stage(&args.images, "img", MediaKind::Image), stage(&args.videos, "vid", MediaKind::Video));
    let mut payload = serde_json::json!({ "prompt": args.prompt, "system": args.system, "max_tokens": args.max_tokens, "thinking": args.thinking });
    if let Some(t) = args.temperature { payload["temperature"] = serde_json::json!(t); }
    if !img_ids.is_empty() { payload["images"] = serde_json::Value::Array(img_ids); }
    if !vid_ids.is_empty() { payload["videos"] = serde_json::Value::Array(vid_ids); }
    if let Some(ref s) = args.schema { payload["schema"] = serde_json::from_str(&if Path::new(s).is_file() { fs::read_to_string(s).map_err(Error::Io)? } else { s.clone() }).map_err(|e| Error::Config(format!("invalid --schema: {e}")))?; }
    let plugin = qwen_lm::NativeLlmPlugin;
    let mut prep = plugin.prepare(&args.entrypoint, payload, &PrepareMeta { application: args.application.clone(), ..PrepareMeta::default() }).map_err(|e| Error::Config(e.to_string()))?;
    plugin.resolve_staged_prepared(&mut prep, &staged).and_then(|()| plugin.validate_before_load(&prep, &weights)).map_err(|e| Error::Config(e.to_string()))?;
    let t0 = Instant::now();
    let session = plugin.load_session_for(Arc::clone(&engine), &weights, None).map_err(|e| Error::Runtime(e.to_string()))?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine)).with_staged_inputs(staged).with_session(session);
    harness.weights = weights;
    let mut ctx = harness.ctx().map_err(|e| Error::Runtime(e.to_string()))?;
    let texts: Vec<_> = match plugin.run_prepared(&mut ctx, prep).map_err(|e| Error::Runtime(e.to_string()))? {
        ModelOutput::Multi { artifacts } => artifacts.into_iter().filter_map(|a| match a { OutputArtifact::Text(t) => Some(t.text), _ => None }).collect(),
        ModelOutput::Text(t) => vec![t.text], _ => Vec::new(),
    };
    Ok(serde_json::json!({ "device": device, "entrypoint": args.entrypoint, "load_ms": load_ms, "peak_vram_mib": sample_used_vram_mib(&engine, ctx.run_meta().peak_vram_bytes as usize), "texts": texts, "text": texts.first().cloned().unwrap_or_default(), "meta": ctx.run_meta().extra_doc_fields }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen_lm::MropeLayout;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|&x| x.to_owned()).collect()
    }

    #[test]
    fn parse_plugin_run_subcommand() {
        let Command::PluginRun(a) = parse_args(&s(&["plugin-run", "--checkpoint", "/c", "--entrypoint", "write", "--prompt", "hi", "--image", "/a.png", "--video", "/v.mp4", "--lora", "/l", "--max-tokens", "64", "--temperature", "0.5", "--thinking", "--vram-gib", "6"])).unwrap() else { panic!("expected PluginRun"); };
        assert_eq!((a.checkpoint.as_str(), a.entrypoint.as_str(), a.max_tokens, a.thinking, a.images.len(), a.videos.len(), a.loras.len()), ("/c", "write", 64, true, 1, 1, 1));
        assert!(parse_args(&s(&["plugin-run", "--prompt", "hi"])).is_err());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires the real Qwen3.5 0.8B Q8_0 GGUF and matching sidecar"]
    fn cuda_dense_glu_samples_match_independent_single_row_launches() -> Result<()> {
        use strassen::nn::{GgmlGluOp, GgmlMmvqFusion, ggml_mmvq_glu_rows_into,
                           ggml_mmvq_into, ggml_quantize_q8_1};
        let so = PathBuf::from(std::env::var("COZY_QWEN_TE_SIDECAR").unwrap());
        let (engine, _) = build_engine(None, false, Some(&so))?;
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
        let bundle = load_model_bundle(&engine, &ctx, &std::env::var("COZY_QWEN_TE_GGUF").unwrap())?;
        let bank = bundle.ggml_bank.as_ref().unwrap();
        let cfg = &bundle.model.config;
        let d = cfg.hidden_size;
        let LayerFfnKind::DenseSwiGlu { intermediate_size: h } = cfg.layer_ffn[0] else {
            panic!("expected a dense checkpoint");
        };
        let (up, ty, _) = bank.get_ggml_matrix("model.layers.0.mlp.up_proj.weight", h, d)?.unwrap();
        let (gate, gate_ty, _) = bank.get_ggml_matrix("model.layers.0.mlp.gate_proj.weight", h, d)?.unwrap();
        assert_eq!(ty, gate_ty);
        for m in 1..=4 {
            let vals: Vec<_> = (0..m * d).map(|i| ((i * 73 + 3) as f32 * 0.037).sin()).collect();
            let input = ctx.from_host_f32(&vals, [m, d])?;
            let x = ggml_quantize_q8_1(&ctx, &input)?;
            let stride = GgmlType::q8_1_row_bytes(d);
            for op in [GgmlGluOp::Swiglu, GgmlGluOp::Geglu] {
                let mut actual = ctx.alloc([m, h], DType::F32)?;
                ggml_mmvq_glu_rows_into(&ctx, up, gate, ty, &x, &mut actual, h, d, m, op)?;
                let expected = ctx.alloc_like(&actual)?;
                for r in 0..m {
                    let fusion = GgmlMmvqFusion {
                        gate: Some(gate), x_bias: None, gate_bias: None, glu_op: op, glu_limit: 0.0,
                    };
                    ggml_mmvq_into(&ctx, up, ty, &x.narrow(0, r * stride, stride)?,
                        &mut expected.narrow(0, r, 1)?, h, d, 1, Some(fusion))?;
                }
                assert!(ctx.to_host_f32(&actual)?.iter().all(|v| v.is_finite()));
                assert_eq!(ctx.to_host_bytes(&actual)?, ctx.to_host_bytes(&expected)?);
            }
        }
        Ok(())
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
                draft_model: None,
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
                draft_model: None,
                max_tokens: 16,
                warmup: 2,
                ctx_short: 16,
                ctx_long: 32,
                long_ctx: Some(33000),
                mtp_steps: 2,
                vram_cap_mib: Some(6144),
                json_schema: true,
                kv_dtype: KvDType::F16,
                model_revision: None, commit_sha: None, stock_baseline: None, swap_from: None,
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

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires the Qwen3.5 0.8B Q8_0 fixture and matching CUDA sidecar"]
    fn cuda_tiled_prefill_partial_tail_and_16k_under_three_gib() {
        let Command::Qualify(args) = parse_args(&s(&[
            "qualify", "--model", &std::env::var("COZY_QWEN_TE_GGUF").unwrap(),
            "--sidecar", &std::env::var("COZY_QWEN_TE_SIDECAR").unwrap(),
            "--vram-cap-mib", "3072", "--kv-dtype", "f16",
            "--ctx-short", "1025", "--ctx-long", "16384", "--warmup", "6",
            "--max-tokens", "33", "--mtp-steps", "2", "--json-schema",
        ])).unwrap() else { panic!() };
        let rep = run_qualify(&args).unwrap();
        assert!(rep.ctx_1k.passed && rep.ctx_16k.passed);
        assert_eq!(rep.ctx_1k.measurement.prompt_tokens, 1025);
        assert_eq!(rep.ctx_16k.measurement.generated_ids_sha256,
            "8ec7f75410c2a7c3195822941251274ccb776a2d22d1c39a396c1ff024ad1f1a");
        assert!(rep.ctx_16k.measurement.peak_vram_mib <= 3072.0);
        assert!(!rep.all_gates_passed);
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
            draft_model: None,
            prompt: "hello bench".to_owned(),
            max_tokens: 4,
            warmup: 2,
            graph: true,
            verify_graph: false,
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
            "session_init_ms",
            "ttft_ms",
            "first_internal_token_ms",
            "first_visible_delta_ms",
            "final_token_ms",
            "decode_tok_s",
            "decode_ms_per_tok",
            "graph_captures",
            "graph_replays",
            "host_readback_bytes",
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
        assert_eq!(decode_rep.graph_max_abs_diff, None);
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

    fn write_tiny_qwen3_gguf(path: &Path, vocab: usize) {
        let mut buf = Vec::new();
        let ps = |b: &mut Vec<u8>, s: &str| { b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); };
        let mut data = Vec::new();
        let specs: [(&str, Vec<u64>, usize); 13] = [
            ("token_embd.weight", vec![16, vocab as u64], vocab * 16), ("output_norm.weight", vec![16], 16),
            ("blk.0.attn_norm.weight", vec![16], 16), ("blk.0.ffn_norm.weight", vec![16], 16),
            ("blk.0.attn_q.weight", vec![16, 16], 256), ("blk.0.attn_k.weight", vec![16, 16], 256),
            ("blk.0.attn_v.weight", vec![16, 16], 256), ("blk.0.attn_output.weight", vec![16, 16], 256),
            ("blk.0.attn_q_norm.weight", vec![8], 8), ("blk.0.attn_k_norm.weight", vec![8], 8),
            ("blk.0.ffn_gate.weight", vec![16, 32], 512), ("blk.0.ffn_up.weight", vec![16, 32], 512), ("blk.0.ffn_down.weight", vec![32, 16], 512),
        ];
        buf.extend_from_slice(b"GGUF"); buf.extend_from_slice(&3u32.to_le_bytes()); buf.extend_from_slice(&13u64.to_le_bytes()); buf.extend_from_slice(&7u64.to_le_bytes());
        ps(&mut buf, "general.architecture"); buf.extend_from_slice(&8u32.to_le_bytes()); ps(&mut buf, "qwen3");
        for (k, v) in [("qwen3.block_count", 1u32), ("qwen3.embedding_length", 16), ("qwen3.attention.head_count", 2), ("qwen3.attention.head_count_kv", 2), ("qwen3.attention.key_length", 8), ("qwen3.feed_forward_length", 32)] {
            ps(&mut buf, k); buf.extend_from_slice(&4u32.to_le_bytes()); buf.extend_from_slice(&v.to_le_bytes());
        }
        for (idx, (name, dims, n)) in specs.iter().enumerate() {
            while !data.len().is_multiple_of(32) { data.push(0); }
            let off = data.len() as u64;
            ps(&mut buf, name); buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dm in dims { buf.extend_from_slice(&dm.to_le_bytes()); }
            buf.extend_from_slice(&0u32.to_le_bytes()); buf.extend_from_slice(&off.to_le_bytes());
            for j in 0..*n { let v = if name.contains("norm") { 1.0_f32 } else { (((idx * 31 + j) as f32) * 0.11).sin() * 0.05 }; data.extend_from_slice(&v.to_le_bytes()); }
        }
        while !buf.len().is_multiple_of(32) { buf.push(0); }
        buf.extend_from_slice(&data); fs::write(path, &buf).expect("write temp gguf");
    }

    #[test]
    fn load_from_gguf_f32_norms_and_tied_embeddings_smoke() {
        let vocab = 32usize;
        let path = std::env::temp_dir().join(format!("qwen_bench_tied_test_{}.gguf", std::process::id()));
        write_tiny_qwen3_gguf(&path, vocab);

        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let loaded = load_from_gguf(&ctx, &path).expect("load_from_gguf");
        assert!(decoder_for(&loaded.model, Some(&loaded.bank), None, false, 1, MemoryRegime::Resident).is_err());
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
            draft_model: None,
            max_tokens: 4,
            warmup: 1,
            ctx_short: 8,
            ctx_long: 16,
            long_ctx: Some(32),
            mtp_steps: 2,
            vram_cap_mib: Some(6144),
            json_schema: true,
            kv_dtype: KvDType::F16,
            model_revision: None, commit_sha: None, stock_baseline: None, swap_from: None,
            llama_cpp_tok_s: None,
            gpu_vram_gib: Some(32.0),
            sidecar: None,
            force_cpu: true,
        })
        .expect("run_qualify synthetic:qwen4exp");

        assert!(!rep.all_gates_passed);
        assert!(!rep.ctx_1k.passed && !rep.ctx_16k.passed);
        assert_eq!(rep.ctx_1k.measurement.graph_replays_by_width.get(&3), Some(&0));
        assert!(rep.ctx_1k.measurement.ttft_ms > rep.ctx_1k.prefill_ms && rep.ctx_1k.host_readback_bytes > 0);
        assert!(rep.ctx_1k.first_internal_token_ms.is_some_and(|fi| fi <= rep.ctx_1k.final_token_ms) && rep.ctx_1k.first_visible_delta_ms.is_some_and(|fv| fv <= rep.ctx_1k.final_token_ms));
        assert!(rep.ctx_1k.session_init_ms.is_finite() && rep.ctx_1k.session_init_ms > 0.0);
        assert!(rep.ctx_16k.session_init_ms.is_finite() && rep.ctx_16k.session_init_ms > 0.0);
        assert_eq!(rep.ctx_1k.decode_tokens, 3);
        assert_eq!(rep.ctx_1k.measurement.generated_tokens, 4);
        assert_eq!(rep.ctx_1k.measurement.generated_ids_sha256.len(), 64);
        assert!(rep.load_ms > 0.0);
        assert!(rep.prefill_boundary_63_64_65.passed);
        assert!(!rep.kv_boundary_255_256_257.passed);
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
    fn d3_widths_require_cuda_replays_and_matching_finite_logits() {
        let mut v = GraphVerification::default();
        assert!(!v.passed(3));
        v.observe(3, false, GraphRunOutcome::Replayed);
        assert!(!v.passed(3));
        v.observe(3, true, GraphRunOutcome::Captured);
        v.observe(1, true, GraphRunOutcome::Replayed);
        assert!(!v.passed(3));
        v.observe(3, true, GraphRunOutcome::Replayed);
        assert!(v.passed(3));
        v.observe(2, true, GraphRunOutcome::Warmup);
        assert!(!v.passed(3));
        let mut diff = LogitDiff::default();
        assert!(diff.compare(&[0.0], &[0.0, 0.0], 1).is_err());
        assert!(diff.compare(&[0.0], &[0.0], 2).is_err());
        assert!(diff.compare(&[f32::NAN], &[0.0], 1).is_err());
        assert!(diff.compare(&[0.0], &[f32::INFINITY], 1).is_err());
        diff.compare(&[1.0, 3.0], &[0.0, 0.0], 2).unwrap();
        assert_eq!((diff.max, diff.mean()), (3.0, 2.0));
        assert!(resolve_tokenizer(None).is_err());
    }

    #[test]
    fn d3_cpu_smoke_cannot_qualify() {
        let Command::Qualify(args) = parse_args(&s(&[
            "qualify", "--model", "synthetic:qwen3", "--ctx-short", "8",
            "--ctx-long", "16", "--max-tokens", "4", "--warmup", "1",
            "--cpu", "--llama-cpp-tok-s", "0.0001", "--swap-from", "synthetic:qwen3",
        ])).unwrap() else { panic!() };
        let report = run_qualify(&args).unwrap();
        assert!(!report.all_gates_passed);
        assert_eq!(report.ctx_16k.decode_tokens, 3);
        assert!(!report.d3_selector_decision.meets_d3_gate);
        assert!(report.swap_ms.is_some_and(|ms| ms >= report.load_ms));
        assert_eq!(report.ctx_1k.measurement.graph_replays_by_width.get(&1), Some(&0));
        let Command::Decode(args) = parse_args(&s(&[
            "decode", "--model", "synthetic:qwen3", "--verify-graph", "--cpu",
        ])).unwrap() else { panic!() };
        assert!(run_decode(&args).is_err());
    }

    // Fixture: unsloth/Qwen3.5-0.8B-MTP-GGUF Q8_0 @ cf8a611f6ed2c2060046219a19f12cd3d5ecd67c.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA, COZY_QWEN_TE_GGUF and COZY_QWEN_TE_SIDECAR"]
    fn cuda_nextn_late_token_and_reused_kv_regression() {
        let Command::Decode(mut args) = parse_args(&s(&[
            "decode", "--model", &std::env::var("COZY_QWEN_TE_GGUF").unwrap(),
            "--sidecar", &std::env::var("COZY_QWEN_TE_SIDECAR").unwrap(),
            "--prompt", "In a small town beside the sea, the old clockmaker noticed",
            "--max-tokens", "48", "--warmup", "6", "--kv-dtype", "f16",
            "--graph", "--verify-graph", "--mtp-steps", "0",
        ])).unwrap() else { panic!() };
        let baseline = run_decode(&args).unwrap();
        for steps in [2, 1] {
            args.mtp_draft = steps;
            let report = run_decode(&args).unwrap();
            assert!(report.mtp_accept_rate.is_some_and(|r| r > 0.0 && r < 1.0));
            assert_eq!(report.output_text, baseline.output_text);
            assert_eq!(report.mtp_greedy_matches_baseline, Some(true));
        }
    }

    // Qwen3.5 0.8B Q8_0, unsloth/Qwen3.5-0.8B-MTP-GGUF @ cf8a611f.
    // Run alone on an idle board. The peak includes other device clients.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA, COZY_QWEN_TE_GGUF and COZY_QWEN_TE_SIDECAR"]
    fn cuda_prefill_16k_six_gib_matches_stock_tokens() {
        let Command::Qualify(args) = parse_args(&s(&[
            "qualify", "--model", &std::env::var("COZY_QWEN_TE_GGUF").unwrap(),
            "--sidecar", &std::env::var("COZY_QWEN_TE_SIDECAR").unwrap(),
            "--vram-cap-mib", "6144", "--kv-dtype", "f16", "--ctx-short", "1024",
            "--ctx-long", "16384", "--warmup", "6", "--max-tokens", "33",
            "--mtp-steps", "2", "--json-schema",
        ])).unwrap() else { panic!() };
        let report = run_qualify(&args).unwrap();
        assert!(report.ctx_1k.passed && report.ctx_16k.passed);
        let measured = &report.ctx_16k.measurement;
        assert!(measured.peak_vram_mib > 0.0 && measured.peak_vram_mib <= 6144.0);
        // SHA-256 of compact JSON token arrays from unmodified llama.cpp b13235
        // with greedy draft-mtp and F16 KV on the same checkpoint.
        assert_eq!(measured.prompt_ids_sha256,
            "80e0d9962bf96430128ba33c0c67bc710a589a6f47f5143b9bdcf679cdeb4008");
        assert_eq!(measured.generated_ids_sha256,
            "8ec7f75410c2a7c3195822941251274ccb776a2d22d1c39a396c1ff024ad1f1a");
        assert!(!report.all_gates_passed, "no stock evidence file supplied");
    }

    #[test]
    fn round3_warmup_preserves_first_tokens() {
        for model in ["synthetic:qwen3", "synthetic:qwen35"] {
            for steps in [0, 2] {
                let Command::Decode(mut args) = parse_args(&s(&[
                    "decode", "--model", model, "--max-tokens", "4", "--warmup", "0", "--cpu",
                ])).unwrap() else { panic!() };
                args.mtp_draft = steps;
                let cold = run_decode(&args).unwrap();
                args.warmup = 3;
                let warm = run_decode(&args).unwrap();
                assert_eq!(warm.output_text, cold.output_text);
                for rep in [&cold, &warm] {
                    assert!(rep.ttft_ms.is_finite() && rep.ttft_ms > 0.0);
                    assert!(rep.session_init_ms.is_finite() && rep.session_init_ms > 0.0);
                }
                let json = serde_json::to_value(&warm).unwrap();
                assert!(json.get("ttft_ms").is_some() && json.get("session_init_ms").is_some());
            }
        }
    }

    #[test]
    fn cli_parse_draft_model_and_u64_prime_json_gguf_value() {
        let Command::Decode(d) = parse_args(&s(&[
            "decode", "--model", "/m/target.gguf", "--draft-model", "/m/mtp-q4km.gguf",
        ])).unwrap() else { panic!("expected Decode") };
        assert_eq!(d.draft_model, Some(PathBuf::from("/m/mtp-q4km.gguf")));
        assert_eq!(d.mtp_draft, 1, "--draft-model without --mtp-steps should default mtp_draft=1");

        let Command::Decode(d0) = parse_args(&s(&[
            "decode", "--model", "/m/target.gguf", "--mtp-model", "/m/mtp.gguf", "--mtp-steps", "0",
        ])).unwrap() else { panic!("expected Decode") };
        assert_eq!(d0.draft_model, Some(PathBuf::from("/m/mtp.gguf")));
        assert_eq!(d0.mtp_draft, 0, "explicit --mtp-steps 0 must be honored");

        let Command::Qualify(q) = parse_args(&s(&[
            "qualify", "--model", "/m/target.gguf", "--mtp-model", "/m/mtp.gguf", "--mtp-steps", "2",
        ])).unwrap() else { panic!("expected Qualify") };
        assert_eq!(q.draft_model, Some(PathBuf::from("/m/mtp.gguf")));
        assert_eq!(q.mtp_steps, 2);

        let primes = serde_json::json!([1_000_000_007u64, 35_184_372_088_777u64, 17_592_186_044_423u64]);
        assert_eq!(
            json_value_to_gguf_value(&primes),
            GgufValue::U64Array(vec![1_000_000_007, 35_184_372_088_777, 17_592_186_044_423])
        );
    }

    #[test]
    fn q2_draft_identity_changes_on_single_byte_and_qualify_rejects_silent_mtp_downgrade() {
        let dir = std::env::temp_dir().join(format!("qwen_bench_q2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (da, db) = (dir.join("draft_a.gguf"), dir.join("draft_b.gguf"));
        fs::write(&da, b"GGUF\x03\x00\x00\x00draft-weights-v1").unwrap();
        fs::write(&db, b"GGUF\x03\x00\x00\x00draft-weights-v2").unwrap();
        let (ia, ib) = (compute_draft_identity(&da).unwrap(), compute_draft_identity(&db).unwrap());
        assert!(ia.starts_with("sha256:") && ia.len() == 71 && ia != ib && ia == compute_draft_identity(&da).unwrap());

        // Write a minimal valid tokenizer.json + Qwen3 GGUF without MTP weights (vocab=64).
        let mut vocab = serde_json::Map::new();
        for (i, ch) in " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.".chars().enumerate() {
            vocab.insert(if ch == ' ' { "\u{0120}".into() } else { ch.to_string() }, serde_json::json!(i));
        }
        fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&serde_json::json!({
            "added_tokens": [], "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"}, "model": {"type": "BPE", "vocab": vocab, "merges": []}
        })).unwrap()).unwrap();
        let no_mtp = dir.join("no_mtp.gguf");
        write_tiny_qwen3_gguf(&no_mtp, 64);
        let Command::Qualify(qargs) = parse_args(&s(&["qualify", "--model", no_mtp.to_str().unwrap(), "--mtp-steps", "2", "--ctx-short", "8", "--ctx-long", "16", "--max-tokens", "4", "--warmup", "1", "--cpu"])).unwrap() else { panic!() };
        let err = run_qualify(&qargs).unwrap_err().to_string();
        assert!(err.contains("MTP"), "expected loud MTP downgrade failure, got: {err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
