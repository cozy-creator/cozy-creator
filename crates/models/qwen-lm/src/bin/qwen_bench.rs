//! Standalone real-GPU LLM decode benchmark & NativeTextEncoderService parity CLI (`cr-401` M2C).
//!
//! Strictly `#![forbid(unsafe_code)]`, pure Rust, zero Python. Compiles cleanly on both default
//! CPU and `--features cuda` builds.
//!
//! Usage:
//! - `qwen-bench decode --model <dir|file|synthetic:arch> --prompt "..." --max-tokens 128 --warmup 16 [--graph] [--verify-graph] [--mtp-draft <n>] [--vram-gib <cap>] [--kv-dtype f16|bf16|q8_0|q4_0|fp8] [--sidecar <path>] [--cpu]`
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
    ChatTemplateMode, DecodeStageProfile, DecodeStepMode, DeterministicHashTokenizer, GgmlWeightBank,
    GgufTensorMeta, GgufValue, KvDType, LayerAttentionKind, LayerFfnKind, MropeLayout,
    NativeTextEncoderConfig, NativeTextEncoderService, PleConfig, PromptTokenizer, QwenArch,
    QwenDecodeSession, QwenLmConfig, QwenLmModel, QwenTokenizer, SamplingParams,
    map_gguf_tensor_name_with_options, parse_gguf_header, sample_canonical,
};
use serde::Serialize;
use strassen::ctx::StepCtx;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::engine::Engine;
use strassen::internal::tokenizer::{EncodeOptions, Tokenizer};
use strassen::nn::{GgmlType, copy_into};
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

#[derive(Debug, Clone, Serialize, PartialEq)]
struct DecodeReport {
    model: String,
    quant: String,
    device: String,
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
    output_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    stage_profile: Option<DecodeStageProfile>,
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
        "usage: qwen-bench <decode|te-parity> --model <dir|file|synthetic:arch> [options]".to_owned()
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
            let model = model.ok_or_else(|| "decode requires --model <path|synthetic:arch>".to_owned())?;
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
                kv_dtype,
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
            "unknown subcommand {other:?} (expected `decode` or `te-parity`)"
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
    let arch_str = kv
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .unwrap_or("qwen3");
    let get_u = |suffix: &str| -> Option<usize> {
        kv.get(&format!("{arch_str}.{suffix}")).and_then(GgufValue::as_usize)
    };
    let get_f = |suffix: &str| -> Option<f64> {
        kv.get(&format!("{arch_str}.{suffix}")).and_then(GgufValue::as_f64)
    };

    let get_u_or_first_pos = |suffix: &str| -> Option<usize> {
        let key = format!("{arch_str}.{suffix}");
        kv.get(&key).and_then(|v| {
            v.as_usize().or_else(|| {
                v.as_i32_slice()
                    .and_then(|arr| arr.iter().copied().find(|&x| x > 0).map(|x| x as usize))
            })
        })
    };

    let num_hidden_layers = get_u("block_count")
        .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.block_count")))?;
    let hidden_size = get_u("embedding_length")
        .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.embedding_length")))?;
    let num_attention_heads = get_u_or_first_pos("attention.head_count")
        .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.attention.head_count")))?;
    let head_dim = get_u("attention.key_length")
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name.ends_with(".attn_q_norm.weight"))
                .and_then(|t| t.dims_ggml.first().copied())
        })
        .unwrap_or(hidden_size / num_attention_heads);
    let num_key_value_heads = get_u_or_first_pos("attention.head_count_kv")
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name.ends_with(".attn_k.weight"))
                .and_then(|t| t.dims_ggml.get(1).copied())
                .filter(|&k_out| head_dim > 0 && k_out.is_multiple_of(head_dim))
                .map(|k_out| k_out / head_dim)
        })
        .unwrap_or(num_attention_heads);
    let intermediate_size = get_u("feed_forward_length").unwrap_or(hidden_size * 4);
    let max_position_embeddings = get_u("context_length").unwrap_or(32768);
    let rope_theta = get_f("rope.freq_base").unwrap_or(1_000_000.0);
    let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
    let vocab_size = kv
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_str_slice)
        .map(<[String]>::len)
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .and_then(|t| t.dims_ggml.get(1).copied())
        })
        .ok_or_else(|| Error::Config("GGUF missing vocab_size".into()))?;

    let has_lm_head = tensors.iter().any(|t| t.name == "output.weight");
    let has_q_norm = tensors.iter().any(|t| t.name.ends_with(".attn_q_norm.weight"));
    let has_q_bias = tensors.iter().any(|t| t.name.ends_with(".attn_q.bias"));
    let has_gdn = tensors.iter().any(|t| t.name.ends_with(".ssm_conv1d.weight"));
    let has_qsa = tensors.iter().any(|t| {
        t.name.ends_with(".attn_indexer_q.weight") || t.name.ends_with(".qsa_indexer_q.weight")
    });
    let has_ple = tensors
        .iter()
        .any(|t| t.name == "per_layer_token_embd.weight" || t.name == "engram_embd.weight");
    let num_experts = get_u("expert_count").unwrap_or(0);
    let top_k = get_u("expert_used_count").unwrap_or(0);
    let expert_inter = get_u("expert_feed_forward_length")
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name.ends_with(".ffn_gate_exps.weight"))
                .and_then(|t| t.dims_ggml.get(1).copied())
        })
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name.ends_with(".ffn_gate_up_exps.weight"))
                .and_then(|t| t.dims_ggml.get(1).copied().map(|n| n / 2))
        })
        .unwrap_or(intermediate_size);
    let shared_inter = get_u("expert_shared_feed_forward_length").or_else(|| {
        tensors
            .iter()
            .find(|t| t.name.ends_with(".ffn_gate_shexp.weight"))
            .and_then(|t| t.dims_ggml.get(1).copied())
    });

    let arch_lc = arch_str.to_ascii_lowercase();
    let arch = if arch_lc.starts_with("qwen4") || has_qsa || has_ple {
        QwenArch::Qwen4Exp
    } else if has_gdn && num_experts > 0 {
        QwenArch::Qwen35Moe
    } else if has_gdn {
        QwenArch::Qwen35
    } else if matches!(arch_lc.as_str(), "qwen3vl" | "qwen3_vl" | "qwen3-vl" | "qwen3vlmoe")
        || arch_lc.starts_with("qwen3vl")
        || arch_lc.starts_with("qwen3_vl")
    {
        QwenArch::Qwen3Vl
    } else if matches!(arch_lc.as_str(), "qwen2vl" | "qwen25vl" | "qwen2_vl" | "qwen2_5_vl")
        || arch_lc.starts_with("qwen2vl")
        || arch_lc.starts_with("qwen25vl")
    {
        QwenArch::Qwen25Vl
    } else if arch_lc.starts_with("gemma") {
        QwenArch::Gemma4
    } else if arch_lc.contains("mistral") {
        QwenArch::Mistral3
    } else {
        QwenArch::Qwen3
    };

    let output_gated = tensors
        .iter()
        .find(|t| t.name.ends_with(".attn_q.weight"))
        .is_some_and(|t| t.dims_ggml.get(1).copied() == Some(num_attention_heads * head_dim * 2));

    let ssm_conv_k = get_u("ssm.conv_kernel").unwrap_or(4);
    let ssm_state_size = get_u("ssm.state_size").unwrap_or(128);
    let ssm_group_count = get_u("ssm.group_count").unwrap_or(16);
    let ssm_time_step_rank = get_u("ssm.time_step_rank").unwrap_or(32);
    let ssm_inner_size = get_u("ssm.inner_size").unwrap_or(ssm_time_step_rank * ssm_state_size);
    let v_head_dim = ssm_inner_size / ssm_time_step_rank.max(1);
    let rotary_dim = get_u("rope.dimension_count").unwrap_or(head_dim);
    let qsa_pool_size = get_u("qsa.pool_size")
        .or_else(|| get_u("attention.qsa_pool_size"))
        .unwrap_or(16);
    let qsa_top_k_blocks = get_u("qsa.top_k_blocks")
        .or_else(|| get_u("attention.qsa_top_k_blocks"))
        .unwrap_or(4);

    let mut layer_attention = Vec::with_capacity(num_hidden_layers);
    let mut layer_ffn = Vec::with_capacity(num_hidden_layers);
    for i in 0..num_hidden_layers {
        let is_gdn = tensors
            .iter()
            .any(|t| t.name == format!("blk.{i}.ssm_conv1d.weight"));
        let qsa_tensor = tensors.iter().find(|t| {
            t.name == format!("blk.{i}.attn_indexer_q.weight")
                || t.name == format!("blk.{i}.qsa_indexer_q.weight")
        });
        if is_gdn {
            layer_attention.push(LayerAttentionKind::GatedDeltaNet {
                num_k_heads: ssm_group_count,
                num_v_heads: ssm_time_step_rank,
                key_head_dim: ssm_state_size,
                value_head_dim: v_head_dim,
                conv_kernel_size: ssm_conv_k,
            });
        } else if let Some(qt) = qsa_tensor {
            let indexer_dim = qt.dims_ggml.get(1).copied().unwrap_or(head_dim);
            layer_attention.push(LayerAttentionKind::QsaSparseAttention {
                head_dim,
                num_kv_heads: num_key_value_heads,
                rope_theta,
                rotary_dim,
                indexer_dim,
                pool_size: qsa_pool_size,
                top_k_blocks: qsa_top_k_blocks,
            });
        } else {
            layer_attention.push(LayerAttentionKind::FullAttention {
                head_dim,
                num_kv_heads: num_key_value_heads,
                sliding_window: None,
                rope_theta,
                rotary_dim,
                proportional_rope: false,
                shared_kv_source_layer: None,
            });
        }
        let is_moe = num_experts > 0
            && tensors.iter().any(|t| {
                t.name == format!("blk.{i}.ffn_gate_exps.weight")
                    || t.name == format!("blk.{i}.ffn_gate_up_exps.weight")
            });
        if is_moe {
            layer_ffn.push(LayerFfnKind::MoeSwiGlu {
                num_experts,
                top_k: top_k.max(1),
                expert_intermediate_size: expert_inter,
                shared_expert_intermediate_size: shared_inter,
            });
        } else {
            layer_ffn.push(LayerFfnKind::DenseSwiGlu { intermediate_size });
        }
    }

    let ple = tensors
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight" || t.name == "engram_embd.weight")
        .and_then(|t| {
            let embd_dim = t.dims_ggml.first().copied()?;
            let table_rows = t.dims_ggml.get(1).copied()?;
            let conv_kernel_size = tensors
                .iter()
                .find(|c| {
                    c.name.ends_with(".ple_conv.weight") || c.name.ends_with(".engram_conv.weight")
                })
                .and_then(|c| c.dims_ggml.first().copied())
                .unwrap_or(4);
            Some(PleConfig {
                embd_dim,
                table_rows,
                ngram_size: get_u("ple.ngram_size").unwrap_or(3),
                num_heads: get_u("ple.head_count").unwrap_or(4),
                conv_kernel_size,
                eos_token_id: kv
                    .get("tokenizer.ggml.eos_token_id")
                    .and_then(GgufValue::as_u32)
                    .unwrap_or(151_645),
                image_token_id: None,
            })
        });

    let mut cfg = QwenLmConfig::tiny_for_arch(arch);
    cfg.arch = arch;
    cfg.vocab_size = vocab_size;
    cfg.hidden_size = hidden_size;
    cfg.intermediate_size = intermediate_size;
    cfg.num_hidden_layers = num_hidden_layers;
    cfg.num_attention_heads = num_attention_heads;
    cfg.num_key_value_heads = num_key_value_heads;
    cfg.head_dim = head_dim;
    cfg.rms_norm_eps = rms_norm_eps;
    cfg.rope_theta = rope_theta;
    cfg.max_position_embeddings = max_position_embeddings;
    cfg.has_lm_head = has_lm_head;
    cfg.use_qkv_bias = has_q_bias;
    cfg.use_qk_norm = has_q_norm;
    cfg.output_gated_attention = output_gated;
    // Standard `llama.cpp` GGUF conversion bakes `+ 1.0` into zero-centered RMSNorm weights.
    cfg.zero_centered_rmsnorm = false;
    cfg.post_block_norms = matches!(arch, QwenArch::Gemma4)
        && tensors.iter().any(|t| t.name.ends_with(".post_ffw_norm.weight"));
    cfg.gdn_chunk_size = 64;
    // Clear any `tiny_for_arch` default M-RoPE sections unless explicitly declared by this GGUF.
    cfg.mrope_layout = MropeLayout::None;
    cfg.mrope_section = [0, 0, 0];
    if let Some(sections) = kv
        .get(&format!("{arch_str}.rope.dimension_sections"))
        .and_then(GgufValue::as_i32_slice)
        && sections.len() >= 3
        && sections[..3].iter().any(|&v| v > 0)
    {
        cfg.mrope_section = [
            sections[0].max(0) as usize,
            sections[1].max(0) as usize,
            sections[2].max(0) as usize,
        ];
        cfg.mrope_layout = if matches!(
            arch,
            QwenArch::Qwen3Vl | QwenArch::Qwen35 | QwenArch::Qwen35Moe | QwenArch::Qwen4Exp
        ) {
            MropeLayout::Interleaved
        } else {
            MropeLayout::Contiguous
        };
    }
    cfg.layer_attention = layer_attention;
    cfg.layer_ffn = layer_ffn;
    cfg.ple = ple;
    cfg.mtp = None;
    cfg.vision = None;
    cfg.validate()?;
    Ok(cfg)
}

struct LoadedGguf {
    model: QwenLmModel,
    bank: GgmlWeightBank,
    embedded_tok: Option<QwenTokenizer>,
    gguf_vocab: Option<Vec<String>>,
}

fn load_from_gguf(ctx: &StepCtx, gguf_path: &Path) -> Result<LoadedGguf> {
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
    for meta in &header.tensors {
        // Skip vision / multimodal projector / MTP auxiliary tensors when loading the text decoder.
        if meta.name.starts_with("v.")
            || meta.name.starts_with("mm.")
            || meta.name.starts_with("mtp.")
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

        let canonical_key = map_gguf_tensor_name_with_options(&meta.name, cfg.post_block_norms);

        // Zero-transcoding split of fused MoE `[E, 2 * inter, d]` `ffn_gate_up_exps.weight` into
        // separate `[E, inter, d]` `gate_proj` and `up_proj` GGML stacks for fused SwiGLU `mmvq`!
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
                let dt = match gtype {
                    GgmlType::F32 => DType::F32,
                    GgmlType::F16 => DType::Fp16,
                    GgmlType::Bf16 => DType::Bf16,
                    GgmlType::F8E4m3 => DType::Fp8E4m3,
                    other => {
                        return Err(Error::Unsupported(format!(
                            "GGUF tensor {:?} has unsupported dtype {other:?}",
                            meta.name
                        )));
                    }
                };
                for (k, bytes) in [(gate_key, gate_raw), (up_key, up_raw)] {
                    let mut dev = ctx.alloc_persistent(half_shape.as_slice(), dt)?;
                    let host = Tensor::from_host_bytes(bytes, half_shape.as_slice(), dt)?;
                    copy_into(ctx, &host, &mut dev)?;
                    bank.register_plain_tensor(k, half_shape.clone(), dev)?;
                }
            }
            continue;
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
            let dt = match gtype {
                GgmlType::F32 => DType::F32,
                GgmlType::F16 => DType::Fp16,
                GgmlType::Bf16 => DType::Bf16,
                GgmlType::F8E4m3 => DType::Fp8E4m3,
                GgmlType::I32 => DType::I32,
                other => {
                    return Err(Error::Unsupported(format!(
                        "GGUF non-matrix tensor {:?} has unsupported dtype {other:?}",
                        meta.name
                    )));
                }
            };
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

    // For tied-embedding GGUFs (omitting `output.weight`), alias `lm_head.weight` ->
    // `model.embed_tokens.weight` with zero extra VRAM before constructing `WeightLoader`.
    bank.tie_lm_head_to_embed_tokens_if_missing();

    let loader = WeightLoader::from_persistent_tensors(bank.plain_tensors_map());
    let model = QwenLmModel::load(cfg, &loader)?;
    // Stack eligible Full/QSA Q/K/V GGML projections into single fused `qkv_proj.weight` buffers
    // (100% SM occupancy on decode `mmvq` + 0 steady-state VRAM overhead).
    let _ = bank.fuse_qkv_projections(ctx, &model.config)?;
    Ok(LoadedGguf {
        model,
        bank,
        embedded_tok,
        gguf_vocab,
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

fn load_from_cozytensors_checkpoint(
    ctx: &StepCtx,
    ckpt: &Checkpoint,
    model_path: &Path,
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
    let mut bank = if model_path.is_dir() {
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
        GgmlWeightBank::load_from_cozytensors_with_reader(
            ctx,
            header,
            &comp.name,
            cfg.post_block_norms,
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
    if let Some(arch_tag) = model_spec.strip_prefix("synthetic:") {
        let arch = parse_synthetic_arch(arch_tag)?;
        let cfg = QwenLmConfig::tiny_for_arch(arch);
        let vocab = cfg.vocab_size;
        let loader = WeightLoader::synthetic_on(Arc::clone(engine), QuantLane::Bf16, 42);
        let model = loader.pinned_group("qwen_lm", |g| QwenLmModel::load(cfg, g))?.into_inner();
        let tok: Arc<dyn PromptTokenizer> = Arc::new(DeterministicHashTokenizer::new(vocab));
        return Ok(LoadedBundle {
            display_name: model_spec.to_owned(),
            quant: "bf16_synthetic".to_owned(),
            model,
            ggml_bank: None,
            tokenizer: tok,
            qwen_tokenizer: None,
            gguf_vocab: None,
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
        } = load_from_gguf(ctx, path)?;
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
        } = load_from_cozytensors_checkpoint(ctx, &ckpt, path)?;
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
            } = load_from_cozytensors_checkpoint(ctx, &ckpt, path)?;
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
            } = load_from_gguf(ctx, gguf_file)?;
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

fn run_decode(args: &DecodeArgs) -> Result<DecodeReport> {
    let (engine, device_label) =
        build_engine(args.vram_gib, args.force_cpu, args.sidecar.as_deref())?;
    let scratch_bytes = 64 * 1024 * 1024;
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), scratch_bytes)?;
    let bundle = load_model_bundle(&engine, &ctx, &args.model)?;

    let effective_prompt = if args.chat {
        format_chat_prompt(&args.prompt)
    } else {
        args.prompt.clone()
    };
    let tokenized = bundle.tokenizer.tokenize(&effective_prompt, 4096)?;
    let prompt_tokens = tokenized.input_ids;
    let step_mode = if args.mtp_draft > 0 {
        DecodeStepMode::HostSyncMtp {
            draft_len: args.mtp_draft,
        }
    } else {
        DecodeStepMode::SingleStepOverlap
    };
    let max_seq_len = (prompt_tokens.len() + args.warmup + args.max_tokens + 64).max(128);
    let bank_ref = bundle.ggml_bank.as_ref();

    // Optional eager-vs-graphed bit-equivalence / max-abs-diff check!
    let graph_max_abs_diff = if args.verify_graph {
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
        None,
        args.graph,
    )?;

    let fallback_mem = bundle
        .ggml_bank
        .as_ref()
        .map_or(0, GgmlWeightBank::total_device_bytes)
        + session.kv_cache.plan().total_payload_bytes
        + scratch_bytes;

    let mut peak_vram_mib = sample_used_vram_mib(&engine, fallback_mem);

    // Measure prefill / TTFT!
    engine.sync_compute()?;
    let t_prefill = Instant::now();
    let mut cur_logits = session.prefill_prompt(&ctx, &bundle.model, bank_ref, &prompt_tokens)?;
    engine.sync_compute()?;
    let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);
    let ttft_ms = prefill_s * 1000.0;
    let prefill_tok_s = (prompt_tokens.len() as f64) / prefill_s;
    peak_vram_mib = peak_vram_mib.max(sample_used_vram_mib(&engine, fallback_mem));

    let params = SamplingParams::default();
    let use_device_greedy = session.can_use_device_greedy_argmax(params);
    let mut generated = Vec::with_capacity(args.max_tokens);
    let decode_s = if use_device_greedy {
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

        // Measure steady-state decode using 4-byte `d_argmax_id` D2H inside the monolithic graph!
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
                None,
                None,
            )?;
            warmup_done += summary.committed_tokens.len().max(1);
            cur_logits = next_logits;
        }

        // Measure steady-state decode!
        engine.sync_compute()?;
        let t_decode = Instant::now();
        while generated.len() < args.max_tokens {
            let (summary, next_logits) = session.step_from_logits(
                &mut ctx,
                &bundle.model,
                bank_ref,
                &cur_logits,
                params,
                None,
                None,
            )?;
            generated.extend_from_slice(&summary.committed_tokens);
            cur_logits = next_logits;
        }
        engine.sync_compute()?;
        t_decode.elapsed().as_secs_f64().max(1e-9)
    };
    peak_vram_mib = peak_vram_mib.max(sample_used_vram_mib(&engine, fallback_mem));

    let measured_toks = generated.len().max(1) as f64;
    let decode_tok_s = measured_toks / decode_s;
    let decode_ms_per_tok = (decode_s * 1000.0) / measured_toks;
    let stats = session.graph_cache.stats();
    let stage_profile = if args.profile {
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
    let output_text = decode_token_ids(
        &generated,
        bundle.qwen_tokenizer.as_ref(),
        bundle.gguf_vocab.as_deref(),
    );

    Ok(DecodeReport {
        model: bundle.display_name,
        quant: bundle.quant,
        device: device_label,
        prefill_tok_s,
        ttft_ms,
        decode_tok_s,
        decode_ms_per_tok,
        graph_captures: stats.step.captures,
        graph_replays: stats.step.replays,
        graph_segments: stats.max_captured_segments,
        graph_has_eager_segments: stats.any_eager_segments,
        graph_max_abs_diff,
        peak_vram_mib,
        output_text,
        stage_profile,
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
                kv_dtype: KvDType::Q8_0,
                sidecar: Some(PathBuf::from("/opt/cozy/libstrassen_kernels.so")),
                force_cpu: true,
            })
        );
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
}
