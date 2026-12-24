//! Matched Dual-GPU LLM Single-Token Decode Benchmark & Parity Harness (`cr-445`).
//!
//! Measures native Strassen LLM decode throughput, TTFT, ITL percentiles (p50/p90/p99/min/max),
//! CUDA Graph capture/replay counts, per-token H2D/D2H transfer bytes, continuous 2ms-polled
//! peak NVML VRAM vs end residency, eager-vs-CUDA-graphed greedy bit-equivalence, and optional
//! teacher-forced full-vocab F32 logits dump (for KL divergence / cosine / top-1 agreement vs
//! stock `llama.cpp b13235`).
//!
//! Strict author-boundary discipline:
//! - ALL model/inference code lives inside `mod user_pkg` importing **ONLY `strassen::prelude::*`
//!   and `qwen_lm::{qwen3, qwen3_5}`**.

#![forbid(unsafe_code)]

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use serde::Serialize;
use strassen::author::facade::{LlmLogitFilter, SessionRequestHost, with_request};
use strassen::author::{
    AuthorResult, AuthorSession, CheckpointMount, CheckpointWeightStore, GgufMetadata,
    GgufMountOptions,
    OperationId, RequestSpec, SafetensorsMountOptions,
};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::exec::{CudaExecBackend, LiveBackendConfig};
use strassen::prelude::TextDelta;
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};
use strassen_kernels::{discover_sidecar_path, loaded_sidecar_identity, pins::sha256_file};
use qwen_lm::qwen3::Qwen3Config;
use qwen_lm::qwen3_5::Qwen35Config;
use tensorfs::store::{Checkpoint, ReadOnlyStore};

// ============================================================================
// Prelude-only user package module (ZERO raw backend/runtime imports!)
// ============================================================================

mod user_pkg {
    use std::time::Instant;
    use strassen::prelude::*;
    use qwen_lm::{qwen3, qwen3_5};

    #[derive(Clone, Copy)]
    pub(super) enum Arch {
        Qwen3,
        Qwen35,
    }

    fn lm_for(arch: Arch) -> &'static Lm {
        match arch {
            Arch::Qwen3 => &qwen3::MODEL,
            Arch::Qwen35 => &qwen3_5::MODEL,
        }
    }

    /// Generate `decode_tokens` strictly warm by forcing 1-token prefill/decode warm-up first
    /// inside the caller, then timing a fresh single session's prefill + `decode_tokens` decode.
    pub(super) async fn generate_from_ids(
        req: &mut Request<'_>,
        arch: Arch,
        prompt_ids: &[u32],
        max_tokens: u32,
        draft: DraftPolicy,
    ) -> Result<(Generated, f64)> {
        let toks = Tokens::from_ids(prompt_ids);
        let mut s = req.session("llm");
        let opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens,
            draft,
            stream: Stream::Parts,
            ..GenerateOptions::default()
        };
        let t0 = Instant::now();
        let out = req.generate(&mut s, &toks, lm_for(arch), &opts).await?;
        let wall_s = t0.elapsed().as_secs_f64();
        Ok((out, wall_s))
    }

    pub(super) async fn prefill_only(
        req: &mut Request<'_>,
        arch: Arch,
        prompt_ids: &[u32],
    ) -> Result<f64> {
        let toks = Tokens::from_ids(prompt_ids);
        let mut s = req.session("llm");
        let opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 0,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let t0 = Instant::now();
        let _ = req.generate(&mut s, &toks, lm_for(arch), &opts).await?;
        Ok(t0.elapsed().as_secs_f64())
    }

    pub(super) fn tokenize_prompt(req: &mut Request<'_>, prompt: &str) -> Result<Vec<u32>> {
        Ok(req
            .tokenize("llm", prompt, &TokenizeOpts::default())?
            .ids()
            .to_vec())
    }
}

// ============================================================================
// Minimal single-thread executor + NVML polling + CLI
// ============================================================================

struct NoopWaker;
impl Wake for NoopWaker {
    fn wake(self: Arc<Self>) {}
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(NoopWaker));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

struct ForcedHistoryLogitCollector {
    forced_continuation: Vec<u32>,
    step: usize,
    vocab_size: Arc<AtomicUsize>,
    top1_ids: Arc<Mutex<Vec<u32>>>,
    all_logits: Arc<Mutex<Vec<f32>>>,
}

impl LlmLogitFilter for ForcedHistoryLogitCollector {
    fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
        self.vocab_size.store(logits.len(), Ordering::Relaxed);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        self.top1_ids.lock().unwrap().push(best_i as u32);
        self.all_logits.lock().unwrap().extend_from_slice(logits);
        if let Some(&forced) = self.forced_continuation.get(self.step) {
            let f = forced as usize;
            if f < logits.len() {
                for (i, v) in logits.iter_mut().enumerate() {
                    if i != f {
                        *v = f32::NEG_INFINITY;
                    } else if !v.is_finite() {
                        *v = 0.0;
                    }
                }
            }
        }
        self.step += 1;
        Ok(())
    }

    fn commit_token(&mut self, _token_id: u32) -> AuthorResult<()> {
        Ok(())
    }
}

fn write_f32_bin(path: &Path, data: &[f32]) {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &raw).expect("write f32 logits binary");
}

const DEFAULT_PROMPTS: [&str; 3] = [
    "Write a detailed six-step explanation of how alpine glacial lakes form, evolve across seasons, and sustain cold-water ecosystems.",
    "Explain the mathematical relationship between eigenvalues, singular value decomposition, and principal component analysis with concrete numerical examples.",
    "Describe the architecture of a modern distributed consensus protocol like Raft, covering leader election, log replication, safety invariants, and network partitions.",
];

#[derive(Debug, Clone)]
struct CliArgs {
    cuda: bool,
    arch: String,
    checkpoint_dir: Option<PathBuf>,
    gguf_file: Option<PathBuf>,
    tensorfs_store: Option<PathBuf>,
    checkpoint_ref: Option<String>,
    component: Option<String>,
    tokenizer_dir: Option<PathBuf>,
    decode_tokens: u32,
    pp_len: Option<usize>,
    draft_force: Option<usize>,
    trials: usize,
    warmup: usize,
    verify_eager_parity: bool,
    teacher_forced_steps: usize,
    dump_logits_dir: Option<PathBuf>,
    out_json: Option<PathBuf>,
    prompts: Vec<String>,
    vram_cap_gib: Option<f64>,
}

fn parse_cli() -> Result<CliArgs, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut cuda = false;
    let mut arch = "qwen3".to_owned();
    let mut checkpoint_dir = None;
    let mut gguf_file = None;
    let mut tensorfs_store = None;
    let mut checkpoint_ref = None;
    let mut component = None;
    let mut tokenizer_dir = None;
    let mut decode_tokens: u32 = 128;
    let mut pp_len: Option<usize> = None;
    let mut draft_force: Option<usize> = None;
    let mut trials: usize = 5;
    let mut warmup: usize = 1;
    let mut verify_eager_parity = false;
    let mut teacher_forced_steps: usize = 0;
    let mut dump_logits_dir = None;
    let mut out_json = None;
    let mut prompts = Vec::new();
    let mut vram_cap_gib = None;
    let mut single_prompt_nsys = false;

    let mut i = 0usize;
    let next = |raw: &[String], idx: &mut usize, flag: &str| -> Result<String, String> {
        *idx += 1;
        raw.get(*idx)
            .cloned()
            .ok_or_else(|| format!("{flag} requires a value"))
    };
    while i < raw.len() {
        match raw[i].as_str() {
            "--cuda" => cuda = true,
            "--arch" => arch = next(&raw, &mut i, "--arch")?,
            "--checkpoint-dir" => {
                checkpoint_dir = Some(PathBuf::from(next(&raw, &mut i, "--checkpoint-dir")?))
            }
            "--gguf-file" => gguf_file = Some(PathBuf::from(next(&raw, &mut i, "--gguf-file")?)),
            "--tensorfs-store" => {
                tensorfs_store = Some(PathBuf::from(next(&raw, &mut i, "--tensorfs-store")?))
            }
            "--checkpoint-ref" => checkpoint_ref = Some(next(&raw, &mut i, "--checkpoint-ref")?),
            "--component" => component = Some(next(&raw, &mut i, "--component")?),
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(next(&raw, &mut i, "--tokenizer-dir")?))
            }
            "--decode-tokens" => {
                decode_tokens = next(&raw, &mut i, "--decode-tokens")?
                    .parse()
                    .map_err(|e| format!("invalid --decode-tokens: {e}"))?;
            }
            "--pp" => {
                pp_len = Some(
                    next(&raw, &mut i, "--pp")?
                        .parse()
                        .map_err(|e| format!("invalid --pp: {e}"))?,
                );
            }
            "--draft-force" => {
                draft_force = Some(
                    next(&raw, &mut i, "--draft-force")?
                        .parse()
                        .map_err(|e| format!("invalid --draft-force: {e}"))?,
                );
            }
            "--trials" => {
                trials = next(&raw, &mut i, "--trials")?
                    .parse()
                    .map_err(|e| format!("invalid --trials: {e}"))?;
            }
            "--warmup" => {
                warmup = next(&raw, &mut i, "--warmup")?
                    .parse()
                    .map_err(|e| format!("invalid --warmup: {e}"))?;
            }
            "--verify-eager-parity" => verify_eager_parity = true,
            "--teacher-forced-steps" => {
                teacher_forced_steps = next(&raw, &mut i, "--teacher-forced-steps")?
                    .parse()
                    .map_err(|e| format!("invalid --teacher-forced-steps: {e}"))?;
            }
            "--dump-logits-dir" => {
                dump_logits_dir = Some(PathBuf::from(next(&raw, &mut i, "--dump-logits-dir")?))
            }
            "--out-json" => out_json = Some(PathBuf::from(next(&raw, &mut i, "--out-json")?)),
            "--prompt" => prompts.push(next(&raw, &mut i, "--prompt")?),
            "--vram-cap-gib" => {
                vram_cap_gib = Some(
                    next(&raw, &mut i, "--vram-cap-gib")?
                        .parse()
                        .map_err(|e| format!("invalid --vram-cap-gib: {e}"))?,
                );
            }
            "--single-prompt-nsys" => single_prompt_nsys = true,
            "--help" | "-h" => {
                eprintln!(
                    "Usage: cr445_llm_decode_bench --cuda --arch <qwen3|qwen3_5> (--checkpoint-dir <dir> | --gguf-file <path> | --tensorfs-store <dir> --checkpoint-ref <spec>) [--tokenizer-dir <dir>] [--decode-tokens 128] [--pp <len>] [--draft-force <k>] [--trials 5] [--warmup 1] [--verify-eager-parity] [--teacher-forced-steps 16] [--dump-logits-dir <dir>] [--out-json <path>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    if checkpoint_dir.is_none()
        && gguf_file.is_none()
        && (tensorfs_store.is_none() || checkpoint_ref.is_none())
    {
        return Err(
            "provide --checkpoint-dir, --gguf-file, or (--tensorfs-store + --checkpoint-ref)".into(),
        );
    }
    if prompts.is_empty() {
        if single_prompt_nsys {
            prompts.push(DEFAULT_PROMPTS[0].to_owned());
        } else {
            prompts = DEFAULT_PROMPTS.iter().map(|s| (*s).to_owned()).collect();
        }
    }
    Ok(CliArgs {
        cuda,
        arch,
        checkpoint_dir,
        gguf_file,
        tensorfs_store,
        checkpoint_ref,
        component,
        tokenizer_dir,
        decode_tokens,
        pp_len,
        draft_force,
        trials: trials.max(1),
        warmup,
        verify_eager_parity,
        teacher_forced_steps,
        dump_logits_dir,
        out_json,
        prompts,
        vram_cap_gib,
    })
}

fn open_engine(want_cuda: bool) -> Result<(Arc<Engine>, bool), String> {
    if want_cuda {
        #[cfg(feature = "cuda")]
        {
            let eng = Engine::cuda(EngineConfig::default())
                .map_err(|e| format!("CUDA init failed: {e}"))?;
            return Ok((eng, true));
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err("binary built without --features cuda".into());
        }
    }
    Ok((Engine::cpu(SmArch::Sm120), false))
}

fn query_gpu_info() -> (String, String, Option<u64>) {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();
    if let Ok(o) = out
        && o.status.success()
    {
        let s = String::from_utf8_lossy(&o.stdout);
        if let Some(line) = s.lines().next() {
            let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
            if parts.len() >= 3 {
                return (
                    parts[0].to_owned(),
                    parts[1].to_owned(),
                    parts[2].parse::<u64>().ok(),
                );
            }
        }
    }
    ("unknown".into(), "unknown".into(), None)
}

fn sample_nvml_process_bytes(engine: &Engine) -> Option<u64> {
    #[cfg(feature = "cuda")]
    if engine.is_cuda() {
        return varena::nvml_process_used_bytes(engine.device_ordinal(), std::process::id());
    }
    #[cfg(not(feature = "cuda"))]
    let _ = engine;
    None
}

fn resolve_budget(
    is_cuda: bool,
    total_vram_mib: Option<u64>,
    cap_gib: Option<f64>,
) -> HardwareBudget {
    let total_bytes = total_vram_mib
        .map(|m| m * 1024 * 1024)
        .unwrap_or(24 * 1024 * 1024 * 1024);
    let cap_bytes = cap_gib.map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64);
    let usable = if is_cuda {
        cap_bytes
            .unwrap_or_else(|| total_bytes.saturating_sub(1024 * 1024 * 1024))
            .min(total_bytes)
    } else {
        8 * 1024 * 1024 * 1024
    };
    HardwareBudget {
        usable_vram_bytes: usable,
        vram_cap_bytes: cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

fn detect_git_sha() -> String {
    if let Ok(sha) = std::env::var("CR445_GIT_SHA")
        && !sha.trim().is_empty()
    {
        return sha.trim().to_owned();
    }
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".into())
}

fn open_tensorfs_checkpoint(store: &ReadOnlyStore, spec: &str) -> Result<Checkpoint, String> {
    let trimmed = spec.trim();
    let hex_candidate = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex_candidate.len() == 64 && hex_candidate.bytes().all(|b| b.is_ascii_hexdigit()) {
        return store
            .checkpoint_by_digest(&hex_candidate.to_ascii_lowercase())
            .map_err(|e| format!("open TensorFS digest '{hex_candidate}': {e}"));
    }
    let (base_and_ver, requested_lane) = match trimmed.rsplit_once(':') {
        Some((lhs, lane)) if !lane.is_empty() && !lane.contains('/') => (lhs, Some(lane)),
        _ => (trimmed, None),
    };
    let (model_name, requested_ver) = match base_and_ver.rsplit_once('@') {
        Some((name, ver)) if !ver.is_empty() => (name, Some(ver)),
        _ => (base_and_ver, None),
    };
    let model = store
        .get_ref(model_name)
        .map_err(|e| format!("read TensorFS ref '{model_name}': {e}"))?
        .ok_or_else(|| format!("TensorFS ref '{model_name}' not found"))?;
    let release = if let Some(ver) = requested_ver {
        model
            .releases
            .iter()
            .find(|r| r.version == ver)
            .ok_or_else(|| format!("version '{ver}' not found on '{model_name}'"))?
    } else {
        model
            .releases
            .last()
            .ok_or_else(|| format!("'{model_name}' has no releases"))?
    };
    let obj_ref = if let Some(lane) = requested_lane {
        release
            .lanes
            .get(lane)
            .ok_or_else(|| format!("lane '{lane}' not found on '{model_name}@{}'", release.version))?
    } else {
        let preferred = ["q8_0", "q4_k", "default", "bf16", "fp16"];
        preferred
            .iter()
            .find_map(|&p| release.lanes.get(p))
            .or_else(|| release.lanes.values().next())
            .ok_or_else(|| format!("release '{model_name}@{}' has no lanes", release.version))?
    };
    let digest = obj_ref
        .sha256
        .strip_prefix("sha256:")
        .unwrap_or(&obj_ref.sha256);
    store
        .checkpoint_by_digest(digest)
        .map_err(|e| format!("open checkpoint digest '{digest}': {e}"))
}

fn load_tokenizer_from_tensorfs(ck: &Checkpoint, component: &str) -> Result<Tokenizer, String> {
    let candidates = [component, "tokenizer", "language_model", "transformer"];
    for c in candidates {
        if let Ok(tok_bytes) = ck.asset(c, "tokenizer.json") {
            let mut tok = Tokenizer::from_hf_tokenizer_json(&tok_bytes)
                .map_err(|e| format!("parse TensorFS tokenizer.json: {e}"))?;
            if let Ok(cfg_bytes) = ck.asset(c, "tokenizer_config.json")
                && let Ok(updated) = tok.clone().with_hf_tokenizer_config_json(&cfg_bytes)
            {
                tok = updated;
            }
            return Ok(tok);
        }
    }
    Err("no tokenizer.json asset found in TensorFS checkpoint".into())
}

fn load_hf_tokenizer(dir: &Path) -> Result<Tokenizer, String> {
    let tok_bytes = std::fs::read(dir.join("tokenizer.json"))
        .map_err(|e| format!("read {}/tokenizer.json: {e}", dir.display()))?;
    let mut tok = Tokenizer::from_hf_tokenizer_json(&tok_bytes)
        .map_err(|e| format!("parse tokenizer.json: {e}"))?;
    if let Ok(cfg_bytes) = std::fs::read(dir.join("tokenizer_config.json"))
        && let Ok(updated) = tok.clone().with_hf_tokenizer_config_json(&cfg_bytes)
    {
        tok = updated;
    }
    Ok(tok)
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn median_f64(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    if s.is_empty() {
        return 0.0;
    }
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

#[derive(Debug, Serialize)]
struct ItlStats {
    count: usize,
    min_ms: f64,
    p50_ms: f64,
    p90_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    mean_ms: f64,
}

#[derive(Debug, Serialize)]
struct TrialResult {
    prompt_index: usize,
    trial_index: usize,
    prompt_tokens: usize,
    generated_tokens_count: usize,
    decode_steps: u64,
    prefill_ms: f64,
    prefill_tok_s: f64,
    ttft_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    decode_ms_per_tok: f64,
    wall_ms: f64,
    itl_ms: ItlStats,
    cuda_graph_captures_delta: u64,
    cuda_graph_replays_delta: u64,
    cuda_graph_fallbacks_delta: u64,
    decode_h2d_bytes_median: u64,
    decode_d2h_bytes_median: u64,
    decode_d2h_bytes_last: u64,
    drafted_tokens: u32,
    accepted_tokens: u32,
    nvml_peak_bytes: Option<u64>,
    nvml_end_residency_bytes: Option<u64>,
    nvml_sample_count: usize,
    stop_reason: String,
    generated_token_ids: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct PromptSummary {
    prompt_index: usize,
    prompt: String,
    prompt_ids: Vec<u32>,
    trials: usize,
    decode_tok_s_median: f64,
    decode_tok_s_min: f64,
    decode_tok_s_max: f64,
    decode_ms_per_tok_median: f64,
    prefill_tok_s_median: f64,
    ttft_ms_median: f64,
    itl_p50_ms_median: f64,
    itl_p90_ms_median: f64,
    itl_p99_ms_median: f64,
    all_trials_identical_tokens: bool,
    sample_generated_text: String,
    sample_generated_tokens: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct EagerParityReport {
    prompt_index: usize,
    decode_tokens: u32,
    bit_exact_greedy_tokens: bool,
    eager_tok_s: f64,
    graphed_tok_s: f64,
    speedup_vs_eager: f64,
    eager_tokens: Vec<u32>,
    graphed_tokens: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct BenchReceipt {
    schema_version: &'static str,
    harness_kind: &'static str,
    git_sha: String,
    binary_sha256: Option<String>,
    sidecar_path: Option<String>,
    sidecar_sha256: Option<String>,
    gpu_sku: String,
    driver_version: String,
    total_vram_mib: Option<u64>,
    arch: String,
    source_kind: String,
    source_path: String,
    decode_tokens_requested: u32,
    trials_per_prompt: usize,
    warmup_runs: usize,
    sampling: &'static str,
    draft_policy: String,
    draft_bit_exact_vs_off: Option<bool>,
    overall_decode_tok_s_median: f64,
    overall_decode_tok_s_min: f64,
    overall_decode_tok_s_max: f64,
    overall_prefill_tok_s_median: f64,
    overall_ttft_ms_median: f64,
    overall_nvml_peak_bytes: Option<u64>,
    overall_nvml_end_residency_bytes: Option<u64>,
    total_cuda_graph_captures: u64,
    total_cuda_graph_replays: u64,
    total_cuda_graph_fallbacks: u64,
    eager_parity: Option<EagerParityReport>,
    teacher_forced_dump: Option<serde_json::Value>,
    prompt_summaries: Vec<PromptSummary>,
    raw_trials: Vec<TrialResult>,
}

fn build_session(
    engine: &Arc<Engine>,
    is_cuda: bool,
    enable_graphs: bool,
    store: Arc<CheckpointWeightStore>,
    budget: HardwareBudget,
) -> Result<AuthorSession, String> {
    let spec = RequestSpec::new(
        1,
        OperationId::new("strassen-llm", "cr445-llm-decode-bench"),
        budget,
    );
    let cfg = LiveBackendConfig {
        enable_cuda_graphs: enable_graphs && is_cuda,
        ..LiveBackendConfig::default()
    };
    let mut backend = if is_cuda {
        CudaExecBackend::with_config_cuda(Arc::clone(engine), cfg)
            .map_err(|e| format!("CUDA backend init failed: {e}"))?
    } else {
        CudaExecBackend::with_config(Arc::clone(engine), cfg)
    };
    backend.set_retain_pinned_within_budget(true);
    let mut session = AuthorSession::with_backend(backend, spec);
    session.rebind_weights(store);
    Ok(session)
}

fn attach_slot_config<'a>(
    host: SessionRequestHost<'a>,
    arch: user_pkg::Arch,
    cfg_bytes: &[u8],
    is_gguf: bool,
) -> Result<SessionRequestHost<'a>, String> {
    match arch {
        user_pkg::Arch::Qwen3 => {
            let cfg = Qwen3Config::from_hf_config_json(cfg_bytes)
                .map_err(|e| format!("parse Qwen3Config: {e}"))?;
            host.with_slot_config("llm", &cfg)
                .map_err(|e| e.to_string())
        }
        user_pkg::Arch::Qwen35 => {
            let mut cfg = Qwen35Config::from_hf_config_json(cfg_bytes)
                .map_err(|e| format!("parse Qwen35Config: {e}"))?;
            if is_gguf {
                // Stock llama.cpp Qwen3.5 GGUFs pre-bake `(1 + w)` into RMSNorm weights and
                // permute V/Z/A/B/out_proj heads for modulo (`v_head % Hk`) indexing.
                cfg.zero_centered_rmsnorm = false;
                cfg.gdn_repeat_interleave = false;
            }
            host.with_slot_config("llm", &cfg)
                .map_err(|e| e.to_string())
        }
    }
}

fn run_with_nvml_poll<T, F: FnOnce() -> Result<T, String>>(
    engine: &Arc<Engine>,
    f: F,
) -> Result<(T, Option<u64>, Option<u64>, usize), String> {
    let stop = Arc::new(AtomicBool::new(false));
    let peak = Arc::new(AtomicU64::new(0));
    let samples = Arc::new(AtomicUsize::new(0));
    let eng_c = Arc::clone(engine);
    let stop_c = Arc::clone(&stop);
    let peak_c = Arc::clone(&peak);
    let samples_c = Arc::clone(&samples);
    let handle = std::thread::spawn(move || {
        while !stop_c.load(Ordering::Relaxed) {
            if let Some(b) = sample_nvml_process_bytes(&eng_c) {
                peak_c.fetch_max(b, Ordering::Relaxed);
                samples_c.fetch_add(1, Ordering::Relaxed);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    });
    let res = f();
    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();
    let end = sample_nvml_process_bytes(engine);
    let p = peak.load(Ordering::Relaxed);
    let n = samples.load(Ordering::Relaxed);
    let peak_opt = if p > 0 { Some(p) } else { end };
    res.map(|v| (v, peak_opt, end, n))
}

fn compute_itl(ts: &[Instant]) -> ItlStats {
    if ts.len() < 2 {
        return ItlStats {
            count: 0,
            min_ms: 0.0,
            p50_ms: 0.0,
            p90_ms: 0.0,
            p99_ms: 0.0,
            max_ms: 0.0,
            mean_ms: 0.0,
        };
    }
    let mut diffs: Vec<f64> = ts
        .windows(2)
        .map(|w| w[1].duration_since(w[0]).as_secs_f64() * 1000.0)
        .collect();
    diffs.sort_by(|a, b| a.total_cmp(b));
    let mean = diffs.iter().sum::<f64>() / (diffs.len() as f64);
    ItlStats {
        count: diffs.len(),
        min_ms: diffs[0],
        p50_ms: percentile_sorted(&diffs, 0.50),
        p90_ms: percentile_sorted(&diffs, 0.90),
        p99_ms: percentile_sorted(&diffs, 0.99),
        max_ms: *diffs.last().unwrap_or(&0.0),
        mean_ms: mean,
    }
}

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("argument error: {e}");
            std::process::exit(2);
        }
    };
    let arch = match cli.arch.as_str() {
        "qwen3" => user_pkg::Arch::Qwen3,
        "qwen3_5" | "qwen3.5" => user_pkg::Arch::Qwen35,
        other => {
            eprintln!("unsupported --arch '{other}' (use qwen3 or qwen3_5)");
            std::process::exit(2);
        }
    };
    let (engine, is_cuda) = match open_engine(cli.cuda) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("init error: {e}");
            std::process::exit(2);
        }
    };
    let (gpu_sku, driver_version, total_vram_mib) = if is_cuda {
        query_gpu_info()
    } else {
        ("cpu".into(), "none".into(), None)
    };
    let budget = resolve_budget(is_cuda, total_vram_mib, cli.vram_cap_gib);

    let store = Arc::new(CheckpointWeightStore::new());
    let is_gguf = cli.gguf_file.is_some();
    let (cfg_bytes, tok, source_kind, source_path) = if let Some(ref gguf) = cli.gguf_file {
        let meta = GgufMetadata::from_file(gguf).expect("parse GGUF metadata");
        let cfg_b = if matches!(arch, user_pkg::Arch::Qwen35)
            && let Some(ref tdir) = cli.tokenizer_dir
            && tdir.join("config.json").exists()
        {
            std::fs::read(tdir.join("config.json")).expect("read HF config.json for GGUF Qwen3.5")
        } else {
            meta.to_hf_config_json().expect("GGUF to HF config json")
        };
        let tok = if let Some(ref tdir) = cli.tokenizer_dir {
            load_hf_tokenizer(tdir).expect("load tokenizer-dir")
        } else {
            meta.build_tokenizer().expect("build GGUF tokenizer")
        };
        store
            .mount_gguf_file("llm", gguf, GgufMountOptions::new().with_key_map(qwen_lm::hf_llm_to_gguf_key))
            .expect("mount GGUF file");
        (
            cfg_b,
            tok,
            "gguf".to_owned(),
            gguf.display().to_string(),
        )
    } else if let (Some(tfs_dir), Some(ck_ref)) = (&cli.tensorfs_store, &cli.checkpoint_ref)
    {
        let tfs = ReadOnlyStore::open(tfs_dir).expect("open TensorFS store");
        let ck = Arc::new(open_tensorfs_checkpoint(&tfs, ck_ref).expect("open TensorFS checkpoint"));
        let comp_name = if let Some(ref c) = cli.component {
            c.clone()
        } else if ck.component("transformer").is_ok() {
            "transformer".to_owned()
        } else if ck.component("language_model").is_ok() {
            "language_model".to_owned()
        } else {
            ck.components()
                .first()
                .map(|c| c.name.clone())
                .expect("TensorFS checkpoint has no components")
        };
        let comp = ck.component(&comp_name).expect("resolve component");
        let cfg_b = match ck.asset(&comp_name, "config.json") {
            Ok(b) => b,
            Err(_) => serde_json::to_vec(&comp.config).expect("serialize component config"),
        };
        let tok = if let Some(ref tdir) = cli.tokenizer_dir {
            load_hf_tokenizer(tdir).expect("load tokenizer-dir")
        } else {
            load_tokenizer_from_tensorfs(&ck, &comp_name).expect("load TensorFS tokenizer")
        };
        store
            .mount(CheckpointMount::new("llm", Arc::clone(&ck), comp_name.clone()).with_key_map(qwen_lm::hf_llm_to_gguf_key))
            .expect("mount TensorFS component");
        (
            cfg_b,
            tok,
            "tensorfs".to_owned(),
            format!("{}#{ck_ref}({comp_name})", tfs_dir.display()),
        )
    } else {
        let dir = cli.checkpoint_dir.as_ref().unwrap();
        let cfg_b = std::fs::read(dir.join("config.json")).expect("read config.json");
        let tok = load_hf_tokenizer(cli.tokenizer_dir.as_deref().unwrap_or(dir))
            .expect("load HF tokenizer");
        store
            .mount_safetensors_dir(
                "llm",
                dir,
                SafetensorsMountOptions::new().with_key_map(qwen_lm::hf_llm_to_gguf_key),
            )
            .expect("mount safetensors dir");
        (
            cfg_b,
            tok,
            "hf_safetensors".to_owned(),
            dir.display().to_string(),
        )
    };

    let draft_policy = match cli.draft_force {
        Some(k) if k > 0 => strassen::prelude::DraftPolicy::Force(k as u32),
        _ => strassen::prelude::DraftPolicy::Off,
    };
    let draft_policy_str = match cli.draft_force {
        Some(k) if k > 0 => format!("DraftPolicy::Force({k})"),
        _ => "DraftPolicy::Off".to_owned(),
    };

    // Build ONE warm persistent session with CUDA Graphs enabled.
    let mut session =
        build_session(&engine, is_cuda, true, Arc::clone(&store), budget).expect("build session");

    // Dedicated prefill benchmark mode (`--pp <len>`, exact `100 + (i % 5000)` synthetic token IDs
    // matching `llama_prompt_bench.cpp:223`).
    if let Some(pp_len) = cli.pp_len {
        let pp_ids: Vec<u32> = (0..pp_len).map(|i| 100u32 + (i % 5000) as u32).collect();
        for w in 0..cli.warmup {
            let mut host = attach_slot_config(
                SessionRequestHost::new(&mut session)
                    .with_resolver(store.as_ref())
                    .with_tokenizer("llm", tok.clone()),
                arch,
                &cfg_bytes,
                is_gguf,
            )
            .expect("attach config");
            let _ = with_request(&mut host, |req| {
                block_on(user_pkg::prefill_only(req, arch, &pp_ids))
            })
            .unwrap_or_else(|e| panic!("pp warmup {w} failed: {e}"));
        }
        let mut pp_ms_vec = Vec::with_capacity(cli.trials);
        let mut pp_tps_vec = Vec::with_capacity(cli.trials);
        let mut peak_vram: Option<u64> = None;
        for t_idx in 0..cli.trials {
            let ((wall_s, llm_st), pv, _ev, _ns) = run_with_nvml_poll(&engine, || {
                let mut host = attach_slot_config(
                    SessionRequestHost::new(&mut session)
                        .with_resolver(store.as_ref())
                        .with_tokenizer("llm", tok.clone()),
                    arch,
                    &cfg_bytes,
                    is_gguf,
                )?;
                let wall_s = with_request(&mut host, |req| {
                    block_on(user_pkg::prefill_only(req, arch, &pp_ids))
                })
                .map_err(|e| e.to_string())?;
                Ok((wall_s, host.llm_stats()))
            })
            .expect("pp trial failed");
            if let Some(p) = pv {
                peak_vram = Some(peak_vram.map_or(p, |c| c.max(p)));
            }
            let ms = if llm_st.last_prefill_us > 0 {
                llm_st.last_prefill_us as f64 / 1000.0
            } else {
                wall_s * 1000.0
            };
            let tps = (pp_len as f64) / (ms / 1000.0);
            pp_ms_vec.push(ms);
            pp_tps_vec.push(tps);
            eprintln!(
                "[pp{pp_len}] trial={t_idx}: prefill={tps:.1} tok/s ({ms:.2} ms, wall={:.2} ms) peak_vram={:?} MiB",
                wall_s * 1000.0,
                pv.map(|b| b / (1024 * 1024))
            );
        }
        let end_vram = sample_nvml_process_bytes(&engine);
        let binary_sha256 = std::env::current_exe()
            .ok()
            .and_then(|p| sha256_file(&p).ok());
        let (sidecar_path, sidecar_sha256) = if let Some(id) = loaded_sidecar_identity() {
            (Some(id.path.display().to_string()), Some(id.sha256))
        } else if is_cuda {
            let p = discover_sidecar_path(engine.arch());
            let sha = p.as_deref().and_then(|pp| sha256_file(pp).ok());
            (p.map(|pp| pp.display().to_string()), sha)
        } else {
            (None, None)
        };
        let pp_json = serde_json::json!({
            "schema_version": "cr445.llm_prefill_bench.v1",
            "git_sha": detect_git_sha(),
            "binary_sha256": binary_sha256,
            "sidecar_path": sidecar_path,
            "sidecar_sha256": sidecar_sha256,
            "gpu_sku": gpu_sku,
            "driver_version": driver_version,
            "arch": cli.arch,
            "source_kind": source_kind,
            "source_path": source_path,
            "pp_len": pp_len,
            "trials": cli.trials,
            "warmup": cli.warmup,
            "prefill_tok_s_median": median_f64(&pp_tps_vec),
            "prefill_tok_s_min": pp_tps_vec.iter().copied().fold(f64::INFINITY, f64::min),
            "prefill_tok_s_max": pp_tps_vec.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            "prefill_ms_median": median_f64(&pp_ms_vec),
            "nvml_peak_bytes": peak_vram,
            "nvml_end_residency_bytes": end_vram,
            "raw_prefill_tok_s": pp_tps_vec,
            "raw_prefill_ms": pp_ms_vec,
        });
        let s = serde_json::to_string_pretty(&pp_json).unwrap();
        if let Some(ref p) = cli.out_json {
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(p, &s).expect("write out-json");
        }
        println!("{s}");
        return;
    }

    // Tokenize all prompts once.
    let mut prompt_id_lists: Vec<Vec<u32>> = Vec::with_capacity(cli.prompts.len());
    {
        let mut host = attach_slot_config(
            SessionRequestHost::new(&mut session)
                .with_resolver(store.as_ref())
                .with_tokenizer("llm", tok.clone()),
            arch,
            &cfg_bytes,
            is_gguf,
        )
        .expect("attach config");
        for p in &cli.prompts {
            let ids = with_request(&mut host, |req| user_pkg::tokenize_prompt(req, p))
                .expect("tokenize prompt");
            prompt_id_lists.push(ids);
        }
    }

    // Warmup runs (captures CUDA Graph & populates pinned weights + KV bucket).
    for w in 0..cli.warmup {
        let mut host = attach_slot_config(
            SessionRequestHost::new(&mut session)
                .with_resolver(store.as_ref())
                .with_tokenizer("llm", tok.clone()),
            arch,
            &cfg_bytes,
            is_gguf,
        )
        .expect("attach config");
        let _ = with_request(&mut host, |req| {
            block_on(user_pkg::generate_from_ids(
                req,
                arch,
                &prompt_id_lists[0],
                cli.decode_tokens.min(32).max(8),
                draft_policy,
            ))
        })
        .unwrap_or_else(|e| panic!("warmup {w} failed: {e}"));
    }

    let mut raw_trials = Vec::new();
    let mut prompt_summaries = Vec::new();
    let mut overall_peak_vram: Option<u64> = None;

    for (p_idx, (prompt, pids)) in cli.prompts.iter().zip(prompt_id_lists.iter()).enumerate() {
        let mut p_decode_tok_s = Vec::new();
        let mut p_decode_ms_tok = Vec::new();
        let mut p_prefill_tok_s = Vec::new();
        let mut p_ttft_ms = Vec::new();
        let mut p_itl_p50 = Vec::new();
        let mut p_itl_p90 = Vec::new();
        let mut p_itl_p99 = Vec::new();
        let mut first_tokens: Option<Vec<u32>> = None;
        let mut first_text = String::new();
        let mut all_identical = true;

        for t_idx in 0..cli.trials {
            let cap_before = session.stats().cuda_graph_captures;
            let rep_before = session.stats().cuda_graph_replays;
            let fb_before = session.stats().cuda_graph_fallbacks;

            let token_ts = Arc::new(Mutex::new(Vec::<Instant>::with_capacity(
                cli.decode_tokens as usize + 4,
            )));
            let ts_cb = Arc::clone(&token_ts);

            let ((out, wall_s, llm_st, io_hist), peak_v, end_v, n_samp) =
                run_with_nvml_poll(&engine, || {
                    let mut host = attach_slot_config(
                        SessionRequestHost::new(&mut session)
                            .with_resolver(store.as_ref())
                            .with_tokenizer("llm", tok.clone())
                            .with_text_delta_cb(move |_d: &TextDelta| {
                                if let Ok(mut v) = ts_cb.lock() {
                                    v.push(Instant::now());
                                }
                            }),
                        arch,
                        &cfg_bytes,
                        is_gguf,
                    )?;
                    let (out, wall_s) = with_request(&mut host, |req| {
                        block_on(user_pkg::generate_from_ids(
                            req,
                            arch,
                            pids,
                            cli.decode_tokens,
                            draft_policy,
                        ))
                    })
                    .map_err(|e| e.to_string())?;
                    let llm_st = host.llm_stats();
                    let io_hist = host.run_io_history().to_vec();
                    Ok((out, wall_s, llm_st, io_hist))
                })
                .expect("benchmark trial failed");

            if let Some(pv) = peak_v {
                overall_peak_vram = Some(overall_peak_vram.map_or(pv, |cur| cur.max(pv)));
            }

            let cap_delta = session.stats().cuda_graph_captures.saturating_sub(cap_before);
            let rep_delta = session.stats().cuda_graph_replays.saturating_sub(rep_before);
            let fb_delta = session.stats().cuda_graph_fallbacks.saturating_sub(fb_before);

            let decode_steps = llm_st.last_decode_steps;
            let decode_ms = llm_st.last_decode_us as f64 / 1000.0;
            let decode_tok_s = if decode_steps > 0 && decode_ms > 0.0 {
                (decode_steps as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            };
            let decode_ms_per_tok = if decode_steps > 0 {
                decode_ms / (decode_steps as f64)
            } else {
                0.0
            };
            let prefill_ms = llm_st.last_prefill_us as f64 / 1000.0;
            let prefill_tok_s = if llm_st.last_prefill_tokens > 0 && prefill_ms > 0.0 {
                (llm_st.last_prefill_tokens as f64) / (prefill_ms / 1000.0)
            } else {
                0.0
            };
            let ttft_ms = llm_st.last_ttft_us as f64 / 1000.0;

            let ts = token_ts.lock().unwrap();
            let itl = compute_itl(&ts);

            // Exclude index 0 (prefill) when summarizing steady decode per-token H2D/D2H.
            let decode_io = if io_hist.len() > 1 {
                &io_hist[1..]
            } else {
                &io_hist[..]
            };
            let mut h2d_s: Vec<u64> = decode_io.iter().map(|&(h, _)| h).collect();
            let mut d2h_s: Vec<u64> = decode_io.iter().map(|&(_, d)| d).collect();
            h2d_s.sort_unstable();
            d2h_s.sort_unstable();
            let h2d_med = h2d_s.get(h2d_s.len() / 2).copied().unwrap_or(0);
            let d2h_med = d2h_s.get(d2h_s.len() / 2).copied().unwrap_or(0);
            let d2h_last = decode_io.last().map_or(0, |&(_, d)| d);

            if let Some(ref ft) = first_tokens {
                if ft != &out.tokens {
                    all_identical = false;
                }
            } else {
                first_tokens = Some(out.tokens.clone());
                first_text = out.text.clone();
            }

            p_decode_tok_s.push(decode_tok_s);
            p_decode_ms_tok.push(decode_ms_per_tok);
            p_prefill_tok_s.push(prefill_tok_s);
            p_ttft_ms.push(ttft_ms);
            p_itl_p50.push(itl.p50_ms);
            p_itl_p90.push(itl.p90_ms);
            p_itl_p99.push(itl.p99_ms);

            let drafted_tokens = out.usage.drafted;
            let accepted_tokens = out.usage.accepted;
            eprintln!(
                "[bench] prompt={p_idx} trial={t_idx}: decode={decode_tok_s:.2} tok/s ({decode_ms_per_tok:.3} ms/tok, steps={decode_steps}) prefill={prefill_tok_s:.1} tok/s ttft={ttft_ms:.2}ms replays={rep_delta} fb={fb_delta} h2d={h2d_med}B d2h={d2h_med}B draft={accepted_tokens}/{drafted_tokens} peak_vram={:?} MiB",
                peak_v.map(|b| b / (1024 * 1024))
            );

            raw_trials.push(TrialResult {
                prompt_index: p_idx,
                trial_index: t_idx,
                prompt_tokens: pids.len(),
                generated_tokens_count: out.tokens.len(),
                decode_steps,
                prefill_ms,
                prefill_tok_s,
                ttft_ms,
                decode_ms,
                decode_tok_s,
                decode_ms_per_tok,
                wall_ms: wall_s * 1000.0,
                itl_ms: itl,
                cuda_graph_captures_delta: cap_delta,
                cuda_graph_replays_delta: rep_delta,
                cuda_graph_fallbacks_delta: fb_delta,
                decode_h2d_bytes_median: h2d_med,
                decode_d2h_bytes_median: d2h_med,
                decode_d2h_bytes_last: d2h_last,
                drafted_tokens,
                accepted_tokens,
                nvml_peak_bytes: peak_v,
                nvml_end_residency_bytes: end_v,
                nvml_sample_count: n_samp,
                stop_reason: format!("{:?}", out.stop),
                generated_token_ids: out.tokens,
            });
        }

        let min_ts = p_decode_tok_s
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let max_ts = p_decode_tok_s
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        prompt_summaries.push(PromptSummary {
            prompt_index: p_idx,
            prompt: prompt.clone(),
            prompt_ids: pids.clone(),
            trials: cli.trials,
            decode_tok_s_median: median_f64(&p_decode_tok_s),
            decode_tok_s_min: min_ts,
            decode_tok_s_max: max_ts,
            decode_ms_per_tok_median: median_f64(&p_decode_ms_tok),
            prefill_tok_s_median: median_f64(&p_prefill_tok_s),
            ttft_ms_median: median_f64(&p_ttft_ms),
            itl_p50_ms_median: median_f64(&p_itl_p50),
            itl_p90_ms_median: median_f64(&p_itl_p90),
            itl_p99_ms_median: median_f64(&p_itl_p99),
            all_trials_identical_tokens: all_identical,
            sample_generated_text: first_text,
            sample_generated_tokens: first_tokens.unwrap_or_default(),
        });
    }

    // When benchmarking `--draft-force`, also check greedy bit-exact equivalence against
    // `DraftPolicy::Off` on prompt 0!
    let draft_bit_exact_vs_off = if cli.draft_force.is_some_and(|k| k > 0) {
        let mut host = attach_slot_config(
            SessionRequestHost::new(&mut session)
                .with_resolver(store.as_ref())
                .with_tokenizer("llm", tok.clone()),
            arch,
            &cfg_bytes,
            is_gguf,
        )
        .expect("attach config");
        let (off_out, _) = with_request(&mut host, |req| {
            block_on(user_pkg::generate_from_ids(
                req,
                arch,
                &prompt_id_lists[0],
                cli.decode_tokens,
                strassen::prelude::DraftPolicy::Off,
            ))
        })
        .expect("draft-off reference run failed");
        let exact = off_out.tokens == prompt_summaries[0].sample_generated_tokens;
        eprintln!("[parity] draft_force vs DraftPolicy::Off bit_exact={exact}");
        Some(exact)
    } else {
        None
    };

    let total_captures = session.stats().cuda_graph_captures;
    let total_replays = session.stats().cuda_graph_replays;
    let total_fallbacks = session.stats().cuda_graph_fallbacks;
    let end_residency = sample_nvml_process_bytes(&engine);

    // TRUE incremental teacher-forced full-vocab F32 logits dump (`cr-445` Codex review item #1):
    // 1. Run incremental CUDA-graphed replay (`session`) on the forced continuation first while
    //    `session` is warm, then drop `session` before allocating `eager_sess` so 4B/9B models
    //    never hold two copies of resident weights simultaneously.
    let dump_dir = cli
        .dump_logits_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("/tmp/cr445_teacher_forced"));
    let base_prompt = &prompt_id_lists[0];
    let gen_seq = &prompt_summaries[0].sample_generated_tokens;
    let target_steps = if cli.teacher_forced_steps > 0 {
        cli.teacher_forced_steps.min(gen_seq.len())
    } else {
        0
    };
    let forced_cont = if target_steps > 0 {
        gen_seq[..target_steps.saturating_sub(1)].to_vec()
    } else {
        Vec::new()
    };

    let replay_tf = if target_steps > 0 {
        let _ = std::fs::create_dir_all(&dump_dir);
        let cap_before = session.stats().cuda_graph_captures;
        let rep_before = session.stats().cuda_graph_replays;
        let fb_before = session.stats().cuda_graph_fallbacks;
        let replay_vocab = Arc::new(AtomicUsize::new(0));
        let replay_top1 = Arc::new(Mutex::new(Vec::<u32>::with_capacity(target_steps)));
        let replay_logits = Arc::new(Mutex::new(Vec::<f32>::new()));
        {
            let collector = ForcedHistoryLogitCollector {
                forced_continuation: forced_cont.clone(),
                step: 0,
                vocab_size: Arc::clone(&replay_vocab),
                top1_ids: Arc::clone(&replay_top1),
                all_logits: Arc::clone(&replay_logits),
            };
            let mut host = attach_slot_config(
                SessionRequestHost::new(&mut session)
                    .with_resolver(store.as_ref())
                    .with_tokenizer("llm", tok.clone())
                    .with_logit_filter(collector),
                arch,
                &cfg_bytes,
                is_gguf,
            )
            .expect("attach config");
            let _ = with_request(&mut host, |req| {
                block_on(user_pkg::generate_from_ids(
                    req,
                    arch,
                    base_prompt,
                    target_steps as u32,
                    strassen::prelude::DraftPolicy::Off,
                ))
            })
            .expect("incremental replay teacher-forced run failed");
        }
        let replay_cap_delta = session.stats().cuda_graph_captures - cap_before;
        let replay_rep_delta = session.stats().cuda_graph_replays - rep_before;
        let replay_fb_delta = session.stats().cuda_graph_fallbacks - fb_before;
        let replay_bin = dump_dir.join("teacher_forced_logits_f32.bin");
        write_f32_bin(&replay_bin, &replay_logits.lock().unwrap());
        let replay_top1_vec = replay_top1.lock().unwrap().clone();
        Some((
            replay_vocab.load(Ordering::Relaxed),
            replay_top1_vec,
            replay_cap_delta,
            replay_rep_delta,
            replay_fb_delta,
            replay_bin,
        ))
    } else {
        None
    };

    drop(session);

    // Optional eager vs CUDA-graphed free-running greedy parity + incremental eager forced-history
    // logit dump on a fresh eager session (matched forced history, zero double weight residency).
    let mut eager_sess_opt = if cli.verify_eager_parity || target_steps > 0 {
        Some(
            build_session(&engine, is_cuda, false, Arc::clone(&store), budget)
                .expect("build eager session"),
        )
    } else {
        None
    };

    let eager_parity = if cli.verify_eager_parity {
        let eager_sess = eager_sess_opt.as_mut().unwrap();
        let mut host = attach_slot_config(
            SessionRequestHost::new(eager_sess)
                .with_resolver(store.as_ref())
                .with_tokenizer("llm", tok.clone()),
            arch,
            &cfg_bytes,
            is_gguf,
        )
        .expect("attach config");
        let (eager_out, _) = with_request(&mut host, |req| {
            block_on(user_pkg::generate_from_ids(
                req,
                arch,
                &prompt_id_lists[0],
                cli.decode_tokens,
                draft_policy,
            ))
        })
        .expect("eager parity run failed");
        let eager_st = host.llm_stats();
        let eager_tok_s = if eager_st.last_decode_steps > 0 && eager_st.last_decode_us > 0 {
            (eager_st.last_decode_steps as f64) / (eager_st.last_decode_us as f64 / 1e6)
        } else {
            0.0
        };
        drop(host);

        let graphed_tok_s = prompt_summaries[0].decode_tok_s_median;
        let graphed_tokens = prompt_summaries[0].sample_generated_tokens.clone();
        let bit_exact = eager_out.tokens == graphed_tokens;
        let first_diff = eager_out
            .tokens
            .iter()
            .zip(graphed_tokens.iter())
            .position(|(a, b)| a != b);
        eprintln!(
            "[parity] eager vs CUDA-graphed bit_exact={bit_exact} first_diff={first_diff:?} (eager={eager_tok_s:.2} tok/s vs graphed={graphed_tok_s:.2} tok/s, speedup={:.2}x)",
            graphed_tok_s / eager_tok_s.max(1e-9)
        );
        Some(EagerParityReport {
            prompt_index: 0,
            decode_tokens: cli.decode_tokens,
            bit_exact_greedy_tokens: bit_exact,
            eager_tok_s,
            graphed_tok_s,
            speedup_vs_eager: graphed_tok_s / eager_tok_s.max(1e-9),
            eager_tokens: eager_out.tokens,
            graphed_tokens,
        })
    } else {
        None
    };

    let teacher_forced_dump = if let Some((
        replay_vocab_sz,
        replay_top1_vec,
        replay_cap_delta,
        replay_rep_delta,
        replay_fb_delta,
        replay_bin,
    )) = replay_tf
    {
        let eager_vocab = Arc::new(AtomicUsize::new(0));
        let eager_top1 = Arc::new(Mutex::new(Vec::<u32>::with_capacity(target_steps)));
        let eager_logits = Arc::new(Mutex::new(Vec::<f32>::new()));
        {
            let eager_sess = eager_sess_opt.as_mut().unwrap();
            let collector = ForcedHistoryLogitCollector {
                forced_continuation: forced_cont.clone(),
                step: 0,
                vocab_size: Arc::clone(&eager_vocab),
                top1_ids: Arc::clone(&eager_top1),
                all_logits: Arc::clone(&eager_logits),
            };
            let mut host = attach_slot_config(
                SessionRequestHost::new(eager_sess)
                    .with_resolver(store.as_ref())
                    .with_tokenizer("llm", tok.clone())
                    .with_logit_filter(collector),
                arch,
                &cfg_bytes,
                is_gguf,
            )
            .expect("attach config");
            let _ = with_request(&mut host, |req| {
                block_on(user_pkg::generate_from_ids(
                    req,
                    arch,
                    base_prompt,
                    target_steps as u32,
                    strassen::prelude::DraftPolicy::Off,
                ))
            })
            .expect("incremental eager teacher-forced run failed");
        }
        let eager_bin = dump_dir.join("eager_incremental_logits_f32.bin");
        write_f32_bin(&eager_bin, &eager_logits.lock().unwrap());
        let eager_top1_vec = eager_top1.lock().unwrap().clone();

        let eager_first_diff = eager_parity.as_ref().and_then(|ep| {
            ep.eager_tokens
                .iter()
                .zip(ep.graphed_tokens.iter())
                .position(|(a, b)| a != b)
        });
        let timed_vs_replay_first_diff = gen_seq[..target_steps]
            .iter()
            .zip(replay_top1_vec.iter())
            .position(|(a, b)| a != b);
        eprintln!(
            "[teacher-forced-incremental] steps={target_steps} replay_graph=(cap={replay_cap_delta},rep={replay_rep_delta},fb={replay_fb_delta}) timed_argmax_vs_replay_logits_first_diff={timed_vs_replay_first_diff:?} eager_free_first_diff={eager_first_diff:?}"
        );

        Some(serde_json::json!({
            "mode": "incremental_forced_history",
            "steps": target_steps,
            "vocab_size": replay_vocab_sz,
            "prompt_ids": base_prompt,
            "continuation_ids": forced_cont,
            "timed_graphed_tokens_prefix": &gen_seq[..target_steps],
            "top1_ids": replay_top1_vec,
            "eager_top1_ids": eager_top1_vec,
            "timed_argmax_vs_replay_logits_first_diff": timed_vs_replay_first_diff,
            "eager_free_running_first_diff": eager_first_diff,
            "replay_cuda_graph_captures": replay_cap_delta,
            "replay_cuda_graph_replays": replay_rep_delta,
            "replay_cuda_graph_fallbacks": replay_fb_delta,
            "logits_f32_path": replay_bin.display().to_string(),
            "eager_logits_f32_path": eager_bin.display().to_string(),
        }))
    } else {
        None
    };

    let all_dec: Vec<f64> = raw_trials.iter().map(|t| t.decode_tok_s).collect();
    let all_pref: Vec<f64> = raw_trials.iter().map(|t| t.prefill_tok_s).collect();
    let all_ttft: Vec<f64> = raw_trials.iter().map(|t| t.ttft_ms).collect();

    let binary_sha256 = std::env::current_exe()
        .ok()
        .and_then(|p| sha256_file(&p).ok());
    let (sidecar_path, sidecar_sha256) = if let Some(id) = loaded_sidecar_identity() {
        (Some(id.path.display().to_string()), Some(id.sha256))
    } else if is_cuda {
        let p = discover_sidecar_path(engine.arch());
        let sha = p.as_deref().and_then(|pp| sha256_file(pp).ok());
        (p.map(|pp| pp.display().to_string()), sha)
    } else {
        (None, None)
    };

    let receipt = BenchReceipt {
        schema_version: "cr445.llm_decode_bench.v1",
        harness_kind: "bench_fixture_strassen_prelude_api",
        git_sha: detect_git_sha(),
        binary_sha256,
        sidecar_path,
        sidecar_sha256,
        gpu_sku,
        driver_version,
        total_vram_mib,
        arch: cli.arch,
        source_kind,
        source_path,
        decode_tokens_requested: cli.decode_tokens,
        trials_per_prompt: cli.trials,
        warmup_runs: cli.warmup,
        sampling: "greedy (temp=0.0)",
        draft_policy: draft_policy_str,
        draft_bit_exact_vs_off,
        overall_decode_tok_s_median: median_f64(&all_dec),
        overall_decode_tok_s_min: all_dec.iter().copied().fold(f64::INFINITY, f64::min),
        overall_decode_tok_s_max: all_dec.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        overall_prefill_tok_s_median: median_f64(&all_pref),
        overall_ttft_ms_median: median_f64(&all_ttft),
        overall_nvml_peak_bytes: overall_peak_vram,
        overall_nvml_end_residency_bytes: end_residency,
        total_cuda_graph_captures: total_captures,
        total_cuda_graph_replays: total_replays,
        total_cuda_graph_fallbacks: total_fallbacks,
        eager_parity,
        teacher_forced_dump,
        prompt_summaries,
        raw_trials,
    };

    let json = serde_json::to_string_pretty(&receipt).unwrap();
    if let Some(ref p) = cli.out_json {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(p, &json).expect("write out-json");
    }
    println!("{json}");
}
