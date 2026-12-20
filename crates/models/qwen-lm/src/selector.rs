//! Evidence-driven D3 lookup. Family and capacity labels are descriptive only.
//! No native route ships by default. Selection rechecks the evidence on every read.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::{Error, Result};

use crate::config::QwenArch;
use crate::moe_stream::MemoryRegime;

/// Selected LLM execution backend for an exact qualification key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmBackendChoice {
    /// Pure-Rust Strassen `crates/models/qwen-lm` over unmodified MIT `ggml-cuda`.
    NativeStrassen,
    /// Isolated OS-process `crates/llm` (`cozy-llama`) retained per Owner Decision D3.
    CozyLlamaFallback,
}

/// Coarse LLM / VLM architecture family axis in the D3 qualification matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmModelFamily {
    /// Dense Qwen3 (`0.6B`..`14B`).
    Qwen3Dense,
    /// Dense multimodal Qwen2.5-VL / Qwen3-VL.
    Qwen3VlDense,
    /// Dense hybrid Gated DeltaNet + Attention Qwen3.5 (`9B` / `27B`).
    Qwen35Dense,
    /// Hybrid GDN + QSA/Full + 256-expert MoE + PLE + MTP (`qwen4-35b-a3b` / `qwen35moe` / `qwen4exp`).
    Qwen4Moe35BA3B,
    /// Dense Mistral3 (FLUX.2 `[dev]` TE).
    Mistral3Dense,
    /// Dense Gemma4 (LTX-2.5 TE).
    Gemma4Dense,
}

impl LlmModelFamily {
    /// Map a [`QwenArch`] into its canonical D3 [`LlmModelFamily`].
    #[inline]
    pub const fn from_arch(arch: QwenArch) -> Self {
        match arch {
            QwenArch::Qwen3 => Self::Qwen3Dense,
            QwenArch::Qwen25Vl | QwenArch::Qwen3Vl => Self::Qwen3VlDense,
            QwenArch::Qwen35 => Self::Qwen35Dense,
            QwenArch::Qwen35Moe | QwenArch::Qwen4Exp => Self::Qwen4Moe35BA3B,
            QwenArch::Mistral3 => Self::Mistral3Dense,
            QwenArch::Gemma4 => Self::Gemma4Dense,
        }
    }
}

/// GPU / accelerator memory class axis in the D3 qualification matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVramClass {
    /// Tight 6–8 GiB VRAM cap (laptop GPUs or explicit `--gpu-memory-limit 6GiB`).
    Small6To8GiB,
    /// Mid-range 12–16 GiB cards (RTX 4070 / RTX 4060 Ti 16 GiB).
    Mid12To16GiB,
    /// High-VRAM 24 GiB cards (RTX 3090 / RTX 4090).
    High24GiB,
    /// Workstation / datacenter >= 32 GiB cards (RTX 5090 32 GiB, H100, B200).
    Blackwell32GiBPlus,
    /// Apple Silicon unified memory (Metal).
    AppleUnifiedMemory,
    /// CPU-only fallback.
    CpuOnly,
}

impl GpuVramClass {
    /// Classify an accelerator from its available VRAM (in MiB) and target platform.
    pub const fn from_vram_mib_and_platform(vram_mib: usize, platform: TargetPlatform) -> Self {
        match platform {
            TargetPlatform::MacOsMetal => Self::AppleUnifiedMemory,
            TargetPlatform::Cpu => Self::CpuOnly,
            TargetPlatform::LinuxCuda | TargetPlatform::WindowsCuda => {
                if vram_mib >= 30_720 {
                    Self::Blackwell32GiBPlus
                } else if vram_mib >= 22_528 {
                    Self::High24GiB
                } else if vram_mib >= 11_264 {
                    Self::Mid12To16GiB
                } else {
                    Self::Small6To8GiB
                }
            }
        }
    }
}

/// Operating system & compute backend axis in the D3 qualification matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetPlatform {
    LinuxCuda,
    WindowsCuda,
    MacOsMetal,
    Cpu,
}

impl TargetPlatform {
    pub fn for_step_ctx(ctx: &strassen::ctx::StepCtx) -> Self {
        if ctx.engine().is_metal() && strassen::nn::has_ggml_ops(ctx) { Self::MacOsMetal }
        else if ctx.engine().is_cuda() { if cfg!(target_os = "windows") { Self::WindowsCuda } else { Self::LinuxCuda } }
        else { Self::Cpu }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExecutionImpl {
    pub mode: crate::DecodeStepMode,
    pub kv_dtype: crate::KvDType,
    pub checkpoint_has_mtp: bool,
}

impl ExecutionImpl {
    fn axes(self) -> (u8, usize, i32, bool) {
        let mode = match self.mode {
            crate::DecodeStepMode::SingleStepOverlap => 0,
            crate::DecodeStepMode::HostSyncMtp { .. } => 1,
            crate::DecodeStepMode::DeviceCommitMtp { .. } => 2,
        };
        (
            mode,
            self.mode.draft_len(),
            self.kv_dtype.ggml_type().as_raw(),
            self.checkpoint_has_mtp,
        )
    }
}

/// An immutable model revision includes the model name and revision. Any external
/// draft checkpoint is bound by its immutable `draft_identity` (content SHA-256).
/// The execution implementation distinguishes decode mode, draft count and KV format.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualificationKey {
    pub model_revision: String,
    pub weight_encoding: String,
    /// Immutable SHA-256 / content fingerprint of any external draft checkpoint (`--draft-model`).
    #[serde(default)]
    pub draft_identity: Option<String>,
    pub gpu_arch: String,
    pub os: TargetPlatform,
    pub memory_regime: MemoryRegime,
    pub execution_impl: ExecutionImpl,
}

impl QualificationKey {
    fn axes(&self) -> (&str, &str, Option<&str>, &str, TargetPlatform, &str, (u8, usize, i32, bool)) {
        (
            &self.model_revision,
            &self.weight_encoding,
            self.draft_identity.as_deref(),
            &self.gpu_arch,
            self.os,
            self.memory_regime.as_str(),
            self.execution_impl.axes(),
        )
    }

    fn supported(&self) -> bool {
        let draft_ok = self.draft_identity.as_deref().is_none_or(|id| {
            !id.trim().is_empty()
                && !id.starts_with("synthetic:")
                && self.execution_impl.checkpoint_has_mtp
        });
        matches!(
            self.os,
            TargetPlatform::LinuxCuda | TargetPlatform::WindowsCuda | TargetPlatform::MacOsMetal
        ) && !self.model_revision.starts_with("synthetic:")
            && self
                .model_revision
                .split_once('@')
                .is_some_and(|(name, rev)| !name.trim().is_empty() && !rev.trim().is_empty())
            && !self.weight_encoding.trim().is_empty()
            && draft_ok
            && !self.gpu_arch.trim().is_empty()
            && self.execution_impl.mode.draft_len() <= crate::MAX_MTP_DRAFT_STEPS
    }
}

impl Ord for QualificationKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.axes().cmp(&other.axes())
    }
}

impl PartialOrd for QualificationKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Stock llama.cpp using MTP whenever the checkpoint has a draft head.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StockBaseline {
    pub key: QualificationKey,
    pub llama_commit: String,
    pub mtp_enabled: bool,
    pub ctx_1k: StockContext,
    pub ctx_16k: StockContext,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StockContext {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_ids_sha256: String,
    pub generated_ids_sha256: String,
    pub decode_tok_s: f64,
    /// Historical prompt-only timings cannot be compared to streamed first-token latency.
    #[serde(default)]
    pub streamed_ttft: bool,
    pub ttft_ms: f64,
    pub peak_vram_mib: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextProof {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_ids_sha256: String,
    pub generated_ids_sha256: String,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    /// Historical prompt-only timings cannot be compared to streamed first-token latency.
    #[serde(default)]
    pub streamed_ttft: bool,
    pub ttft_ms: f64,
    pub peak_vram_mib: f64,
    pub graph_max_abs_diff: f32,
    pub graph_mean_abs_diff: f64,
    pub graph_replays_by_width: BTreeMap<usize, u64>,
    pub timed_replays_by_width: BTreeMap<usize, u64>,
    pub graph_segments: usize,
    pub graph_has_eager_segments: bool,
}

impl ContextProof {
    fn passes(&self, tokens: usize, stock: &StockContext, width: usize) -> bool {
        let valid_digest = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        self.streamed_ttft && stock.streamed_ttft
            && self.prompt_tokens == tokens && stock.prompt_tokens == tokens
            && self.generated_tokens > 1 && self.generated_tokens == stock.generated_tokens
            && valid_digest(&self.prompt_ids_sha256) && self.prompt_ids_sha256 == stock.prompt_ids_sha256
            && valid_digest(&self.generated_ids_sha256) && self.generated_ids_sha256 == stock.generated_ids_sha256
            && [self.decode_tok_s, self.prefill_tok_s, self.ttft_ms, self.peak_vram_mib,
                stock.decode_tok_s, stock.ttft_ms, stock.peak_vram_mib]
                .iter().all(|x| x.is_finite() && *x > 0.0)
            && self.decode_tok_s >= stock.decode_tok_s
            && self.ttft_ms <= stock.ttft_ms
            && self.peak_vram_mib <= stock.peak_vram_mib
            && (0.0..=1e-3).contains(&self.graph_max_abs_diff)
            && (0.0..=1e-3).contains(&self.graph_mean_abs_diff)
            && self.graph_segments == 1
            && !self.graph_has_eager_segments
            && [&self.graph_replays_by_width, &self.timed_replays_by_width]
                .iter()
                .all(|replays| {
                    replays.contains_key(&width)
                        && replays.iter().all(|(&m, &n)| m > 0 && m <= width && n > 0)
                })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct D3QualificationProof {
    pub baseline: StockBaseline,
    pub ctx_1k: ContextProof,
    pub ctx_16k: ContextProof,
    pub verify_width: usize,
    pub mtp_greedy_parity_verified: bool,
    pub boundary_parity_verified: bool,
    pub json_grammar_verified: bool,
    pub vram_cap_verified: bool,
    pub measured_commit_sha: String,
}

impl D3QualificationProof {
    pub fn meets_d3_cutover_gate(&self) -> bool {
        let stock = &self.baseline;
        let implementation = stock.key.execution_impl;
        let mtp_matches = if implementation.checkpoint_has_mtp {
            stock.mtp_enabled && self.verify_width > 1
                && stock.key.memory_regime.allows_mtp() && self.mtp_greedy_parity_verified
        } else {
            !stock.mtp_enabled && implementation.mode == crate::DecodeStepMode::SingleStepOverlap
                && self.verify_width == 1
        };
        stock.key.supported()
            && include_str!("../../../llm/llama.pin")
                .lines()
                .any(|line| line.strip_prefix("commit=") == Some(stock.llama_commit.as_str()))
            && mtp_matches && self.verify_width == implementation.mode.draft_len() + 1
            && self
                .ctx_1k
                .passes(1024, &stock.ctx_1k, self.verify_width)
            && self
                .ctx_16k
                .passes(16384, &stock.ctx_16k, self.verify_width)
            && self.boundary_parity_verified
            && self.json_grammar_verified
            && self.vram_cap_verified
            && self.measured_commit_sha.len() == 40
            && self
                .measured_commit_sha
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
    }
}

/// There is no persisted backend bit. The proof is the entire cell.
pub type QualificationCell = D3QualificationProof;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionDecision {
    pub key: QualificationKey,
    pub backend: LlmBackendChoice,
    pub memory_regime: MemoryRegime,
    pub mtp_allowed: bool,
    pub meets_d3_gate: bool,
    pub rationale: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct NativeLlmSelector {
    cells: BTreeMap<QualificationKey, QualificationCell>,
}

impl NativeLlmSelector {
    pub fn d3_default() -> Self {
        Self::default()
    }

    pub fn select(&self, key: &QualificationKey) -> SelectionDecision {
        let proof = self
            .cells
            .get(key)
            .filter(|p| p.baseline.key == *key && p.meets_d3_cutover_gate());
        let meets_d3_gate = proof.is_some();
        SelectionDecision {
            key: key.clone(),
            backend: if meets_d3_gate {
                LlmBackendChoice::NativeStrassen
            } else {
                LlmBackendChoice::CozyLlamaFallback
            },
            memory_regime: key.memory_regime,
            mtp_allowed: key.execution_impl.checkpoint_has_mtp && key.memory_regime.allows_mtp(),
            meets_d3_gate,
            rationale: proof.map_or_else(
                || "No matching verified D3 evidence".to_owned(),
                |p| format!("D3 verified at {}", p.measured_commit_sha),
            ),
        }
    }

    pub fn record_qualification_proof(
        &mut self,
        key: &QualificationKey,
        proof: D3QualificationProof,
    ) -> Result<LlmBackendChoice> {
        if proof.baseline.key != *key || !proof.meets_d3_cutover_gate() {
            return Err(Error::Config(format!(
                "D3 evidence missing, failed or mismatched for {key:?}"
            )));
        }
        self.cells.insert(key.clone(), proof);
        Ok(self.select(key).backend)
    }

    /// Select backend while gating [`TargetPlatform::MacOsMetal`] on `has_ggml_ops(ctx)`.
    pub fn select_for_ctx(&self, ctx: &strassen::ctx::StepCtx, key: &QualificationKey) -> SelectionDecision {
        let mut d = self.select(key);
        if key.os == TargetPlatform::MacOsMetal && !strassen::nn::has_ggml_ops(ctx) {
            d.backend = LlmBackendChoice::CozyLlamaFallback;
            d.meets_d3_gate = false;
            d.rationale = "MacOsMetal requires active Metal GGML kernels (has_ggml_ops == false)".to_owned();
        }
        d
    }

    pub fn cells(&self) -> &BTreeMap<QualificationKey, QualificationCell> {
        &self.cells
    }
}
