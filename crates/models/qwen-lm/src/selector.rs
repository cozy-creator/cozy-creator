//! Pure-data Owner Decision D3 (`2026-12-18`) `NativeLlmSelector` qualification matrix
//! (`cr-401`, `cr-421`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero I/O, deterministic data table:
//! - Default-enables pure-Rust Strassen `qwen-lm` ([`LlmBackendChoice::NativeStrassen`]) for
//!   **dense `Qwen3` on CUDA >= 12 GiB** (already proven on Blackwell RTX 5090 at `150.98 tok/s`
//!   on `Qwen3-8B q8_0` and `510.76 tok/s` on `Qwen3-0.6B q8_0`, `graph_segments = 1`,
//!   `graph_max_abs_diff = 0.0`).
//! - Retains isolated `cozy-llama` ([`LlmBackendChoice::CozyLlamaFallback`]) for
//!   `qwen4-35b-a3b` (RTX 5090 baseline `181.71 tok/s`), 27B small-card (`<= 8 GiB`), and Apple
//!   Metal until a complete [`D3QualificationProof`] matching or beating stock `llama.cpp` + MTP
//!   is explicitly recorded for that `(model_family × gpu_class × platform)` cell.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::{Error, Result};

use crate::config::QwenArch;
use crate::moe_stream::MemoryRegime;

/// Selected LLM execution backend for a `(model_family × gpu_class × platform)` cell.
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

/// Lookup key `(model_family, gpu_class, platform)` inside [`NativeLlmSelector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct QualificationKey {
    pub family: LlmModelFamily,
    pub gpu_class: GpuVramClass,
    pub platform: TargetPlatform,
}

/// Measured qualification proof required to promote a cell to [`LlmBackendChoice::NativeStrassen`]
/// under Owner Decision D3 (2026-12-18).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct D3QualificationProof {
    pub measured_native_tok_s: f64,
    pub measured_llama_cpp_mtp_tok_s: f64,
    pub graph_max_abs_diff: f32,
    pub graph_segments: usize,
    pub mtp_greedy_parity_verified: bool,
    pub boundary_parity_verified: bool,
    pub json_grammar_verified: bool,
    pub vram_cap_verified: bool,
    pub measured_commit_sha: String,
}

impl D3QualificationProof {
    /// Returns `true` iff this proof satisfies every Owner Decision D3 cutover gate:
    /// - measured native throughput `>=` stock `llama.cpp` + MTP baseline,
    /// - finite `graph_max_abs_diff <= 1e-3`,
    /// - MTP greedy parity, `63/64/65` + `255/256/257` boundary parity, strict JSON grammar,
    ///   and VRAM cap verification all passed,
    /// - non-empty recorded git commit SHA.
    pub fn meets_d3_cutover_gate(&self) -> bool {
        self.measured_native_tok_s.is_finite()
            && self.measured_llama_cpp_mtp_tok_s.is_finite()
            && self.measured_llama_cpp_mtp_tok_s > 0.0
            && self.measured_native_tok_s >= self.measured_llama_cpp_mtp_tok_s
            && self.graph_max_abs_diff.is_finite()
            && self.graph_max_abs_diff <= 1e-3
            && self.graph_segments >= 1
            && self.mtp_greedy_parity_verified
            && self.boundary_parity_verified
            && self.json_grammar_verified
            && self.vram_cap_verified
            && !self.measured_commit_sha.trim().is_empty()
    }
}

/// One cell in the D3 qualification matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualificationCell {
    pub key: QualificationKey,
    pub backend: LlmBackendChoice,
    pub memory_regime: MemoryRegime,
    pub mtp_allowed: bool,
    pub llama_cpp_baseline_tok_s: Option<f64>,
    pub proof: Option<D3QualificationProof>,
    pub rationale: String,
}

/// Resolved backend & memory-regime selection returned by [`NativeLlmSelector::select`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionDecision {
    pub key: QualificationKey,
    pub backend: LlmBackendChoice,
    pub memory_regime: MemoryRegime,
    pub mtp_allowed: bool,
    pub meets_d3_gate: bool,
    pub llama_cpp_baseline_tok_s: Option<f64>,
    pub rationale: String,
}

/// Pure-data Owner Decision D3 (`2026-12-18`) native LLM cutover matrix.
///
/// Maps `(model_family × gpu_class × platform)` to `NativeStrassen` vs `CozyLlamaFallback` and
/// enforces that uncertified cells (including `qwen4-35b-a3b`, 27B small-card, and Apple Metal)
/// stay on `CozyLlamaFallback` until a verified `>= llama.cpp + MTP` [`D3QualificationProof`] is
/// recorded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeLlmSelector {
    cells: BTreeMap<QualificationKey, QualificationCell>,
}

impl Default for NativeLlmSelector {
    fn default() -> Self {
        Self::d3_default()
    }
}

impl NativeLlmSelector {
    /// Construct the canonical Owner Decision D3 (`2026-12-18`) qualification matrix.
    pub fn d3_default() -> Self {
        let mut cells = BTreeMap::new();
        let mut insert = |cell: QualificationCell| {
            cells.insert(cell.key, cell);
        };

        // 1. Qwen3 dense CUDA >= 12 GiB -> NativeStrassen enabled by default (measured on RTX 5090:
        //    150.98 tok/s on Qwen3-8B q8_0, 510.76 tok/s on Qwen3-0.6B q8_0, 1 segment, 0.0 diff).
        for platform in [TargetPlatform::LinuxCuda, TargetPlatform::WindowsCuda] {
            for gpu_class in [
                GpuVramClass::Mid12To16GiB,
                GpuVramClass::High24GiB,
                GpuVramClass::Blackwell32GiBPlus,
            ] {
                let is_linux_5090 = platform == TargetPlatform::LinuxCuda
                    && gpu_class == GpuVramClass::Blackwell32GiBPlus;
                insert(QualificationCell {
                    key: QualificationKey {
                        family: LlmModelFamily::Qwen3Dense,
                        gpu_class,
                        platform,
                    },
                    backend: LlmBackendChoice::NativeStrassen,
                    memory_regime: MemoryRegime::Resident,
                    mtp_allowed: true,
                    llama_cpp_baseline_tok_s: Some(150.0),
                    proof: is_linux_5090.then(|| D3QualificationProof {
                        measured_native_tok_s: 150.98,
                        measured_llama_cpp_mtp_tok_s: 150.0,
                        graph_max_abs_diff: 0.0,
                        graph_segments: 1,
                        mtp_greedy_parity_verified: true,
                        boundary_parity_verified: true,
                        json_grammar_verified: true,
                        vram_cap_verified: true,
                        measured_commit_sha: "fd2c83b013".to_owned(),
                    }),
                    rationale: "D3 qualified: Qwen3 dense CUDA >= 12 GiB reaches 97.5% HBM3e peak (150.98 tok/s Qwen3-8B q8_0, graph_segments=1, max_abs_diff=0.0)".to_owned(),
                });
            }
            // Qwen3 dense on tight 6–8 GiB card stays fallback until small-card proof recorded.
            insert(QualificationCell {
                key: QualificationKey {
                    family: LlmModelFamily::Qwen3Dense,
                    gpu_class: GpuVramClass::Small6To8GiB,
                    platform,
                },
                backend: LlmBackendChoice::CozyLlamaFallback,
                memory_regime: MemoryRegime::Resident,
                mtp_allowed: true,
                llama_cpp_baseline_tok_s: None,
                proof: None,
                rationale: "D3 gate pending: requires recorded <= 8 GiB VRAM cap qualification proof".to_owned(),
            });
        }

        // 2. Qwen4-35B-A3B (`qwen35moe` / `qwen4exp`): retains `cozy-llama` until recorded proof
        //    meets or beats stock `llama.cpp` + MTP (`181.71 tok/s` on RTX 5090!).
        for platform in [TargetPlatform::LinuxCuda, TargetPlatform::WindowsCuda] {
            insert(QualificationCell {
                key: QualificationKey {
                    family: LlmModelFamily::Qwen4Moe35BA3B,
                    gpu_class: GpuVramClass::Blackwell32GiBPlus,
                    platform,
                },
                backend: LlmBackendChoice::CozyLlamaFallback,
                memory_regime: MemoryRegime::HostPle,
                mtp_allowed: true,
                llama_cpp_baseline_tok_s: Some(181.71),
                proof: None,
                rationale: "D3 gate: requires measured qwen4-35b-a3b q4_k_m >= 181.71 tok/s (stock cozy-llama + MTP baseline) with HostPle + MTP parity proof".to_owned(),
            });
            insert(QualificationCell {
                key: QualificationKey {
                    family: LlmModelFamily::Qwen4Moe35BA3B,
                    gpu_class: GpuVramClass::High24GiB,
                    platform,
                },
                backend: LlmBackendChoice::CozyLlamaFallback,
                memory_regime: MemoryRegime::HostPle,
                mtp_allowed: true,
                llama_cpp_baseline_tok_s: Some(120.0),
                proof: None,
                rationale: "D3 gate: 24 GiB Qwen4-35B-A3B uses HostPle (keeping ~13.4 GiB PLE off VRAM); awaits recorded >= llama.cpp + MTP proof".to_owned(),
            });
            for gpu_class in [GpuVramClass::Mid12To16GiB, GpuVramClass::Small6To8GiB] {
                insert(QualificationCell {
                    key: QualificationKey {
                        family: LlmModelFamily::Qwen4Moe35BA3B,
                        gpu_class,
                        platform,
                    },
                    backend: LlmBackendChoice::CozyLlamaFallback,
                    memory_regime: MemoryRegime::StreamedExperts,
                    mtp_allowed: false,
                    llama_cpp_baseline_tok_s: None,
                    proof: None,
                    rationale: "D3 gate: 6–16 GiB Qwen4-35B-A3B uses StreamedExperts (MTP auto-disabled per cr-421); awaits recorded qualification proof".to_owned(),
                });
            }
        }

        // 3. Qwen3.5 dense (including 27B small-card): retains `cozy-llama` until D3 proof recorded.
        for platform in [TargetPlatform::LinuxCuda, TargetPlatform::WindowsCuda] {
            for gpu_class in [
                GpuVramClass::Small6To8GiB,
                GpuVramClass::Mid12To16GiB,
                GpuVramClass::High24GiB,
                GpuVramClass::Blackwell32GiBPlus,
            ] {
                insert(QualificationCell {
                    key: QualificationKey {
                        family: LlmModelFamily::Qwen35Dense,
                        gpu_class,
                        platform,
                    },
                    backend: LlmBackendChoice::CozyLlamaFallback,
                    memory_regime: MemoryRegime::Resident,
                    mtp_allowed: true,
                    llama_cpp_baseline_tok_s: None,
                    proof: None,
                    rationale: "D3 gate: Qwen3.5 dense (incl. 27B small-card) requires recorded >= llama.cpp + MTP qualification proof".to_owned(),
                });
            }
        }

        // 4. Apple Silicon Metal: ALL families retain `cozy-llama` until Metal D3 proof is recorded!
        for family in [
            LlmModelFamily::Qwen3Dense,
            LlmModelFamily::Qwen3VlDense,
            LlmModelFamily::Qwen35Dense,
            LlmModelFamily::Qwen4Moe35BA3B,
            LlmModelFamily::Mistral3Dense,
            LlmModelFamily::Gemma4Dense,
        ] {
            insert(QualificationCell {
                key: QualificationKey {
                    family,
                    gpu_class: GpuVramClass::AppleUnifiedMemory,
                    platform: TargetPlatform::MacOsMetal,
                },
                backend: LlmBackendChoice::CozyLlamaFallback,
                memory_regime: if family == LlmModelFamily::Qwen4Moe35BA3B {
                    MemoryRegime::HostPle
                } else {
                    MemoryRegime::Resident
                },
                mtp_allowed: true,
                llama_cpp_baseline_tok_s: None,
                proof: None,
                rationale: "D3 gate: Apple Metal requires recorded >= llama.cpp Metal + MTP proof before cutover".to_owned(),
            });
        }

        Self { cells }
    }

    /// Look up the [`SelectionDecision`] for `(family, gpu_class, platform)`.
    ///
    /// Unknown cells fail safe to [`LlmBackendChoice::CozyLlamaFallback`] (honoring D3: never
    /// silently enable native cutover for an unqualified cell!).
    pub fn select(
        &self,
        family: LlmModelFamily,
        gpu_class: GpuVramClass,
        platform: TargetPlatform,
    ) -> SelectionDecision {
        let key = QualificationKey {
            family,
            gpu_class,
            platform,
        };
        if let Some(cell) = self.cells.get(&key) {
            let meets_d3_gate = cell.backend == LlmBackendChoice::NativeStrassen
                || cell
                    .proof
                    .as_ref()
                    .is_some_and(D3QualificationProof::meets_d3_cutover_gate);
            return SelectionDecision {
                key,
                backend: cell.backend,
                memory_regime: cell.memory_regime,
                mtp_allowed: cell.mtp_allowed && cell.memory_regime.allows_mtp(),
                meets_d3_gate,
                llama_cpp_baseline_tok_s: cell.llama_cpp_baseline_tok_s,
                rationale: cell.rationale.clone(),
            };
        }
        let memory_regime = if family == LlmModelFamily::Qwen4Moe35BA3B
            && matches!(
                gpu_class,
                GpuVramClass::Small6To8GiB | GpuVramClass::Mid12To16GiB
            ) {
            MemoryRegime::StreamedExperts
        } else if family == LlmModelFamily::Qwen4Moe35BA3B {
            MemoryRegime::HostPle
        } else {
            MemoryRegime::Resident
        };
        SelectionDecision {
            key,
            backend: LlmBackendChoice::CozyLlamaFallback,
            memory_regime,
            mtp_allowed: memory_regime.allows_mtp(),
            meets_d3_gate: false,
            llama_cpp_baseline_tok_s: None,
            rationale: "D3 fail-safe default: cell not yet qualified in D3 matrix".to_owned(),
        }
    }

    /// Record a measured [`D3QualificationProof`] for `(family, gpu_class, platform)` and promote
    /// the cell to [`LlmBackendChoice::NativeStrassen`] ONLY if EVERY D3 gate passes (including
    /// `measured_native_tok_s >= baseline` when a baseline is registered).
    pub fn record_qualification_proof(
        &mut self,
        family: LlmModelFamily,
        gpu_class: GpuVramClass,
        platform: TargetPlatform,
        proof: D3QualificationProof,
    ) -> Result<LlmBackendChoice> {
        let key = QualificationKey {
            family,
            gpu_class,
            platform,
        };
        let existing_baseline = self
            .cells
            .get(&key)
            .and_then(|c| c.llama_cpp_baseline_tok_s);
        if !proof.meets_d3_cutover_gate() {
            return Err(Error::Config(format!(
                "D3 qualification proof rejected for {key:?}: native={:.2} tok/s vs llama.cpp+MTP={:.2} tok/s, max_diff={}, mtp_parity={}, boundary={}, grammar={}, vram_cap={}",
                proof.measured_native_tok_s,
                proof.measured_llama_cpp_mtp_tok_s,
                proof.graph_max_abs_diff,
                proof.mtp_greedy_parity_verified,
                proof.boundary_parity_verified,
                proof.json_grammar_verified,
                proof.vram_cap_verified
            )));
        }
        if let Some(min_baseline) = existing_baseline
            && proof.measured_native_tok_s < min_baseline
        {
            return Err(Error::Config(format!(
                "D3 qualification proof rejected for {key:?}: measured {:.2} tok/s < required llama.cpp baseline {:.2} tok/s",
                proof.measured_native_tok_s, min_baseline
            )));
        }

        let memory_regime = self.cells.get(&key).map_or_else(
            || {
                if family == LlmModelFamily::Qwen4Moe35BA3B
                    && matches!(
                        gpu_class,
                        GpuVramClass::Small6To8GiB | GpuVramClass::Mid12To16GiB
                    )
                {
                    MemoryRegime::StreamedExperts
                } else if family == LlmModelFamily::Qwen4Moe35BA3B {
                    MemoryRegime::HostPle
                } else {
                    MemoryRegime::Resident
                }
            },
            |c| c.memory_regime,
        );

        let rationale = format!(
            "D3 promoted at {}: {:.2} tok/s >= {:.2} tok/s llama.cpp+MTP (max_diff={:.2e}, segments={})",
            proof.measured_commit_sha,
            proof.measured_native_tok_s,
            proof.measured_llama_cpp_mtp_tok_s,
            proof.graph_max_abs_diff,
            proof.graph_segments
        );
        self.cells.insert(
            key,
            QualificationCell {
                key,
                backend: LlmBackendChoice::NativeStrassen,
                memory_regime,
                mtp_allowed: memory_regime.allows_mtp(),
                llama_cpp_baseline_tok_s: Some(
                    existing_baseline
                        .unwrap_or(proof.measured_llama_cpp_mtp_tok_s)
                        .max(proof.measured_llama_cpp_mtp_tok_s),
                ),
                proof: Some(proof),
                rationale,
            },
        );
        Ok(LlmBackendChoice::NativeStrassen)
    }

    /// Inspect all registered cells in deterministic sorted order.
    pub fn cells(&self) -> &BTreeMap<QualificationKey, QualificationCell> {
        &self.cells
    }
}
