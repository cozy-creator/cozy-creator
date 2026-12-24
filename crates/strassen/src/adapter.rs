//! Runtime cross-cutting policies & generic LoRA rank-merge baking (`strassen::adapter`).
//!
//! Provides `#[non_exhaustive]` [`QuantPolicy`], [`AttentionPolicy`], [`LoraFormat`],
//! [`LoraAdapter`], [`LoraSet`], and [`LoraDelta`] so quantization, attention backend
//! selection, and LoRA/DoRA/plate adapters compose cleanly with zero edits to model crates.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::kernels::{QuantLane, SmArch};
use crate::v1::ctx::StepCtx;
use crate::v1::tensor::{DType, Tensor};
use crate::{Error, Result};

/// Quantization lane preference attached to a [`crate::v1::ctx::StepCtx`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum QuantPreference {
    /// SM-aware automatic selection (preserves `fp8.rowwise`/`svdq.nvfp4`/`nvfp4`, uses native
    /// `int8.convrot` on `sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_100`/`sm_120`/`sm_121`, and falls
    /// back to BF16 on `sm_103` B300 which lacks hardware INT8 Tensor Cores).
    #[default]
    Auto,
    ForceBf16,
    ForceFp16,
    ForceInt8,
    ForceFp8,
    ForceFp8Tensorwise,
    ForceNvfp4,
    ForceSvdq,
    ForceW4A8,
}

/// Cross-cutting quantization dispatch policy with optional per-layer/prefix overrides.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct QuantPolicy {
    pub preference: QuantPreference,
    /// Exact key or prefix overrides (longest matching prefix wins).
    #[serde(default)]
    pub layer_overrides: BTreeMap<String, QuantLane>,
}

impl QuantPolicy {
    pub fn auto() -> Self {
        Self::default()
    }

    pub fn force_bf16() -> Self {
        Self {
            preference: QuantPreference::ForceBf16,
            layer_overrides: BTreeMap::new(),
        }
    }

    pub fn force_int8() -> Self {
        Self {
            preference: QuantPreference::ForceInt8,
            layer_overrides: BTreeMap::new(),
        }
    }

    pub fn force_fp8() -> Self {
        Self {
            preference: QuantPreference::ForceFp8,
            layer_overrides: BTreeMap::new(),
        }
    }

    pub fn force_svdq() -> Self {
        Self {
            preference: QuantPreference::ForceSvdq,
            layer_overrides: BTreeMap::new(),
        }
    }

    pub fn force_nvfp4() -> Self {
        Self {
            preference: QuantPreference::ForceNvfp4,
            layer_overrides: BTreeMap::new(),
        }
    }

    pub fn force_w4a8() -> Self {
        Self {
            preference: QuantPreference::ForceW4A8,
            layer_overrides: BTreeMap::new(),
        }
    }

    /// Force every quantizable layer to execute in the specified [`QuantLane`] (unless overridden
    /// via [`Self::with_layer_override`]).
    pub fn force(lane: QuantLane) -> Self {
        let preference = match lane {
            QuantLane::Bf16 => QuantPreference::ForceBf16,
            QuantLane::Fp16 => QuantPreference::ForceFp16,
            QuantLane::Fp8Rowwise => QuantPreference::ForceFp8,
            QuantLane::Fp8Tensorwise => QuantPreference::ForceFp8Tensorwise,
            QuantLane::Int8ConvRot => QuantPreference::ForceInt8,
            QuantLane::Nvfp4 => QuantPreference::ForceNvfp4,
            QuantLane::SvdqNvfp4 => QuantPreference::ForceSvdq,
            QuantLane::W4A8ConvRot => QuantPreference::ForceW4A8,
        };
        Self {
            preference,
            layer_overrides: BTreeMap::new(),
        }
    }

    pub fn with_layer_override(
        mut self,
        key_or_prefix: impl Into<String>,
        lane: QuantLane,
    ) -> Self {
        self.layer_overrides.insert(key_or_prefix.into(), lane);
        self
    }

    /// Resolve the effective execution [`QuantLane`] for `layer_key` given its stored checkpoint
    /// lane and target GPU [`SmArch`].
    pub fn resolve_lane(&self, layer_key: &str, stored_lane: QuantLane, arch: SmArch) -> QuantLane {
        if let Some(&exact) = self.layer_overrides.get(layer_key) {
            return exact;
        }
        let mut best_prefix_len = 0usize;
        let mut best_override: Option<QuantLane> = None;
        for (prefix, &lane) in &self.layer_overrides {
            if layer_key.starts_with(prefix.as_str()) && prefix.len() > best_prefix_len {
                best_prefix_len = prefix.len();
                best_override = Some(lane);
            }
        }
        if let Some(lane) = best_override {
            return lane;
        }

        let spec = arch.spec();
        match self.preference {
            QuantPreference::Auto => match stored_lane {
                QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise => {
                    if spec.has_fp8_tc {
                        stored_lane
                    } else {
                        QuantLane::Bf16
                    }
                }
                QuantLane::SvdqNvfp4 | QuantLane::Nvfp4 => {
                    if spec.has_nvfp4_tc {
                        stored_lane
                    } else {
                        QuantLane::Bf16
                    }
                }
                QuantLane::Int8ConvRot | QuantLane::W4A8ConvRot => {
                    if spec.has_int8_tc {
                        stored_lane
                    } else {
                        // B300 (sm_103) lacks hardware INT8 Tensor Cores; fall back safely to BF16.
                        QuantLane::Bf16
                    }
                }
                other => other,
            },
            QuantPreference::ForceBf16 => QuantLane::Bf16,
            QuantPreference::ForceFp16 => QuantLane::Fp16,
            QuantPreference::ForceInt8 => QuantLane::Int8ConvRot,
            QuantPreference::ForceFp8 => QuantLane::Fp8Rowwise,
            QuantPreference::ForceFp8Tensorwise => QuantLane::Fp8Tensorwise,
            QuantPreference::ForceNvfp4 => QuantLane::Nvfp4,
            QuantPreference::ForceSvdq => QuantLane::SvdqNvfp4,
            QuantPreference::ForceW4A8 => QuantLane::W4A8ConvRot,
        }
    }
}

/// Quality-to-speed inference profile controlling lossy attention & consumer INT8 VAE.
///
/// `minimax-h3` defaults to [`InferenceProfile::Fast`] (`4+4` Hybrid Sol on Turbo, `10+20` on
/// Regular, `1+rest` on Regenerate-2K, plus consumer INT8 H3 Video VAE on `sm_80/86/89/120/121`),
/// while callers can opt into 100% lossless via `profile = "quality"` or `"exact"`.
///
/// Generic [`InferenceProfile::default()`] remains [`InferenceProfile::Quality`]. Under
/// `Quality`, consumer `ArchClass::MmaSync` (`sm_80/86/89/120/121`) quantized image DiTs use
/// 8-bit `Int8Mma` attention by default (`seq_len >= 2048`, block `0` exact 16-bit; Owner
/// decision 2026-12-17), while `--lane bf16`, `InferenceProfile::Exact`, VAEs/decoders, and
/// datacenter `ArchClass::Wgmma`/`ArchClass::Tcgen05` remain 100% 16-bit exact.
/// Strictly zero 4-bit attention backends or defaults exist in any profile (including `Aggressive`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InferenceProfile {
    /// Strict reference precision (100% lossless 16-bit dense attention, 16-bit VAE).
    Exact,
    /// Production default profile: 16-bit exact everywhere except quantized image DiTs on consumer
    /// `ArchClass::MmaSync`, which use 8-bit `Int8Mma` (`seq_len >= 2048`, block `0` exact).
    #[default]
    Quality,
    /// Fast profile: per-`ArchClass` dense (`Int8Mma` on `MmaSync`, `Cudnn` on datacenter
    /// `Wgmma` / `Tcgen05` until a native 8-bit dense kernel beats cuDNN) and H3 Sol `4+4` (Turbo)
    /// / `10+20` (Regular) / `1+rest` (Regenerate-2K) at `tau = 1.0`, with exact 16-bit outlier
    /// layers and consumer INT8 H3 Video VAE.
    Fast,
    /// Opt-in aggressive profile: tighter H3 Sol window (`2+6` Turbo / `6+24` Regular / `0+all`
    /// `tau = 1.75` Regenerate-2K) and per-`ArchClass` 8-bit dense on image DiTs — strictly zero
    /// 4-bit attention defaults.
    Aggressive,
}

impl InferenceProfile {
    /// All inference profiles in canonical order.
    pub const ALL: &'static [Self] = &[Self::Exact, Self::Quality, Self::Fast, Self::Aggressive];

    /// Parse `"exact" | "quality" | "fast" | "aggressive"`, failing loudly on any unknown value.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "exact" => Ok(Self::Exact),
            "quality" => Ok(Self::Quality),
            "fast" => Ok(Self::Fast),
            "aggressive" => Ok(Self::Aggressive),
            other => Err(Error::Config(format!(
                "unknown inference profile {other:?}; expected one of: exact, quality, fast, aggressive"
            ))),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Quality => "quality",
            Self::Fast => "fast",
            Self::Aggressive => "aggressive",
        }
    }

    /// Whether this profile permits opt-in lossy sparse/compressed attention.
    #[inline]
    pub const fn allows_lossy_attention(self) -> bool {
        matches!(self, Self::Fast | Self::Aggressive)
    }

    /// Whether this profile permits consumer-GPU INT8 H3 Video VAE (`h3a-096`).
    #[inline]
    pub const fn allows_consumer_int8_vae(self) -> bool {
        matches!(self, Self::Fast | Self::Aggressive)
    }
}

/// Retired attention backend identifiers that MUST fail loudly rather than be silently ignored.
pub const RETIRED_ATTENTION_BACKENDS: &[&str] = &[
    "flash-attn3-fp8",
    "sageattention-fp16pv",
    "flashinfer-bf16-fp8",
    "sol-bf16-pv",
    "sage3",
    "sageattention3",
    "attn4",
    "int4",
];

/// Minimum sequence length crossover (`2048` tokens) at which automatic 8-bit `QuantizedDense`
/// attention engages on banked image DiTs (`MOSS-Image`, `Qwen-Image 2.1`, `Fibo-2`,
/// `MiniMax H3 Image`, `P-H3-Image`).
pub const IMAGE_QUANTIZED_DENSE_MIN_SEQ_LEN: usize = 2048;

/// Minimum sequence length crossover (`16,384` tokens) at which automatic Hopper
/// `BlockSparseInt8Fp8Wgmma` (`sm_90a`) and Blackwell `BlockSparseFp8Tcgen05` (`sm_100a`/`sm_103a`)
/// block-sparse attention engage over native dense 8-bit attention.
pub const H3_DATACENTER_MIN_SOL_SEQ_LEN: usize = 16_384;

/// Hardware Tensor Core architecture class governing declarative [`AttentionTable`] selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ArchClass {
    /// Ampere / Ada / Consumer Blackwell (`sm_80/86/89/120/121`) using `mma.sync`.
    MmaSync,
    /// Hopper (`sm_90`) using native WGMMA (`sm_90a`).
    Wgmma,
    /// Datacenter Blackwell (`sm_100/103`) using native `tcgen05` (`sm_100a`/`sm_103a`).
    Tcgen05,
}

impl ArchClass {
    /// All hardware attention classes in canonical order.
    pub const ALL: &'static [Self] = &[Self::MmaSync, Self::Wgmma, Self::Tcgen05];

    /// Classify an NVIDIA [`SmArch`] into its attention kernel [`ArchClass`].
    #[inline]
    pub const fn from_sm_arch(arch: SmArch) -> Self {
        match arch {
            SmArch::Sm80 | SmArch::Sm86 | SmArch::Sm89 | SmArch::Sm120 | SmArch::Sm121 => {
                Self::MmaSync
            }
            SmArch::Sm90 => Self::Wgmma,
            SmArch::Sm100 | SmArch::Sm103 => Self::Tcgen05,
        }
    }

    /// Canonical 8-bit dense attention backend for this hardware class.
    #[inline]
    pub const fn dense_8bit_backend(self) -> AttentionBackend {
        match self {
            Self::MmaSync => AttentionBackend::Int8Mma,
            Self::Wgmma => AttentionBackend::Int8Fp8Wgmma,
            Self::Tcgen05 => AttentionBackend::Fp8Tcgen05,
        }
    }

    /// Canonical 8-bit block-sparse attention backend for this hardware class.
    #[inline]
    pub const fn sol_sparse_backend(self) -> AttentionBackend {
        match self {
            Self::MmaSync => AttentionBackend::BlockSparseInt8Mma,
            Self::Wgmma => AttentionBackend::BlockSparseInt8Fp8Wgmma,
            Self::Tcgen05 => AttentionBackend::BlockSparseFp8Tcgen05,
        }
    }

    /// Automatic minimum sequence length crossover for Sol block-sparse attention on this class.
    #[inline]
    pub const fn auto_sol_min_seq_len(self) -> usize {
        match self {
            Self::MmaSync => 0,
            Self::Wgmma | Self::Tcgen05 => H3_DATACENTER_MIN_SOL_SEQ_LEN,
        }
    }
}

/// Model workload family keyed into the declarative [`AttentionTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ModelWorkload {
    /// MiniMax-H3 Turbo (8-step video): Sol `4+4` (`Fast`) / `2+6` (`Aggressive`), always-dense
    /// blocks `0, 1` (`Int8Mma` on `MmaSync`; block `1` exact 16-bit on `Wgmma`/`Tcgen05`).
    H3Turbo,
    /// MiniMax-H3 Regular (30/50-step video): Sol `10+20` (`Fast`) / `6+24` (`Aggressive`),
    /// always-dense blocks `0, 1` (`Int8Mma` on `MmaSync`; block `1` exact 16-bit on `Wgmma`/`Tcgen05`).
    H3Regular,
    /// MiniMax-H3 Regenerate-2K: Sol `1+rest` (`Fast`) / `0+all tau=1.75` (`Aggressive`),
    /// always-dense blocks `0, 1` (`Int8Mma` on `MmaSync`; block `1` exact 16-bit on `Wgmma`/`Tcgen05`).
    H3Regenerate,
    /// Banked long-sequence image DiTs (`MOSS-Image`, `Qwen-Image 2.1`, `Fibo-2`, `MiniMax H3 Image`,
    /// `P-H3-Image`, `FLUX.2`, `FLUX.3-Klein`, `Krea 2`, `Ideogram 4.6`): 8-bit `QuantizedDense`
    /// (`>= 2048` tokens, block `0` exact) by default on consumer `MmaSync` quantized lanes and
    /// under `Fast`/`Aggressive`.
    ImageDit,
    /// Lossless 16-bit VAEs & ViT decoders (`H3ViTDecoder`, SDXL/LTX/Qwen VAEs): always 16-bit exact.
    VaeOrDecoder,
}

impl ModelWorkload {
    /// All model workload classes in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::H3Turbo,
        Self::H3Regular,
        Self::H3Regenerate,
        Self::ImageDit,
        Self::VaeOrDecoder,
    ];
}

/// Decoupled attention precision/layout intent selected by [`AttentionTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AttentionMode {
    /// 16-bit lossless dense (`Cudnn` / `FlashAttention`).
    Exact,
    /// Per-`ArchClass` 8-bit dense (`Int8Mma` / `Int8Fp8Wgmma` / `Fp8Tcgen05`) above `min_seq_len`.
    QuantizedDense { min_seq_len: usize },
    /// Per-`ArchClass` 8-bit Sol block-sparse + 8-bit dense warmup (`tau = tau_x100 / 100.0`).
    SolSparse {
        dense_first_steps: usize,
        dense_last_steps: usize,
        tau_x100: u16,
        min_seq_len: usize,
    },
}

/// Concrete row resolved from [`AttentionTable::lookup`] / [`AttentionTable::lookup_for_lane`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionTableEntry {
    pub workload: ModelWorkload,
    pub profile: InferenceProfile,
    pub arch_class: ArchClass,
    pub mode: AttentionMode,
    pub backend: AttentionBackend,
    pub dense_step_backend: AttentionBackend,
    pub exact_backend: AttentionBackend,
    /// Layer indices that MUST run dense (never sparse Sol), taking `dense_step_backend` unless
    /// also listed in `outlier_layers` or marked `is_exact_layer` (e.g. MiniMax-H3 blocks `0, 1`).
    pub dense_layers: &'static [usize],
    /// Layer indices that ALWAYS run 16-bit exact lossless (`exact_backend`, e.g. image block `0`,
    /// or MiniMax-H3 block `1` when dense attention quantizes coarser than INT8).
    pub outlier_layers: &'static [usize],
}

/// Single declarative source of truth mapping `(ModelWorkload, InferenceProfile, ArchClass, QuantLane)`
/// to exact 16-bit or 8-bit dense / Sol block-sparse attention schedules with strictly zero 4-bit
/// defaults across all profiles and hardware classes.
pub struct AttentionTable;

impl AttentionTable {
    const DENSE_LAYERS_NONE: &'static [usize] = &[];
    const DENSE_LAYERS_H3: &'static [usize] = &[0, 1];
    const EXACT_OUTLIERS_NONE: &'static [usize] = &[];
    const EXACT_OUTLIERS_BLOCK0: &'static [usize] = &[0];
    const EXACT_OUTLIERS_BLOCK1: &'static [usize] = &[1];

    /// Look up the canonical attention configuration for `(workload, profile, arch_class)` under
    /// an unquantized BF16 lane. Call [`Self::lookup_for_lane`] when the DiT checkpoint lane is
    /// known so consumer `ArchClass::MmaSync` quantized image DiTs engage default 8-bit attention.
    #[inline]
    pub const fn lookup(
        workload: ModelWorkload,
        profile: InferenceProfile,
        arch_class: ArchClass,
    ) -> AttentionTableEntry {
        Self::lookup_for_lane(workload, profile, arch_class, QuantLane::Bf16)
    }

    /// Look up the canonical attention configuration for `(workload, profile, arch_class, quant_lane)`.
    #[inline]
    pub const fn lookup_for_lane(
        workload: ModelWorkload,
        profile: InferenceProfile,
        arch_class: ArchClass,
        quant_lane: QuantLane,
    ) -> AttentionTableEntry {
        // VAEs / ViT decoders and InferenceProfile::Exact are ALWAYS 100% 16-bit lossless.
        if matches!(workload, ModelWorkload::VaeOrDecoder)
            || matches!(profile, InferenceProfile::Exact)
        {
            return AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::Exact,
                backend: AttentionBackend::Auto,
                dense_step_backend: AttentionBackend::Auto,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_NONE,
                outlier_layers: Self::EXACT_OUTLIERS_NONE,
            };
        }

        // Reverts #5092: default `exact_backend` stays `Auto` (FP32-accumulate cuDNN/FlashAttention)
        // across all profiles and SM families so protected/exact/block-0/short-seq layers and
        // full-rate workstation/datacenter sm_86/89/120/121 cards never silently drop to FP16-accum.
        // `AttentionBackend::Fp16Accum` remains strictly explicit opt-in via `with_validated_backend`.

        // Owner decision (2026-12-17): enable 8-bit attention by default on consumer mma.sync families for quantized image DiTs (block 0 exact; datacenter Hopper/Blackwell stay exact 16-bit cuDNN).
        if matches!(profile, InferenceProfile::Quality) {
            if matches!(workload, ModelWorkload::ImageDit)
                && matches!(arch_class, ArchClass::MmaSync)
                && quant_lane.is_quantized()
            {
                return AttentionTableEntry {
                    workload,
                    profile,
                    arch_class,
                    mode: AttentionMode::QuantizedDense {
                        min_seq_len: IMAGE_QUANTIZED_DENSE_MIN_SEQ_LEN,
                    },
                    backend: AttentionBackend::Int8Mma,
                    dense_step_backend: AttentionBackend::Int8Mma,
                    exact_backend: AttentionBackend::Auto,
                    dense_layers: Self::DENSE_LAYERS_NONE,
                    outlier_layers: Self::EXACT_OUTLIERS_BLOCK0,
                };
            }
            return AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::Exact,
                backend: AttentionBackend::Auto,
                dense_step_backend: AttentionBackend::Auto,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_NONE,
                outlier_layers: Self::EXACT_OUTLIERS_NONE,
            };
        }

        // Hopper (`sm_90`, `ArchClass::Wgmma`, #4772) and Datacenter Blackwell (`sm_100`/`sm_103`,
        // `ArchClass::Tcgen05`, `cr-387`) route dense attention to `Cudnn` BF16 until a native
        // WGMMA / `tcgen05` 8-bit dense kernel beats cuDNN in a same-pod A/B:
        // H100 H3 dense-step measurement (`reports/strassen-perf-audit-2026-12-17.md`, A3):
        //   `Cudnn` BF16 = 37.4s/step vs `Int8Fp8Wgmma` (`attention_int8_fp8_wgmma.cu`) = 44.6s/step
        //   (~29s regression per 8-step H3 Turbo run). Sparse steps keep `BlockSparseInt8Fp8Wgmma` / `BlockSparseFp8Tcgen05`.
        let dense_backend = match arch_class {
            ArchClass::Wgmma | ArchClass::Tcgen05 => AttentionBackend::Cudnn,
            ArchClass::MmaSync => arch_class.dense_8bit_backend(),
        };
        let sol_8bit = arch_class.sol_sparse_backend();
        let sol_min_seq = arch_class.auto_sol_min_seq_len();
        // NVIDIA Sol policy (`packages/minimax-h3/minimax_h3/official.py:165-170`):
        // - `dense_layers` (`[0, 1]`): never sparse; on consumer `MmaSync` (`Int8Mma`),
        //   blocks 0 and 1 run dense Kitchen INT8 (`0.015` rel L2 on RTX 5090).
        // - `outlier_layers`: block 1 requires exact 16-bit when dense attention quantizes coarser
        //   than INT8 (`Int8Fp8Wgmma` / `Fp8Tcgen05`), while outlier-key blocks `45, 48, 49`
        //   (`KEY_GAIN_CREST = 3.0`) always run exact 16-bit via `AttnSpec::with_exact_layer(true)`.
        let h3_exact_outliers = if dense_backend.is_coarser_than_int8() {
            Self::EXACT_OUTLIERS_BLOCK1
        } else {
            Self::EXACT_OUTLIERS_NONE
        };

        match (workload, profile) {
            (ModelWorkload::H3Turbo, InferenceProfile::Fast) => AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::SolSparse {
                    dense_first_steps: 4,
                    dense_last_steps: 0,
                    tau_x100: 100,
                    min_seq_len: sol_min_seq,
                },
                backend: sol_8bit,
                dense_step_backend: dense_backend,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_H3,
                outlier_layers: h3_exact_outliers,
            },
            (ModelWorkload::H3Turbo, InferenceProfile::Aggressive) => AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::SolSparse {
                    dense_first_steps: 2,
                    dense_last_steps: 0,
                    tau_x100: 100,
                    min_seq_len: sol_min_seq,
                },
                backend: sol_8bit,
                dense_step_backend: dense_backend,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_H3,
                outlier_layers: h3_exact_outliers,
            },
            (ModelWorkload::H3Regular, InferenceProfile::Fast) => AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::SolSparse {
                    dense_first_steps: 10,
                    dense_last_steps: 0,
                    tau_x100: 100,
                    min_seq_len: sol_min_seq,
                },
                backend: sol_8bit,
                dense_step_backend: dense_backend,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_H3,
                outlier_layers: h3_exact_outliers,
            },
            (ModelWorkload::H3Regular, InferenceProfile::Aggressive) => AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::SolSparse {
                    dense_first_steps: 6,
                    dense_last_steps: 0,
                    tau_x100: 100,
                    min_seq_len: sol_min_seq,
                },
                backend: sol_8bit,
                dense_step_backend: dense_backend,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_H3,
                outlier_layers: h3_exact_outliers,
            },
            (ModelWorkload::H3Regenerate, InferenceProfile::Fast) => AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::SolSparse {
                    dense_first_steps: 1,
                    dense_last_steps: 0,
                    tau_x100: 100,
                    min_seq_len: sol_min_seq,
                },
                backend: sol_8bit,
                dense_step_backend: dense_backend,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_H3,
                outlier_layers: h3_exact_outliers,
            },
            (ModelWorkload::H3Regenerate, InferenceProfile::Aggressive) => AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::SolSparse {
                    dense_first_steps: 0,
                    dense_last_steps: 0,
                    tau_x100: 175,
                    min_seq_len: sol_min_seq,
                },
                backend: sol_8bit,
                dense_step_backend: dense_backend,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_H3,
                outlier_layers: h3_exact_outliers,
            },
            // Banked image DiTs: per-ArchClass dense (block 0 exact) under both Fast and
            // Aggressive — strictly zero 4-bit defaults.
            (ModelWorkload::ImageDit, InferenceProfile::Fast | InferenceProfile::Aggressive) => {
                AttentionTableEntry {
                    workload,
                    profile,
                    arch_class,
                    mode: AttentionMode::QuantizedDense {
                        min_seq_len: IMAGE_QUANTIZED_DENSE_MIN_SEQ_LEN,
                    },
                    backend: dense_backend,
                    dense_step_backend: dense_backend,
                    exact_backend: AttentionBackend::Auto,
                    dense_layers: Self::DENSE_LAYERS_NONE,
                    outlier_layers: Self::EXACT_OUTLIERS_BLOCK0,
                }
            }
            // Unreachable due to early return above, kept total for `const fn`.
            (ModelWorkload::VaeOrDecoder, _)
            | (_, InferenceProfile::Exact | InferenceProfile::Quality) => AttentionTableEntry {
                workload,
                profile,
                arch_class,
                mode: AttentionMode::Exact,
                backend: AttentionBackend::Auto,
                dense_step_backend: AttentionBackend::Auto,
                exact_backend: AttentionBackend::Auto,
                dense_layers: Self::DENSE_LAYERS_NONE,
                outlier_layers: Self::EXACT_OUTLIERS_NONE,
            },
        }
    }

    /// Concrete-`SmArch` lookup returning the canonical [`AttentionTableEntry`]; `exact_backend`
    /// is always [`AttentionBackend::Auto`] (FP32-accumulate) unless explicitly pinned by caller.
    #[inline]
    pub const fn lookup_for_arch(
        workload: ModelWorkload,
        profile: InferenceProfile,
        arch: SmArch,
        quant_lane: QuantLane,
    ) -> AttentionTableEntry {
        Self::lookup_for_lane(workload, profile, ArchClass::from_sm_arch(arch), quant_lane)
    }

    /// Build an [`AttentionPolicy`] from the declarative table for `(workload, profile, arch)`
    /// under an unquantized BF16 lane.
    pub fn policy(workload: ModelWorkload, profile: InferenceProfile, arch: SmArch) -> AttentionPolicy {
        Self::policy_for_lane(workload, profile, arch, QuantLane::Bf16)
    }

    /// Build an [`AttentionPolicy`] from the declarative table for
    /// `(workload, profile, arch, quant_lane)`.
    pub fn policy_for_lane(
        workload: ModelWorkload,
        profile: InferenceProfile,
        arch: SmArch,
        quant_lane: QuantLane,
    ) -> AttentionPolicy {
        let entry = Self::lookup_for_arch(workload, profile, arch, quant_lane);
        match entry.mode {
            AttentionMode::Exact => AttentionPolicy::auto().with_profile(profile),
            AttentionMode::QuantizedDense { min_seq_len } => AttentionPolicy {
                profile,
                backend: entry.backend,
                dense_step_backend: entry.dense_step_backend,
                exact_backend: entry.exact_backend,
                dense_first_steps: 0,
                dense_last_steps: 0,
                dense_layers: entry.dense_layers.to_vec(),
                outlier_layers: entry.outlier_layers.to_vec(),
                protected_prefix: 0,
                tau: default_sol_tau(),
                sol_block_size: default_sol_block_size(),
                min_seq_len,
                explicit_backend: false,
            },
            AttentionMode::SolSparse {
                dense_first_steps,
                dense_last_steps,
                tau_x100,
                min_seq_len,
            } => AttentionPolicy {
                profile,
                backend: entry.backend,
                dense_step_backend: entry.dense_step_backend,
                exact_backend: entry.exact_backend,
                dense_first_steps,
                dense_last_steps,
                dense_layers: entry.dense_layers.to_vec(),
                outlier_layers: entry.outlier_layers.to_vec(),
                protected_prefix: 0,
                tau: f32::from(tau_x100) / 100.0,
                sol_block_size: default_sol_block_size(),
                min_seq_len,
                explicit_backend: false,
            },
        }
    }
}

/// Key RMSNorm gain crest-factor threshold (`max(|w|) >= 3.0 * rms(w)`).
///
/// Layers exceeding this crest factor (MiniMax-H3 blocks `45, 48, 49` at `5.1–7.0`; all other
/// blocks are `1.06–1.55`) carry outlier key channels that no coarse quantized scale preserves,
/// so they are automatically forced onto exact lossless dense attention.
pub const KEY_GAIN_CREST: f32 = 3.0;

/// Returns `true` if a key RMSNorm weight vector exhibits an outlier channel crest factor
/// (`max(|w|) >= KEY_GAIN_CREST * rms(w)`).
pub fn has_outlier_key_gain(weights: &[f32]) -> bool {
    if weights.is_empty() {
        return false;
    }
    let mut max_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &w in weights {
        if !w.is_finite() {
            return true;
        }
        let a = f64::from(w).abs();
        if a > max_abs {
            max_abs = a;
        }
        sum_sq += a * a;
    }
    let rms = (sum_sq / (weights.len() as f64)).sqrt();
    rms > 0.0 && max_abs >= f64::from(KEY_GAIN_CREST) * rms
}

/// Attention kernel backend preference (`xs-257` plain ML names; one pin value each, no aliases).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AttentionBackend {
    /// Default 16-bit lossless dense attention (cuDNN 9 Flash / FlashAttention-2).
    #[default]
    Auto,
    /// Lossless cuDNN 9 BF16/FP16 Flash SDPA (`cudnn`).
    Cudnn,
    /// Lossless FlashAttention-2 MMA SDPA (`flash-attention`).
    FlashAttention,
    /// Consumer GeForce (`sm_86`/`sm_89`/`sm_120`/`sm_121`) exact FP16-accum FlashAttention-2
    /// (`flash_attention_fp16acc`): runs `mma.m16n8k16.f16.f16.f16.f16` at full 2x rate
    /// (419 TFLOP/s on RTX 5090 vs 209.5 TFLOP/s for BF16 FP32-accum) with dynamic per-warp/tile
    /// scaling and exact FP32 online softmax + FP32 cross-tile output accumulation. Refused on
    /// datacenter `sm_80`/`sm_90`/`sm_100`/`sm_103` where BF16 FP32-accum already runs full-rate.
    Fp16Accum,
    /// Class A (`MmaSync`) dense INT8 QK^T + INT8 PV (`u8 x s8`, current-call V*1.1) attention (`int8-mma`).
    /// Forbidden on `Sm103` (B300 lacks hardware INT8 Tensor Cores).
    Int8Mma,
    /// Class B (`Wgmma`, `sm_90a`) dense INT8 QK^T + FP8 E4M3 PV attention with fixed int64 K-mean (`int8-fp8-wgmma`).
    Int8Fp8Wgmma,
    /// Class C (`Tcgen05`, `sm_100a`/`sm_103a`) dense Hadamard-128 FP8 E4M3 attention (`fp8-tcgen05`).
    Fp8Tcgen05,
    /// Class A (`MmaSync`) 64×64 block-sparse INT8 QK + INT8 PV attention (`block-sparse-int8-mma`).
    BlockSparseInt8Mma,
    /// Class B (`Wgmma`, `sm_90a`) block-sparse INT8+FP8 WGMMA attention (`block-sparse-int8-fp8-wgmma`).
    BlockSparseInt8Fp8Wgmma,
    /// Class C (`Tcgen05`, `sm_100a`/`sm_103a`) `256x128` super-tile block-sparse FP8 attention (`block-sparse-fp8-tcgen05`).
    BlockSparseFp8Tcgen05,
}

impl AttentionBackend {
    /// Parse an explicit attention backend string (one canonical pin value per backend, no aliases),
    /// refusing retired keys and unknown values loudly.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        let retired_norm = lower.replace('_', "-");
        for &retired in RETIRED_ATTENTION_BACKENDS {
            if retired_norm == retired {
                return Err(Error::Config(format!(
                    "attention backend {trimmed:?} has been retired and is refused; use one of: \
                     auto, cudnn, flash-attention, fp16-accum, int8-mma, int8-fp8-wgmma, fp8-tcgen05, \
                     block-sparse-int8-mma, block-sparse-int8-fp8-wgmma, block-sparse-fp8-tcgen05"
                )));
            }
        }
        match lower.as_str() {
            "auto" => Ok(Self::Auto),
            "cudnn" => Ok(Self::Cudnn),
            "flash-attention" => Ok(Self::FlashAttention),
            "fp16-accum" => Ok(Self::Fp16Accum),
            "int8-mma" => Ok(Self::Int8Mma),
            "int8-fp8-wgmma" => Ok(Self::Int8Fp8Wgmma),
            "fp8-tcgen05" => Ok(Self::Fp8Tcgen05),
            "block-sparse-int8-mma" => Ok(Self::BlockSparseInt8Mma),
            "block-sparse-int8-fp8-wgmma" => Ok(Self::BlockSparseInt8Fp8Wgmma),
            "block-sparse-fp8-tcgen05" => Ok(Self::BlockSparseFp8Tcgen05),
            other => Err(Error::Config(format!(
                "unknown attention backend {other:?}; expected one of: \
                 auto, cudnn, flash-attention, fp16-accum, int8-mma, int8-fp8-wgmma, fp8-tcgen05, \
                 block-sparse-int8-mma, block-sparse-int8-fp8-wgmma, block-sparse-fp8-tcgen05"
            ))),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cudnn => "cudnn",
            Self::FlashAttention => "flash-attention",
            Self::Fp16Accum => "fp16-accum",
            Self::Int8Mma => "int8-mma",
            Self::Int8Fp8Wgmma => "int8-fp8-wgmma",
            Self::Fp8Tcgen05 => "fp8-tcgen05",
            Self::BlockSparseInt8Mma => "block-sparse-int8-mma",
            Self::BlockSparseInt8Fp8Wgmma => "block-sparse-int8-fp8-wgmma",
            Self::BlockSparseFp8Tcgen05 => "block-sparse-fp8-tcgen05",
        }
    }

    /// Whether this backend is a block-sparse attention mode.
    #[inline]
    pub const fn is_sparse(self) -> bool {
        matches!(
            self,
            Self::BlockSparseInt8Mma
                | Self::BlockSparseInt8Fp8Wgmma
                | Self::BlockSparseFp8Tcgen05
        )
    }

    /// Whether this backend uses 4-bit attention quantization (always `false`; 4-bit attention
    /// backends have been deleted).
    #[inline]
    pub const fn is_4bit(self) -> bool {
        false
    }

    /// Whether this backend quantizes attention activations/values (8-bit INT8/FP8),
    /// including `Int8Mma` / `BlockSparseInt8Mma` as well as coarser FP8 kernels.
    #[inline]
    pub const fn is_quantized(self) -> bool {
        matches!(
            self,
            Self::Int8Mma
                | Self::Int8Fp8Wgmma
                | Self::Fp8Tcgen05
                | Self::BlockSparseInt8Mma
                | Self::BlockSparseInt8Fp8Wgmma
                | Self::BlockSparseFp8Tcgen05
        )
    }

    /// Whether this backend quantizes attention activations/values coarser than INT8
    /// (`Int8Fp8Wgmma` / `Fp8Tcgen05` and their block-sparse counterparts), where MiniMax-H3
    /// block 1's activation key outliers (`official.py:166-170`) require falling back to 16-bit exact.
    #[inline]
    pub const fn is_coarser_than_int8(self) -> bool {
        matches!(
            self,
            Self::Int8Fp8Wgmma
                | Self::Fp8Tcgen05
                | Self::BlockSparseInt8Fp8Wgmma
                | Self::BlockSparseFp8Tcgen05
        )
    }

    /// Whether this backend is lossy (quantized or block-sparse).
    #[inline]
    pub const fn is_lossy(self) -> bool {
        matches!(
            self,
            Self::Int8Mma
                | Self::Int8Fp8Wgmma
                | Self::Fp8Tcgen05
                | Self::BlockSparseInt8Mma
                | Self::BlockSparseInt8Fp8Wgmma
                | Self::BlockSparseFp8Tcgen05
        )
    }

    /// Whether `arch` supports the explicit opt-in `Fp16Accum` FlashAttention kernel
    /// (`sm_86`/`sm_89`/`sm_120`/`sm_121`; never enabled by default).
    #[inline]
    pub const fn supports_fp16_accum(arch: SmArch) -> bool {
        matches!(arch, SmArch::Sm86 | SmArch::Sm89 | SmArch::Sm120 | SmArch::Sm121)
    }

    /// Validate that `self` is hardware-supported on `arch`, failing loudly on mismatches
    /// (e.g. `Int8Mma`/`BlockSparseInt8Mma` on `Sm103` B300, `Int8Fp8Wgmma`/`BlockSparseInt8Fp8Wgmma`
    /// off Hopper `Sm90`).
    pub fn validate_for_arch(self, arch: SmArch) -> Result<()> {
        let spec = arch.spec();
        match self {
            Self::Auto | Self::Cudnn | Self::FlashAttention => Ok(()),
            Self::Fp16Accum => {
                if Self::supports_fp16_accum(arch) {
                    Ok(())
                } else {
                    Err(Error::Config(format!(
                        "attention backend fp16-accum is restricted to consumer GeForce architectures (sm_86/sm_89/sm_120/sm_121 where FP16-accum runs at 2x BF16 FP32-accum rate), refused on {arch:?}; use lossless auto/cudnn"
                    )))
                }
            }
            Self::Int8Mma | Self::BlockSparseInt8Mma => {
                if !spec.has_int8_tc {
                    return Err(Error::Config(format!(
                        "attention backend {} is refused on sm_{} (lacks hardware INT8 Tensor Cores); use fp8-tcgen05 / block-sparse-fp8-tcgen05 or lossless auto",
                        self.as_str(),
                        spec.sm_code,
                    )));
                }
                Ok(())
            }
            Self::Int8Fp8Wgmma | Self::BlockSparseInt8Fp8Wgmma => {
                if spec.has_wgmma {
                    Ok(())
                } else {
                    Err(Error::Config(format!(
                        "attention backend {} requires Hopper WGMMA (sm_90), refused on {arch:?}",
                        self.as_str()
                    )))
                }
            }
            Self::Fp8Tcgen05 | Self::BlockSparseFp8Tcgen05 => {
                if spec.has_tcgen05 {
                    Ok(())
                } else {
                    Err(Error::Config(format!(
                        "attention backend {} requires Blackwell tcgen05 Tensor Cores (sm_100/sm_103), refused on {arch:?}",
                        self.as_str()
                    )))
                }
            }
        }
    }
}

/// Default Sol block-selection threshold `tau` (`1.0`).
fn default_sol_tau() -> f32 {
    1.0
}

/// Default Sol block size (`64` tokens).
fn default_sol_block_size() -> usize {
    64
}

/// Cross-cutting attention kernel & sparse-attention schedule policy backed by [`AttentionTable`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AttentionPolicy {
    /// Active inference profile (`InferenceProfile::Quality` by default in `AttentionPolicy::auto()`).
    #[serde(default)]
    pub profile: InferenceProfile,
    pub backend: AttentionBackend,
    /// Dense warmup backend used on non-sparse steps (`step_idx < dense_first_steps`, prefix-heavy
    /// clips, or sequences below `min_seq_len`) inside a block-sparse schedule (`Int8Mma` on
    /// `MmaSync`, `Cudnn` on datacenter `Wgmma` / `Tcgen05` until a native 8-bit dense kernel beats cuDNN).
    #[serde(default)]
    pub dense_step_backend: AttentionBackend,
    /// Lossless 16-bit backend used for exact/outlier layers and protected prefix rows.
    #[serde(default)]
    pub exact_backend: AttentionBackend,
    /// Number of initial denoising steps forced to dense attention.
    pub dense_first_steps: usize,
    /// Number of final denoising steps forced to dense attention.
    pub dense_last_steps: usize,
    /// Layer indices that MUST stay dense (never sparse Sol), routing to `dense_step_backend`
    /// unless also listed in `outlier_layers` or marked `is_exact_layer` (e.g. MiniMax-H3 blocks
    /// `0, 1` per `official.py:_DENSE_ATTENTION_PATHS`).
    #[serde(default)]
    pub dense_layers: Vec<usize>,
    /// Layer indices that always remain 16-bit exact (e.g. image block `0`, H3 block `1` when
    /// dense attention quantizes coarser than INT8, or high-outlier DiT blocks).
    #[serde(default)]
    pub outlier_layers: Vec<usize>,
    /// Number of leading prefix tokens protected from sparse eviction (e.g. text/cond/audio tokens).
    pub protected_prefix: usize,
    /// Sol block-selection threshold `tau` (`mu + tau * sigma`; default `1.0`, Regenerate Aggressive `1.75`).
    #[serde(default = "default_sol_tau")]
    pub tau: f32,
    /// Base Sol block size in tokens (`64`).
    #[serde(default = "default_sol_block_size")]
    pub sol_block_size: usize,
    /// Minimum sequence length crossover required before automatic quantized dense (`2048` on image
    /// DiTs) or Sol sparse (`16_384` on Hopper/Blackwell) engages; cleared to `0` by explicit pins.
    #[serde(default, alias = "min_sol_seq_len")]
    pub min_seq_len: usize,
    /// Whether `backend` was explicitly pinned by the caller rather than resolved from [`AttentionTable`].
    #[serde(default)]
    pub explicit_backend: bool,
}

impl PartialEq for AttentionPolicy {
    fn eq(&self, other: &Self) -> bool {
        self.profile == other.profile
            && self.backend == other.backend
            && self.dense_step_backend == other.dense_step_backend
            && self.exact_backend == other.exact_backend
            && self.dense_first_steps == other.dense_first_steps
            && self.dense_last_steps == other.dense_last_steps
            && self.dense_layers == other.dense_layers
            && self.outlier_layers == other.outlier_layers
            && self.protected_prefix == other.protected_prefix
            && self.tau.to_bits() == other.tau.to_bits()
            && self.sol_block_size == other.sol_block_size
            && self.min_seq_len == other.min_seq_len
            && self.explicit_backend == other.explicit_backend
    }
}

impl Eq for AttentionPolicy {}

impl Default for AttentionPolicy {
    fn default() -> Self {
        Self {
            profile: InferenceProfile::Quality,
            backend: AttentionBackend::Auto,
            dense_step_backend: AttentionBackend::Auto,
            exact_backend: AttentionBackend::Auto,
            dense_first_steps: 0,
            dense_last_steps: 0,
            dense_layers: Vec::new(),
            outlier_layers: Vec::new(),
            protected_prefix: 0,
            tau: default_sol_tau(),
            sol_block_size: default_sol_block_size(),
            min_seq_len: 0,
            explicit_backend: false,
        }
    }
}

impl AttentionPolicy {
    pub fn auto() -> Self {
        Self::default()
    }

    /// Resolve an [`AttentionPolicy`] from the declarative [`AttentionTable`] (unquantized BF16 lane).
    pub fn from_table(workload: ModelWorkload, profile: InferenceProfile, arch: SmArch) -> Self {
        AttentionTable::policy(workload, profile, arch)
    }

    /// Resolve an [`AttentionPolicy`] from the declarative [`AttentionTable`] for an explicit
    /// execution [`QuantLane`].
    pub fn from_table_for_lane(
        workload: ModelWorkload,
        profile: InferenceProfile,
        arch: SmArch,
        quant_lane: QuantLane,
    ) -> Self {
        AttentionTable::policy_for_lane(workload, profile, arch, quant_lane)
    }

    pub fn with_profile(mut self, profile: InferenceProfile) -> Self {
        self.profile = profile;
        self
    }

    pub fn with_backend(mut self, backend: AttentionBackend) -> Self {
        self.backend = backend;
        self
    }

    pub fn with_dense_step_backend(mut self, backend: AttentionBackend) -> Self {
        self.dense_step_backend = backend;
        self
    }

    pub fn with_exact_backend(mut self, backend: AttentionBackend) -> Self {
        self.exact_backend = backend;
        self
    }

    pub fn with_dense_windows(mut self, first_steps: usize, last_steps: usize) -> Self {
        self.dense_first_steps = first_steps;
        self.dense_last_steps = last_steps;
        self
    }

    pub fn with_dense_layers(mut self, layers: Vec<usize>) -> Self {
        self.dense_layers = layers;
        self
    }

    pub fn with_outlier_layers(mut self, layers: Vec<usize>) -> Self {
        self.outlier_layers = layers;
        self
    }

    pub fn with_protected_prefix(mut self, tokens: usize) -> Self {
        self.protected_prefix = tokens;
        self
    }

    pub fn with_tau(mut self, tau: f32) -> Self {
        self.tau = tau;
        self
    }

    pub fn with_min_seq_len(mut self, min_tokens: usize) -> Self {
        self.min_seq_len = min_tokens;
        self
    }

    /// Apply an explicit caller-supplied backend override after validating arch compatibility.
    ///
    /// - Clears `min_seq_len` to `0` so explicit pins are honored at any sequence length.
    /// - When pinning a sparse backend (`BlockSparseInt8Mma | BlockSparseInt8Fp8Wgmma | BlockSparseFp8Tcgen05`),
    ///   preserves the hybrid dense warmup schedule (`dense_first_steps` / `dense_last_steps`).
    /// - When pinning a non-sparse dense backend, clears `dense_first_steps` and `dense_last_steps`
    ///   to `0` so explicit dense pins NEVER flip backends mid-denoise.
    /// - When pinning a 16-bit lossless backend (`Auto`, `Cudnn`, `FlashAttention`, `Fp16Accum`),
    ///   also sets `exact_backend = backend` so exact/outlier layers honor the explicit pin, while
    ///   lossy pins preserve `exact_backend` so exact layers are never quantized.
    pub fn with_validated_backend(mut self, backend: AttentionBackend, arch: SmArch) -> Result<Self> {
        backend.validate_for_arch(arch)?;
        self.backend = backend;
        self.explicit_backend = true;
        self.min_seq_len = 0;
        if !backend.is_sparse() {
            self.dense_first_steps = 0;
            self.dense_last_steps = 0;
        }
        if !backend.is_lossy() {
            self.exact_backend = backend;
        }
        Ok(self)
    }

    /// Prefix-heavy dense cutoff (`xs-142` / `AttentionLayout.sparse`):
    /// returns `true` when the protected prefix covers at least half the score matrix
    /// (`2 * (2 * N * P - P * P) >= N * N`, i.e. `P / N >= 29.29%`), where sparse Sol costs more
    /// than dense attention.
    #[inline]
    pub const fn is_prefix_heavy(live_tokens: usize, protected_prefix: usize) -> bool {
        if live_tokens == 0 {
            return true;
        }
        let n = live_tokens as u128;
        let p = if protected_prefix > live_tokens {
            n
        } else {
            protected_prefix as u128
        };
        2u128 * (2u128 * n * p - p * p) >= n * n
    }

    /// Returns `true` if dense attention should be used for `(layer_idx, step_idx, total_steps)`
    /// rather than the configured lossy/sparse backend.
    pub fn should_use_dense(&self, layer_idx: usize, step_idx: usize, total_steps: usize) -> bool {
        if !self.backend.is_lossy() {
            return true;
        }
        if step_idx < self.dense_first_steps {
            return true;
        }
        if self.dense_last_steps > 0
            && total_steps > 0
            && step_idx + self.dense_last_steps >= total_steps
        {
            return true;
        }
        self.outlier_layers.contains(&layer_idx) || self.dense_layers.contains(&layer_idx)
    }

    /// Returns `true` iff this attention call should execute sparse Sol attention:
    /// checks Sol backend, `min_seq_len`, dense-first/last windows, `outlier_layers`,
    /// `is_exact_layer`, and the `P / N < 29.29%` prefix-heavy cutoff.
    #[allow(clippy::too_many_arguments)]
    pub fn is_sparse_call(
        &self,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
        live_tokens: usize,
        protected_prefix: usize,
        is_exact_layer: bool,
    ) -> bool {
        if !self.backend.is_sparse() || is_exact_layer {
            return false;
        }
        if self.min_seq_len == usize::MAX || live_tokens < self.min_seq_len {
            return false;
        }
        if self.should_use_dense(layer_idx, step_idx, total_steps) {
            return false;
        }
        let eff_prefix = if protected_prefix > 0 {
            protected_prefix
        } else {
            self.protected_prefix
        };
        !Self::is_prefix_heavy(live_tokens, eff_prefix)
    }

    /// Resolve the effective [`AttentionBackend`] for one call on `arch`, enforcing all hardware
    /// and outlier-layer safety invariants (`Sm103` INT8 refusal, `is_exact_layer` / `outlier_layers`
    /// strictly routed to 16-bit lossless `exact_backend`, zero automatic 4-bit defaults).
    #[allow(clippy::too_many_arguments)]
    pub fn effective_backend(
        &self,
        arch: SmArch,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
        live_tokens: usize,
        protected_prefix: usize,
        is_exact_layer: bool,
    ) -> Result<AttentionBackend> {
        self.effective_backend_with_dense(
            arch,
            layer_idx,
            step_idx,
            total_steps,
            live_tokens,
            protected_prefix,
            is_exact_layer,
            false,
        )
    }

    #[inline]
    fn resolved_exact_backend(&self, arch: SmArch) -> AttentionBackend {
        if self.exact_backend.validate_for_arch(arch).is_ok() { self.exact_backend } else { AttentionBackend::Auto }
    }

    /// Resolve the effective [`AttentionBackend`] for one call on `arch` with separate
    /// `is_exact_layer` (16-bit exact lossless) and `is_dense_layer` (never sparse, allowed to
    /// use `dense_step_backend` such as `Int8Mma`) guards.
    #[allow(clippy::too_many_arguments)]
    pub fn effective_backend_with_dense(
        &self,
        arch: SmArch,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
        live_tokens: usize,
        protected_prefix: usize,
        is_exact_layer: bool,
        is_dense_layer: bool,
    ) -> Result<AttentionBackend> {
        self.backend.validate_for_arch(arch)?;
        let exact_backend = self.resolved_exact_backend(arch);

        // Exact layers (refiners, auto-detected outlier-key blocks 45/48/49, image block 0, H3
        // block 1 when dense attention is coarser than INT8) ALWAYS route to 16-bit lossless
        // `exact_backend` — never sparse, never 4-bit.
        if is_exact_layer || self.outlier_layers.contains(&layer_idx) {
            return Ok(exact_backend);
        }

        if self.backend.is_sparse() {
            if !is_dense_layer
                && self.is_sparse_call(
                    layer_idx,
                    step_idx,
                    total_steps,
                    live_tokens,
                    protected_prefix,
                    is_exact_layer,
                )
            {
                return Ok(self.backend);
            }
            // Dense warmup step, always-dense layer (`dense_layers` / `is_dense_layer`),
            // prefix-heavy clip, or sequence below Sol crossover: route to the hardware class's
            // 8-bit dense kernel (`dense_step_backend`) when valid on `arch`, otherwise lossless
            // `exact_backend` — strictly zero 4-bit defaults!
            if self.dense_step_backend.validate_for_arch(arch).is_ok() {
                return Ok(self.dense_step_backend);
            }
            return Ok(exact_backend);
        }

        // Non-sparse lossy dense backends: respect `min_seq_len` crossover (for automatic policies)
        // and `dense_first_steps` / `dense_last_steps`.
        if self.backend.is_lossy() {
            if !self.explicit_backend && live_tokens < self.min_seq_len {
                return Ok(exact_backend);
            }
            if step_idx < self.dense_first_steps
                || (self.dense_last_steps > 0
                    && total_steps > 0
                    && step_idx + self.dense_last_steps >= total_steps)
            {
                return Ok(exact_backend);
            }
        }

        Ok(self.backend)
    }
}

/// Runtime execution strategy for applying a [`LoraSet`] onto a linear weight matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoraExecutionMode {
    /// Keep base weights immutable and evaluate `base(x) + scale * (x @ A^T) @ B^T` at runtime.
    /// Always selected for quantized lanes (`int8.convrot`, `fp8.rowwise`, `nvfp4`, `svdq.nvfp4`)
    /// and rapid / short-step BF16/FP16 LoRA runs.
    LiveLowRank,
    /// Eagerly fold `W_baked = W_base + sum_k (alpha_k / r_k) * s_k * (B_k @ A_k)` (plus DoRA
    /// per-row magnitude rescaling when present) into BF16/FP16 weights for zero per-step LoRA
    /// overhead on long denoising runs or multi-run same-LoRA batches. Standard LoRAs can be
    /// reversed in-place via [`LoraSet::unbake_bf16_weight`] / [`LoraSet::unbake_f32_weight`]
    /// without reloading from disk.
    EagerBake,
}

/// Rounding mode for native CUDA quantized-lane LoRA/LoKr baking (`strassen_lora_bake.cu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum QuantBakeRounding {
    /// Deterministic round-to-nearest-even.
    Nearest,
    /// Deterministic error-feedback rounding (32-column runs for `fp8.rowwise`/`int8.convrot`,
    /// 16-element blocks for `nvfp4`) — preserves small sub-half-ULP LoRA updates deterministically.
    #[default]
    Feedback,
    /// Counter-based Philox stochastic rounding (deterministic per `(seed, element_index)`).
    Stochastic,
}

impl QuantBakeRounding {
    #[inline]
    pub const fn to_abi(self) -> i32 {
        match self {
            Self::Nearest => 0,
            Self::Feedback => 1,
            Self::Stochastic => 2,
        }
    }
}

/// Scale-grid update policy for native CUDA quantized-lane LoRA/LoKr baking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum QuantBakeGrid {
    /// Recompute exact per-row (`fp8.rowwise`/`int8.convrot`) or per-16-block (`nvfp4`) scales.
    #[default]
    Refit,
    /// Keep existing row scales (`fp8.rowwise`/`int8.convrot`) or grow `nvfp4` block scales only
    /// where baked values exceed `E2M1_OUTGROWN = 7/6` of the block's max.
    Keep,
}

impl QuantBakeGrid {
    #[inline]
    pub const fn to_abi(self) -> i32 {
        match self {
            Self::Refit => 0,
            Self::Keep => 1,
        }
    }
}

/// Sidecar kernel & clean-revert capability flags gating quantized-lane [`LoraExecutionMode::EagerBake`].
///
/// Quantized lanes (`Fp8Rowwise`, `Int8ConvRot`, `Nvfp4`) ONLY select `EagerBake` when BOTH:
/// 1. The loaded sidecar exports the lane's native CUDA C++20 bake kernel (`strassen_lora_bake_*`).
/// 2. `can_clean_revert` is `true` (e.g., copy-on-write baked GPU weight overlay or lossless
///    host-RAM/checkpoint base reload — NEVER mutating shared read-only `varena` base slabs in place).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct QuantBakeSupport {
    /// Sidecar exports `strassen_lora_bake_fp8_rowwise`.
    pub fp8_rowwise: bool,
    /// Sidecar exports `strassen_lora_bake_int8_convrot`.
    pub int8_convrot: bool,
    /// Sidecar exports `strassen_lora_bake_nvfp4`.
    pub nvfp4: bool,
    /// Weight storage guarantees lossless clean revert/reload on LoRA change without mutating
    /// shared read-only base weights.
    pub can_clean_revert: bool,
}

impl QuantBakeSupport {
    /// No quantized bake kernels available (forces [`LoraExecutionMode::LiveLowRank`] on all quantized lanes).
    pub const fn none() -> Self {
        Self {
            fp8_rowwise: false,
            int8_convrot: false,
            nvfp4: false,
            can_clean_revert: false,
        }
    }

    /// Construct explicit per-lane kernel and clean-revert support flags.
    pub const fn new(
        fp8_rowwise: bool,
        int8_convrot: bool,
        nvfp4: bool,
        can_clean_revert: bool,
    ) -> Self {
        Self {
            fp8_rowwise,
            int8_convrot,
            nvfp4,
            can_clean_revert,
        }
    }

    /// All three quantized-lane bake kernels exported with copy-on-write clean revert enabled.
    pub const fn all_copy_on_write() -> Self {
        Self::new(true, true, true, true)
    }

    /// Whether `lane` can safely execute via native quantized `EagerBake`.
    #[inline]
    pub const fn supports_lane(self, lane: QuantLane) -> bool {
        if !self.can_clean_revert {
            return false;
        }
        match lane {
            QuantLane::Fp8Rowwise => self.fp8_rowwise,
            QuantLane::Int8ConvRot => self.int8_convrot,
            QuantLane::Nvfp4 => self.nvfp4,
            _ => false,
        }
    }
}

/// Select the adaptive [`LoraExecutionMode`] for a layer's execution [`QuantLane`] and workload:
/// - Quantized bakeable lanes (`Fp8Rowwise`, `Int8ConvRot`, `Nvfp4`):
///   [`LoraExecutionMode::EagerBake`] when `quant_bake_support.supports_lane(quant_lane)` is `true`
///   (both sidecar bake kernel exported AND clean lossless revert/copy-on-write available) AND
///   (`has_dora || steps >= 4 || queued_same_lora_runs >= 2`); otherwise
///   [`LoraExecutionMode::LiveLowRank`].
/// - Other quantized lanes (`Fp8Tensorwise`, `SvdqNvfp4`, `W4A8ConvRot`): ALWAYS
///   [`LoraExecutionMode::LiveLowRank`].
/// - BF16/FP16 with DoRA (`has_dora == true`): ALWAYS [`LoraExecutionMode::EagerBake`] (required
///   mathematically for per-row weight-norm rescaling).
/// - BF16/FP16 standard LoRAs: [`LoraExecutionMode::EagerBake`] when `steps >= 20` or
///   `queued_same_lora_runs >= 2`; otherwise [`LoraExecutionMode::LiveLowRank`].
pub const fn choose_lora_execution_mode(
    quant_lane: QuantLane,
    has_dora: bool,
    steps: usize,
    queued_same_lora_runs: usize,
    quant_bake_support: QuantBakeSupport,
) -> LoraExecutionMode {
    match quant_lane {
        QuantLane::Fp8Rowwise | QuantLane::Int8ConvRot | QuantLane::Nvfp4 => {
            if quant_bake_support.supports_lane(quant_lane)
                && (has_dora || steps >= 4 || queued_same_lora_runs >= 2)
            {
                LoraExecutionMode::EagerBake
            } else {
                LoraExecutionMode::LiveLowRank
            }
        }
        QuantLane::Fp8Tensorwise | QuantLane::SvdqNvfp4 | QuantLane::W4A8ConvRot => {
            LoraExecutionMode::LiveLowRank
        }
        QuantLane::Bf16 | QuantLane::Fp16 => {
            if has_dora || steps >= 20 || queued_same_lora_runs >= 2 {
                LoraExecutionMode::EagerBake
            } else {
                LoraExecutionMode::LiveLowRank
            }
        }
    }
}

/// Default maximum consecutive in-place algebraic unbake cycles (`W -= s * B @ A`) permitted when
/// clean host-RAM base weights were evicted before forcing a selective clean NVMe reload of only
/// the touched tensors (`Owner decision 2026-12-12`).
///
/// Bounding consecutive BF16/FP16 unbakes prevents cumulative round-to-nearest-even ULP drift over
/// long-running worker lifetimes while keeping untouched layers resident.
pub const DEFAULT_MAX_IN_PLACE_UNBAKE_CYCLES: u32 = 8;

/// Strategy selected to revert eagerly baked BF16/FP16 LoRA weights back to the clean base model
/// (`Owner decision 2026-12-12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoraRevertStrategy {
    /// Clean immutable base weights are still resident in host RAM / OS page cache: selectively
    /// DMA-copy **only** the touched tensors back to VRAM (`0` drift on every revert).
    SelectiveHostRamDma,
    /// Host RAM base weights were evicted, adapters contain no DoRA rescaling, and the
    /// consecutive in-place unbake count is below the drift cap: reverse `W -= s * B @ A`
    /// in-place using deterministic round-to-nearest-even (RNE).
    InPlaceUnbake,
    /// Host RAM base weights were evicted AND either DoRA is present or the in-place unbake
    /// drift cap was reached: force a clean selective NVMe reload of **only** the touched
    /// tensors, resetting consecutive unbake drift to `0`.
    SelectiveNvmeReload,
    /// Quantized-lane copy-on-write baked overlay: original base weights in `varena` were never
    /// mutated in place, so reverting simply drops the private baked GPU overlay buffers (`0`
    /// drift, `0` PCIe/NVMe traffic, safe across `content_sha`-deduplicated VMM slabs).
    DropBakedOverlay,
}

/// Actionable revert plan returned by [`BakedLoraTracker::plan_revert`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoraRevertPlan {
    /// Chosen revert mechanism.
    pub strategy: LoraRevertStrategy,
    /// Sorted, deduplicated module keys to revert. For [`LoraRevertStrategy::InPlaceUnbake`],
    /// contains only the modules touched by the currently active baked LoRA set. For clean
    /// restores ([`LoraRevertStrategy::SelectiveHostRamDma`] and
    /// [`LoraRevertStrategy::SelectiveNvmeReload`]), also unions any previously in-place-unbaked
    /// `dirty_modules` so every drifted tensor is restored to exact base bits while untouched
    /// layers remain untouched.
    pub touched_modules: Vec<String>,
    /// Value that `consecutive_in_place_unbakes` will take once this plan is committed.
    pub cycles_after_revert: u32,
}

/// Cumulative revert telemetry tracked by [`BakedLoraTracker`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct BakedLoraStats {
    /// Reverts satisfied via zero-drift selective host-RAM DMA of touched tensors.
    pub host_ram_restores: u64,
    /// Reverts satisfied via bounded in-place algebraic unbake (`W -= s * B @ A`).
    pub in_place_unbakes: u64,
    /// Reverts that triggered a clean selective NVMe reload (DoRA or drift cap reached).
    pub nvme_clean_refreshes: u64,
    /// Reverts satisfied in O(1) by dropping a copy-on-write quantized baked weight overlay
    /// (zero base-weight mutation, zero PCIe/NVMe traffic).
    pub overlay_drops: u64,
}

/// Tracks active eagerly baked BF16/FP16 LoRA state and enforces the zero-drift / bounded-unbake
/// revert policy (`Owner decision 2026-12-12`):
///
/// 1. When clean base weights remain in host RAM / OS page cache (`host_base_resident == true`),
///    always choose [`LoraRevertStrategy::SelectiveHostRamDma`] on only the touched tensors
///    (`0` ULP drift on every revert, resetting any prior in-place unbake counter to `0`).
/// 2. When host RAM was evicted (`host_base_resident == false`), allow up to
///    `max_in_place_unbake_cycles` (default [`DEFAULT_MAX_IN_PLACE_UNBAKE_CYCLES`] = `8`)
///    consecutive [`LoraRevertStrategy::InPlaceUnbake`] reverts for standard (non-DoRA) LoRAs.
/// 3. Once the drift cap is reached — or whenever DoRA magnitude rescaling is present — force
///    [`LoraRevertStrategy::SelectiveNvmeReload`] on only the touched tensors and reset the
///    drift counter to `0`.
#[derive(Debug, Clone)]
pub struct BakedLoraTracker {
    active_baked: Option<Arc<LoraSet>>,
    touched_modules: BTreeSet<String>,
    /// Modules that have undergone at least one [`LoraRevertStrategy::InPlaceUnbake`] since the
    /// last clean host-RAM or NVMe refresh. Included in the next clean restore (`SelectiveHostRamDma`
    /// or `SelectiveNvmeReload`) so switching across distinct LoRAs never leaves drifted modules
    /// unrefreshed when the cycle counter resets.
    dirty_modules: BTreeSet<String>,
    consecutive_in_place_unbakes: u32,
    max_in_place_unbake_cycles: u32,
    stats: BakedLoraStats,
}

impl Default for BakedLoraTracker {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_IN_PLACE_UNBAKE_CYCLES)
    }
}

impl BakedLoraTracker {
    /// Construct a new tracker with an explicit cap on consecutive in-place unbake cycles when
    /// host-RAM base weights are evicted. Pass `0` to forbid in-place unbake entirely.
    pub const fn new(max_in_place_unbake_cycles: u32) -> Self {
        Self {
            active_baked: None,
            touched_modules: BTreeSet::new(),
            dirty_modules: BTreeSet::new(),
            consecutive_in_place_unbakes: 0,
            max_in_place_unbake_cycles,
            stats: BakedLoraStats {
                host_ram_restores: 0,
                in_place_unbakes: 0,
                nvme_clean_refreshes: 0,
                overlay_drops: 0,
            },
        }
    }

    /// Configured cap on consecutive in-place unbake cycles before a clean selective NVMe reload.
    #[inline]
    pub const fn max_in_place_unbake_cycles(&self) -> u32 {
        self.max_in_place_unbake_cycles
    }

    /// Number of consecutive in-place unbake cycles accumulated since the last clean base refresh.
    #[inline]
    pub const fn consecutive_in_place_unbakes(&self) -> u32 {
        self.consecutive_in_place_unbakes
    }

    /// Currently active eagerly baked [`LoraSet`], if any.
    #[inline]
    pub fn active_baked(&self) -> Option<&Arc<LoraSet>> {
        self.active_baked.as_ref()
    }

    /// Sorted, deduplicated module keys touched by the active baked LoRA set.
    pub fn touched_modules(&self) -> Vec<String> {
        self.touched_modules.iter().cloned().collect()
    }

    /// Cumulative revert telemetry.
    #[inline]
    pub const fn stats(&self) -> BakedLoraStats {
        self.stats
    }

    /// Record that `loras` has been eagerly baked into the runner's base weights.
    ///
    /// Computes and returns the exact sorted subset of touched module keys:
    /// - Rejects any adapter with non-finite `strength` (`NaN`, `±inf`).
    /// - When `available_modules` is non-empty, matches each candidate module via
    ///   `!loras.deltas_for(m).is_empty()` (preserving Kohya underscore-key lookup) so only
    ///   weights actually present in this component are tracked.
    /// - When `available_modules` is empty, tracks all active target modules in `loras`.
    /// - If no modules are touched (e.g., empty set or all strengths are `±0.0`), returns an empty
    ///   `Vec` without marking any baked state active.
    ///
    /// Returns an error if another baked `LoraSet` is still active (callers must revert before
    /// baking a new adapter stack to prevent losing track of the original touched tensor set).
    pub fn record_bake(
        &mut self,
        loras: Arc<LoraSet>,
        available_modules: &[&str],
    ) -> Result<Vec<String>> {
        if self.active_baked.is_some() {
            return Err(Error::Config(
                "cannot record a new baked LoRA before reverting the currently active baked LoRA"
                    .into(),
            ));
        }
        if let Some(bad) = loras.adapters().iter().find(|a| !a.strength.is_finite()) {
            return Err(Error::Weights(format!(
                "LoRA adapter {:?} has non-finite strength {}",
                bad.name, bad.strength
            )));
        }
        let filtered: BTreeSet<String> = if available_modules.is_empty() {
            loras.touched_modules().into_iter().collect()
        } else {
            available_modules
                .iter()
                .filter(|&&m| !loras.deltas_for(m).is_empty())
                .map(|&m| m.to_owned())
                .collect()
        };
        if filtered.is_empty() {
            return Ok(Vec::new());
        }
        let out: Vec<String> = filtered.iter().cloned().collect();
        self.active_baked = Some(loras);
        self.touched_modules = filtered;
        Ok(out)
    }

    /// Compute the revert plan for the currently active baked LoRA set, or `None` if no baked
    /// LoRA is active.
    pub fn plan_revert(&self, host_base_resident: bool) -> Option<LoraRevertPlan> {
        let active = self.active_baked.as_ref()?;
        let (strategy, cycles_after_revert, touched_modules) = if host_base_resident {
            let union: BTreeSet<&String> = self
                .touched_modules
                .iter()
                .chain(self.dirty_modules.iter())
                .collect();
            (
                LoraRevertStrategy::SelectiveHostRamDma,
                0,
                union.into_iter().cloned().collect(),
            )
        } else if active.has_dora()
            || self.consecutive_in_place_unbakes >= self.max_in_place_unbake_cycles
        {
            let union: BTreeSet<&String> = self
                .touched_modules
                .iter()
                .chain(self.dirty_modules.iter())
                .collect();
            (
                LoraRevertStrategy::SelectiveNvmeReload,
                0,
                union.into_iter().cloned().collect(),
            )
        } else {
            (
                LoraRevertStrategy::InPlaceUnbake,
                self.consecutive_in_place_unbakes.saturating_add(1),
                self.touched_modules(),
            )
        };
        Some(LoraRevertPlan {
            strategy,
            touched_modules,
            cycles_after_revert,
        })
    }

    /// Compute the revert plan for eagerly baked quantized-lane weights (`Fp8Rowwise`,
    /// `Int8ConvRot`, `Nvfp4`), or `None` if no baked LoRA is active.
    ///
    /// Unlike BF16/FP16, quantized weights MUST NEVER use algebraic [`LoraRevertStrategy::InPlaceUnbake`]
    /// because re-quantizing after subtracting a delta compounds quantization noise across LoRA
    /// switches. Instead, copy-on-write baked overlays revert losslessly via
    /// [`LoraRevertStrategy::DropBakedOverlay`], falling back to clean host-RAM DMA or selective
    /// NVMe reload when a private mutable buffer was baked in place.
    pub fn plan_quantized_revert(
        &self,
        has_copy_on_write_overlay: bool,
        host_base_resident: bool,
    ) -> Option<LoraRevertPlan> {
        let _active = self.active_baked.as_ref()?;
        let (strategy, touched_modules) = if has_copy_on_write_overlay {
            (LoraRevertStrategy::DropBakedOverlay, self.touched_modules())
        } else if host_base_resident {
            let union: BTreeSet<&String> = self
                .touched_modules
                .iter()
                .chain(self.dirty_modules.iter())
                .collect();
            (
                LoraRevertStrategy::SelectiveHostRamDma,
                union.into_iter().cloned().collect(),
            )
        } else {
            let union: BTreeSet<&String> = self
                .touched_modules
                .iter()
                .chain(self.dirty_modules.iter())
                .collect();
            (
                LoraRevertStrategy::SelectiveNvmeReload,
                union.into_iter().cloned().collect(),
            )
        };
        Some(LoraRevertPlan {
            strategy,
            touched_modules,
            cycles_after_revert: 0,
        })
    }

    /// Commit completion of a revert using `strategy`, clearing active baked state and updating
    /// the consecutive in-place unbake counter, dirty-module set, and telemetry.
    ///
    /// No-ops safely if no baked LoRA is currently active (preventing double-commit stat/drift
    /// corruption).
    pub fn commit_revert(&mut self, strategy: LoraRevertStrategy) {
        if self.active_baked.take().is_none() {
            return;
        }
        let just_reverted = std::mem::take(&mut self.touched_modules);
        match strategy {
            LoraRevertStrategy::SelectiveHostRamDma => {
                self.dirty_modules.clear();
                self.consecutive_in_place_unbakes = 0;
                self.stats.host_ram_restores += 1;
            }
            LoraRevertStrategy::InPlaceUnbake => {
                self.dirty_modules.extend(just_reverted);
                self.consecutive_in_place_unbakes =
                    self.consecutive_in_place_unbakes.saturating_add(1);
                self.stats.in_place_unbakes += 1;
            }
            LoraRevertStrategy::SelectiveNvmeReload => {
                self.dirty_modules.clear();
                self.consecutive_in_place_unbakes = 0;
                self.stats.nvme_clean_refreshes += 1;
            }
            LoraRevertStrategy::DropBakedOverlay => {
                self.stats.overlay_drops += 1;
            }
        }
    }

    /// Reset drift tracking when the runner performs an out-of-band full clean base reload from
    /// host RAM or TensorFS (e.g., after `Map(Level::Ram)` restore or runner recreation).
    pub fn record_clean_base_refresh(&mut self) {
        self.active_baked = None;
        self.touched_modules.clear();
        self.dirty_modules.clear();
        self.consecutive_in_place_unbakes = 0;
    }
}

/// Recognized LoRA / adapter checkpoint format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoraFormat {
    StandardLora,
    DiffusersLora,
    LycorisLoha,
    LycorisLokr,
    Dora,
    MiniMaxPlate,
}

/// Logical tensor role inside an adapter checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoraTensorRole {
    /// Down-projection matrix `A` of shape `[rank, in_features]`.
    Down,
    /// Up-projection matrix `B` of shape `[out_features, rank]`.
    Up,
    /// Optional scalar `alpha` value (defaults to `rank` when omitted).
    Alpha,
    /// Optional DoRA per-output-row magnitude vector `m` of shape `[out_features]`.
    DoraMagnitude,
    /// LyCORIS LoHa factors.
    HadaW1A,
    HadaW1B,
    HadaW2A,
    HadaW2B,
    /// LyCORIS LoKr factors.
    LokrW1,
    LokrW2,
    LokrW1A,
    LokrW1B,
    LokrW2A,
    LokrW2B,
    LokrT2,
    LokrRows,
}

/// Normalized result of parsing one raw adapter tensor key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedLoraKey {
    /// Canonical target module path (without `.weight`, model wrapper prefixes stripped).
    pub target_module: String,
    pub role: LoraTensorRole,
    pub format: LoraFormat,
    /// Optional PEFT named adapter slot (e.g. `"default"` in `lora_A.default.weight`).
    pub adapter_slot: Option<String>,
}

/// Strip standard model wrapper prefixes (`base_model.model.`, `transformer.`, `diffusion_model.`,
/// `unet.`, `model.`, `plate.`, `minimax_plate.`, `h3_plate.`, `plates.minimax_h3.`, `orb360.`)
/// and optional `.weight` suffix to produce a canonical target module path.
pub fn canonicalize_module_key(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(stripped) = s.strip_suffix(".weight") {
        s = stripped;
    }
    loop {
        let next = if let Some(r) = s.strip_prefix("base_model.model.") {
            r
        } else if let Some(r) = s.strip_prefix("plates.minimax_h3.") {
            r
        } else if let Some(r) = s.strip_prefix("plates.minimax-h3.") {
            r
        } else if let Some(r) = s.strip_prefix("minimax_plate.") {
            r
        } else if let Some(r) = s.strip_prefix("h3_plate.") {
            r
        } else if let Some(r) = s.strip_prefix("plate.") {
            r
        } else if let Some(r) = s.strip_prefix("orb360.") {
            r
        } else if let Some(r) = s.strip_prefix("diffusion_model.") {
            r
        } else if let Some(r) = s.strip_prefix("transformer.") {
            r
        } else if let Some(r) = s.strip_prefix("text_conditioner.") {
            r
        } else if let Some(r) = s.strip_prefix("unet.") {
            r
        } else if let Some(r) = s.strip_prefix("model.") {
            r
        } else {
            break;
        };
        s = next;
    }
    s.to_owned()
}

/// Parse a raw safetensors / cozytensors LoRA key from PEFT, Diffusers, Kohya, LyCORIS,
/// DoRA, MiniMax-H3 plates, or Orbit `orb360` into a canonical [`ParsedLoraKey`].
pub fn parse_lora_key(raw_key: &str) -> Option<ParsedLoraKey> {
    let key = raw_key.trim();
    if key.is_empty() {
        return None;
    }

    let is_minimax_plate = key.starts_with("plate.")
        || key.starts_with("minimax_plate.")
        || key.starts_with("h3_plate.")
        || key.starts_with("plates.minimax_h3.")
        || key.starts_with("plates.minimax-h3.");
    let is_diffusers = key.starts_with("transformer.") || key.starts_with("unet.");

    // Identify the role marker & extract (prefix_before_role, role, slot, detected_format).
    let (raw_prefix, role, adapter_slot, base_format) = parse_role_suffix(key)?;

    // Handle Kohya prefix markers (`lora_unet_`, `lora_transformer_`, `lora_te_`, `lora_te1_`, `lora_te2_`).
    let (kohya_stripped, was_kohya) = strip_kohya_prefix(raw_prefix);

    let target_module = canonicalize_module_key(kohya_stripped);
    if target_module.is_empty() {
        return None;
    }

    let format = if is_minimax_plate {
        LoraFormat::MiniMaxPlate
    } else if matches!(
        base_format,
        LoraFormat::Dora | LoraFormat::LycorisLoha | LoraFormat::LycorisLokr
    ) {
        base_format
    } else if is_diffusers && !was_kohya {
        LoraFormat::DiffusersLora
    } else {
        base_format
    };

    Some(ParsedLoraKey {
        target_module,
        role,
        format,
        adapter_slot,
    })
}

fn strip_kohya_prefix(prefix: &str) -> (&str, bool) {
    for marker in [
        "lora_transformer_",
        "lora_unet_",
        "lora_te1_",
        "lora_te2_",
        "lora_te_",
    ] {
        if let Some(rest) = prefix.strip_prefix(marker) {
            return (rest, true);
        }
    }
    (prefix, false)
}

fn parse_role_suffix(key: &str) -> Option<(&str, LoraTensorRole, Option<String>, LoraFormat)> {
    // 1. Named-slot PEFT / Diffusers forms:
    //    `<prefix>.lora_A.<slot>.weight`, `<prefix>.lora_B.<slot>.weight`,
    //    `<prefix>.lora_magnitude_vector.<slot>.weight`, `<prefix>.lora_magnitude_vector.<slot>`
    for (marker, role, fmt) in [
        (".lora_A.", LoraTensorRole::Down, LoraFormat::StandardLora),
        (".lora_B.", LoraTensorRole::Up, LoraFormat::StandardLora),
        (
            ".lora_down.",
            LoraTensorRole::Down,
            LoraFormat::StandardLora,
        ),
        (".lora_up.", LoraTensorRole::Up, LoraFormat::StandardLora),
        (
            ".lora_magnitude_vector.",
            LoraTensorRole::DoraMagnitude,
            LoraFormat::Dora,
        ),
    ] {
        if let Some((prefix, rest)) = key.rsplit_once(marker) {
            if rest == "weight" {
                return Some((prefix, role, None, fmt));
            }
            if let Some(slot) = rest.strip_suffix(".weight")
                && !slot.is_empty()
                && !slot.contains('.')
            {
                return Some((prefix, role, Some(slot.to_owned()), fmt));
            }
            if !rest.is_empty() && !rest.contains('.') && role == LoraTensorRole::DoraMagnitude {
                return Some((prefix, role, Some(rest.to_owned()), fmt));
            }
        }
    }

    // 2. Direct terminal markers without `.weight` (bare lora_A/B/down/up as in
    //    `chinoll/Moss-Image-Edit`, alpha, dora_scale, lora_magnitude_vector)
    for (suffix, role, fmt) in [
        (".lora_A", LoraTensorRole::Down, LoraFormat::StandardLora),
        (".lora_B", LoraTensorRole::Up, LoraFormat::StandardLora),
        (".lora_down", LoraTensorRole::Down, LoraFormat::StandardLora),
        (".lora_up", LoraTensorRole::Up, LoraFormat::StandardLora),
        (
            ".lora_alpha",
            LoraTensorRole::Alpha,
            LoraFormat::StandardLora,
        ),
        (".alpha", LoraTensorRole::Alpha, LoraFormat::StandardLora),
        (
            ".lora_magnitude_vector",
            LoraTensorRole::DoraMagnitude,
            LoraFormat::Dora,
        ),
        (
            ".dora_scale",
            LoraTensorRole::DoraMagnitude,
            LoraFormat::Dora,
        ),
        (
            ".hada_w1_a",
            LoraTensorRole::HadaW1A,
            LoraFormat::LycorisLoha,
        ),
        (
            ".hada_w1_b",
            LoraTensorRole::HadaW1B,
            LoraFormat::LycorisLoha,
        ),
        (
            ".hada_w2_a",
            LoraTensorRole::HadaW2A,
            LoraFormat::LycorisLoha,
        ),
        (
            ".hada_w2_b",
            LoraTensorRole::HadaW2B,
            LoraFormat::LycorisLoha,
        ),
        (".lokr_w1_a.weight", LoraTensorRole::LokrW1A, LoraFormat::LycorisLokr),
        (".lokr_w1_b.weight", LoraTensorRole::LokrW1B, LoraFormat::LycorisLokr),
        (".lokr_w2_a.weight", LoraTensorRole::LokrW2A, LoraFormat::LycorisLokr),
        (".lokr_w2_b.weight", LoraTensorRole::LokrW2B, LoraFormat::LycorisLokr),
        (".lokr_w1.weight", LoraTensorRole::LokrW1, LoraFormat::LycorisLokr),
        (".lokr_w2.weight", LoraTensorRole::LokrW2, LoraFormat::LycorisLokr),
        (".lokr_t2.weight", LoraTensorRole::LokrT2, LoraFormat::LycorisLokr),
        (".lokr_w1_a", LoraTensorRole::LokrW1A, LoraFormat::LycorisLokr),
        (".lokr_w1_b", LoraTensorRole::LokrW1B, LoraFormat::LycorisLokr),
        (".lokr_w2_a", LoraTensorRole::LokrW2A, LoraFormat::LycorisLokr),
        (".lokr_w2_b", LoraTensorRole::LokrW2B, LoraFormat::LycorisLokr),
        (".lokr_w1", LoraTensorRole::LokrW1, LoraFormat::LycorisLokr),
        (".lokr_w2", LoraTensorRole::LokrW2, LoraFormat::LycorisLokr),
        (".lokr_t2", LoraTensorRole::LokrT2, LoraFormat::LycorisLokr),
        (".lokr_rows", LoraTensorRole::LokrRows, LoraFormat::LycorisLokr),
    ] {
        if let Some(prefix) = key.strip_suffix(suffix) {
            return Some((prefix, role, None, fmt));
        }
    }

    // 3. Diffusers alternate `.lora.down.weight` / `.lora.up.weight`
    for (suffix, role) in [
        (".lora.down.weight", LoraTensorRole::Down),
        (".lora.up.weight", LoraTensorRole::Up),
    ] {
        if let Some(prefix) = key.strip_suffix(suffix) {
            return Some((prefix, role, None, LoraFormat::DiffusersLora));
        }
    }

    None
}

/// One parsed low-rank layer delta (`B @ A` with optional DoRA per-row magnitude).
#[derive(Debug, Clone, PartialEq)]
pub struct LoraLayerDelta {
    /// Canonical target module path (e.g. `"transformer_blocks.0.attn.to_q"`).
    pub target_module: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
    /// Down-projection matrix `A` in row-major `[rank, in_features]` (`f32`).
    pub down: Vec<f32>,
    /// Up-projection matrix `B` in row-major `[out_features, rank]` (`f32`).
    pub up: Vec<f32>,
    /// Optional DoRA magnitude vector `m` of length `out_features` (`f32`).
    pub dora_magnitude: Option<Vec<f32>>,
    pub format: LoraFormat,
}

impl LoraLayerDelta {
    /// Construct and validate a low-rank layer delta.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        target_module: impl Into<String>,
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f32,
        down: Vec<f32>,
        up: Vec<f32>,
        dora_magnitude: Option<Vec<f32>>,
        format: LoraFormat,
    ) -> Result<Self> {
        if rank == 0 || in_features == 0 || out_features == 0 {
            return Err(Error::Weights(format!(
                "invalid LoRA dimensions rank={rank}, in={in_features}, out={out_features}"
            )));
        }
        if !alpha.is_finite() {
            return Err(Error::Weights(format!(
                "invalid non-finite LoRA alpha {alpha}"
            )));
        }
        let target_module = canonicalize_module_key(&target_module.into());
        let expected_down = rank.checked_mul(in_features).ok_or_else(|| {
            Error::Weights(format!(
                "LoRA layer {target_module:?}: rank({rank}) * in({in_features}) overflows usize"
            ))
        })?;
        if down.len() != expected_down {
            return Err(Error::Weights(format!(
                "LoRA layer {target_module:?}: down length {} != rank({rank}) * in({in_features})",
                down.len()
            )));
        }
        let expected_up = out_features.checked_mul(rank).ok_or_else(|| {
            Error::Weights(format!(
                "LoRA layer {target_module:?}: out({out_features}) * rank({rank}) overflows usize"
            ))
        })?;
        if up.len() != expected_up {
            return Err(Error::Weights(format!(
                "LoRA layer {target_module:?}: up length {} != out({out_features}) * rank({rank})",
                up.len()
            )));
        }
        if let Some(ref mag) = dora_magnitude
            && mag.len() != out_features
        {
            return Err(Error::Weights(format!(
                "LoRA layer {target_module:?}: DoRA magnitude length {} != out({out_features})",
                mag.len()
            )));
        }
        Ok(Self {
            target_module,
            in_features,
            out_features,
            rank,
            alpha,
            down,
            up,
            dora_magnitude,
            format,
        })
    }
}

/// Borrowed runtime low-rank delta descriptor returned by [`LoraSet::deltas_for`] for
/// hot-swapped execution inside `nn::Linear` without mutating base weights.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct LoraDelta<'a> {
    pub adapter_name: &'a str,
    pub target_module: &'a str,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    /// Intrinsic LoRA scale `alpha / rank` (used inside DoRA direction `V = W + lora_scale * B @ A`).
    pub lora_scale: f32,
    /// Runtime adapter strength multiplier.
    pub strength: f32,
    /// Precomputed `(alpha / rank) * adapter_strength` for standard LoRA baking/deltas.
    pub effective_scale: f32,
    /// Row-major `A` (`[rank, in_features]`).
    pub down: &'a [f32],
    /// Row-major `B` (`[out_features, rank]`).
    pub up: &'a [f32],
    /// Optional DoRA row magnitude vector (`[out_features]`).
    pub dora_magnitude: Option<&'a [f32]>,
    pub format: LoraFormat,
}

/// One loaded LoRA / DoRA / MiniMax-H3 plate adapter with its runtime strength multiplier.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub name: String,
    pub format: LoraFormat,
    pub strength: f32,
    layers: BTreeMap<String, LoraLayerDelta>,
    /// Secondary lookup mapping underscore-flattened keys (e.g. Kohya `down_blocks_0_to_q`)
    /// to their stored key in `layers`.
    underscore_index: HashMap<String, String>,
}

impl LoraAdapter {
    /// Construct a `LoraAdapter` from validated [`LoraLayerDelta`] entries.
    pub fn from_layers(
        name: impl Into<String>,
        format: LoraFormat,
        strength: f32,
        layer_list: Vec<LoraLayerDelta>,
    ) -> Self {
        let mut layers = BTreeMap::new();
        let mut underscore_index = HashMap::new();
        for layer in layer_list {
            let flat = layer.target_module.replace('.', "_");
            underscore_index.insert(flat, layer.target_module.clone());
            layers.insert(layer.target_module.clone(), layer);
        }
        Self {
            name: name.into(),
            format,
            strength,
            layers,
            underscore_index,
        }
    }

    /// Number of target modules affected by this adapter.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Iterate over all target module keys in this adapter.
    pub fn target_modules(&self) -> impl Iterator<Item = &str> {
        self.layers.keys().map(String::as_str)
    }

    /// Look up the layer delta for `module_key` (canonicalized, with Kohya dot-to-underscore
    /// fallback matching).
    pub fn get(&self, module_key: &str) -> Option<&LoraLayerDelta> {
        let canon = canonicalize_module_key(module_key);
        if let Some(layer) = self.layers.get(&canon) {
            return Some(layer);
        }
        let flat = canon.replace('.', "_");
        let mapped = self.underscore_index.get(&flat)?;
        self.layers.get(mapped)
    }

    /// Parse a `.safetensors` buffer (BF16 / F16 / F32 tensors) into a validated [`LoraAdapter`].
    ///
    /// Pure safe Rust backed by [`SafetensorsArchive`] with strict anti-DoS header-size,
    /// non-overlap, and byte-range bounds checking.
    pub fn from_safetensors_bytes(
        name: impl Into<String>,
        bytes: &[u8],
        strength: f32,
    ) -> Result<Self> {
        let name = name.into();
        if !strength.is_finite() {
            return Err(Error::Weights(format!(
                "safetensors adapter {name:?} has non-finite strength {strength}"
            )));
        }
        let archive = SafetensorsArchive::from_bytes(bytes)?;

        struct PartialLayer {
            down: Option<(Vec<usize>, Vec<f32>)>,
            up: Option<(Vec<usize>, Vec<f32>)>,
            alpha: Option<f32>,
            dora: Option<Vec<f32>>,
            format: LoraFormat,
            adapter_slot: Option<Option<String>>,
        }

        let mut partials: BTreeMap<String, PartialLayer> = BTreeMap::new();
        let mut overall_format = LoraFormat::StandardLora;

        for view in archive.iter() {
            let raw_key = view.name;
            let Some(parsed) = parse_lora_key(raw_key) else {
                continue;
            };
            if !matches!(view.dtype, DType::F32 | DType::Bf16 | DType::Fp16) {
                return Err(Error::Weights(format!(
                    "tensor {raw_key:?}: unsupported safetensors LoRA dtype {} (expected F32, BF16, or F16)",
                    view.dtype
                )));
            }
            let shape = view.shape.to_vec();
            let values = view.to_f32_vec()?;

            let entry = partials
                .entry(parsed.target_module.clone())
                .or_insert_with(|| PartialLayer {
                    down: None,
                    up: None,
                    alpha: None,
                    dora: None,
                    format: parsed.format,
                    adapter_slot: None,
                });
            if parsed.role != LoraTensorRole::Alpha {
                match &entry.adapter_slot {
                    None => entry.adapter_slot = Some(parsed.adapter_slot.clone()),
                    Some(prev) if prev != &parsed.adapter_slot => {
                        return Err(Error::Weights(format!(
                            "adapter {name:?} layer {:?} has conflicting adapter slots {prev:?} vs {:?} (tensor {raw_key:?})",
                            parsed.target_module, parsed.adapter_slot
                        )));
                    }
                    Some(_) => {}
                }
            }
            if parsed.format == LoraFormat::MiniMaxPlate
                || (parsed.format == LoraFormat::Dora && entry.format != LoraFormat::MiniMaxPlate)
            {
                entry.format = parsed.format;
            }
            if overall_format == LoraFormat::StandardLora {
                overall_format = parsed.format;
            } else if parsed.format == LoraFormat::MiniMaxPlate {
                overall_format = LoraFormat::MiniMaxPlate;
            } else if parsed.format == LoraFormat::Dora
                && overall_format != LoraFormat::MiniMaxPlate
            {
                overall_format = LoraFormat::Dora;
            }

            let dup_err = |role: &str| {
                Error::Weights(format!(
                    "adapter {name:?} layer {:?} has duplicate {role} tensor ({raw_key:?})",
                    parsed.target_module
                ))
            };
            match parsed.role {
                LoraTensorRole::Down => {
                    if entry.down.replace((shape, values)).is_some() {
                        return Err(dup_err("down"));
                    }
                }
                LoraTensorRole::Up => {
                    if entry.up.replace((shape, values)).is_some() {
                        return Err(dup_err("up"));
                    }
                }
                LoraTensorRole::Alpha => {
                    if values.len() != 1 {
                        return Err(Error::Weights(format!(
                            "adapter {name:?} tensor {raw_key:?}: expected scalar alpha (1 element), got {}",
                            values.len()
                        )));
                    }
                    let a = values[0];
                    if !a.is_finite() {
                        return Err(Error::Weights(format!(
                            "adapter {name:?} tensor {raw_key:?}: non-finite alpha {a}"
                        )));
                    }
                    if entry.alpha.replace(a).is_some() {
                        return Err(dup_err("alpha"));
                    }
                }
                LoraTensorRole::DoraMagnitude => {
                    if entry.dora.replace(values).is_some() {
                        return Err(dup_err("DoRA magnitude"));
                    }
                }
                LoraTensorRole::HadaW1A
                | LoraTensorRole::HadaW1B
                | LoraTensorRole::HadaW2A
                | LoraTensorRole::HadaW2B
                | LoraTensorRole::LokrW1
                | LoraTensorRole::LokrW2
                | LoraTensorRole::LokrW1A
                | LoraTensorRole::LokrW1B
                | LoraTensorRole::LokrW2A
                | LoraTensorRole::LokrW2B
                | LoraTensorRole::LokrT2
                | LoraTensorRole::LokrRows => {
                    return Err(Error::Unsupported(format!(
                        "adapter {name:?} tensor {raw_key:?}: {:?} baking is not supported by LoraAdapter; use LokrSpec for LyCORIS LoKr adapters",
                        parsed.format
                    )));
                }
            }
        }

        let mut assembled = Vec::with_capacity(partials.len());
        for (target, p) in partials {
            let (down_shape, down) = p.down.ok_or_else(|| {
                Error::Weights(format!(
                    "adapter {name:?} layer {target:?} missing lora_A / lora_down tensor"
                ))
            })?;
            let (up_shape, up) = p.up.ok_or_else(|| {
                Error::Weights(format!(
                    "adapter {name:?} layer {target:?} missing lora_B / lora_up tensor"
                ))
            })?;
            if down_shape.len() != 2 || up_shape.len() != 2 {
                return Err(Error::Weights(format!(
                    "adapter {name:?} layer {target:?}: expected 2D LoRA weights, got down={down_shape:?} up={up_shape:?}"
                )));
            }
            let (rank_a, in_features) = (down_shape[0], down_shape[1]);
            let (out_features, rank_b) = (up_shape[0], up_shape[1]);
            if rank_a != rank_b {
                return Err(Error::Weights(format!(
                    "adapter {name:?} layer {target:?}: rank mismatch down={rank_a} vs up={rank_b}"
                )));
            }
            let alpha = p.alpha.unwrap_or(rank_a as f32);
            assembled.push(LoraLayerDelta::new(
                target,
                in_features,
                out_features,
                rank_a,
                alpha,
                down,
                up,
                p.dora,
                p.format,
            )?);
        }

        Ok(Self::from_layers(name, overall_format, strength, assembled))
    }
}

/// Deterministic 256-bit content digest of an ordered active [`LoraSet`] epoch (`cr-430`).
/// [`Self::ZERO`] is reserved strictly for an empty or all-zero-strength LoRA set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LoraEpochDigest(pub [u64; 4]);

impl LoraEpochDigest {
    pub const ZERO: Self = Self([0; 4]);

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self([v, 0, 0, 0])
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0 && self.0[2] == 0 && self.0[3] == 0
    }
}

impl std::fmt::Display for LoraEpochDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}{:016x}{:016x}{:016x}", self.0[0], self.0[1], self.0[2], self.0[3])
    }
}

/// Ordered collection of active [`LoraAdapter`]s attached to a [`crate::v1::ctx::StepCtx`].
///
/// Supports both:
/// - **Eager rank-merge baking** (`bake_bf16_weight`, `bake_fp16_weight`, `bake_f32_weight`)
///   producing zero-overhead merged weights (including DoRA magnitude rescaling).
/// - **Runtime low-rank deltas** (`deltas_for`) for instant LoRA hot-swapping across requests.
#[derive(Debug, Clone, Default)]
pub struct LoraSet {
    adapters: Vec<LoraAdapter>,
    /// Canonical module keys whose matching deltas in this `LoraSet` have already been eagerly
    /// baked into the active weights (BF16/FP16 or quantized copy-on-write overlay).
    baked_modules: BTreeSet<String>,
    /// Secondary underscore-flattened index for Kohya key lookup on `baked_modules`.
    baked_underscore_modules: BTreeSet<String>,
    /// [`Self::epoch_digest`], which reads every factor byte. Weight streaming asks for it once
    /// per weight, so it is kept until `adapters` changes.
    epoch_digest: OnceLock<LoraEpochDigest>,
}

impl LoraSet {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn empty_arc() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn push(&mut self, adapter: LoraAdapter) {
        self.adapters.push(adapter);
        self.epoch_digest = OnceLock::new();
    }

    pub fn with_adapter(mut self, adapter: LoraAdapter) -> Self {
        self.push(adapter);
        self
    }

    /// Mark `module_key` as already eagerly baked so runtime `nn::Linear::has_active_loras`
    /// returns `false` and fused prequantized / EVT GEMM paths stay 100% eligible.
    pub fn mark_baked(&mut self, module_key: &str) {
        let canon = canonicalize_module_key(module_key);
        let flat = canon.replace('.', "_");
        self.baked_modules.insert(canon);
        self.baked_underscore_modules.insert(flat);
    }

    /// Return a clone/builder with the given module keys marked as already eagerly baked.
    pub fn with_baked_modules<'a>(
        mut self,
        keys: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        for key in keys {
            self.mark_baked(key);
        }
        self
    }

    /// Mark every touched module in this `LoraSet` as already eagerly baked.
    pub fn with_all_baked(mut self) -> Self {
        let keys = self.touched_modules();
        for key in keys {
            self.mark_baked(&key);
        }
        self
    }

    /// Clear all baked-module markers (e.g. after reverting baked weights back to clean base).
    pub fn clear_baked_modules(&mut self) {
        self.baked_modules.clear();
        self.baked_underscore_modules.clear();
    }

    /// Returns `true` if `module_key` (canonicalized, with Kohya underscore matching) has already
    /// been eagerly baked for this `LoraSet`.
    pub fn is_baked(&self, module_key: &str) -> bool {
        if self.baked_modules.is_empty() {
            return false;
        }
        let canon = canonicalize_module_key(module_key);
        if self.baked_modules.contains(&canon) {
            return true;
        }
        let flat = canon.replace('.', "_");
        self.baked_underscore_modules.contains(&flat)
    }

    /// Returns `true` if `module_key` has at least one active (non-zero strength) delta that has
    /// NOT yet been eagerly baked into the weight.
    pub fn has_unbaked_deltas_for(&self, module_key: &str) -> bool {
        !self.is_baked(module_key) && !self.deltas_for(module_key).is_empty()
    }

    /// Return active low-rank deltas for `module_key` that have NOT yet been eagerly baked.
    pub fn unbaked_deltas_for<'a>(&'a self, module_key: &str) -> Vec<LoraDelta<'a>> {
        if self.is_baked(module_key) {
            return Vec::new();
        }
        self.deltas_for(module_key)
    }

    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn adapters(&self) -> &[LoraAdapter] {
        &self.adapters
    }

    /// Deterministic FNV-1a fingerprint of the active runtime adapter set (adapter count, names,
    /// strengths, and layer counts) for [`StepGraph`](crate::graph::StepGraph) invalidation.
    pub fn fingerprint(&self) -> u64 {
        const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut h = OFFSET_BASIS;
        for b in (self.adapters.len() as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
        for ad in &self.adapters {
            for &b in ad.name.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(PRIME);
            }
            for b in ad.strength.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(PRIME);
            }
            for b in (ad.len() as u64).to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(PRIME);
            }
        }
        if !self.baked_modules.is_empty() {
            for b in (self.baked_modules.len() as u64).to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(PRIME);
            }
            for k in &self.baked_modules {
                for &b in k.as_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(PRIME);
                }
                h ^= 0xff;
                h = h.wrapping_mul(PRIME);
            }
        }
        h
    }

    /// Deterministic 256-bit content digest of all active (non-zero strength) adapters in this
    /// [`LoraSet`], keyed over ordered adapter names, strengths, and layer factor/DoRA contents.
    pub fn epoch_digest(&self) -> LoraEpochDigest {
        *self.epoch_digest.get_or_init(|| self.hash_adapters())
    }

    fn hash_adapters(&self) -> LoraEpochDigest {
        let active_count = self.adapters.iter().filter(|ad| ad.strength != 0.0).count();
        if active_count == 0 {
            return LoraEpochDigest::ZERO;
        }
        const SEEDS: [u64; 4] = [
            0xcbf2_9ce4_8422_2325,
            0x8422_2325_cbf2_9ce4,
            0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9,
        ];
        const PRIMES: [u64; 4] = [
            0x0000_0100_0000_01b3,
            0x0000_0100_0000_01c9,
            0x0000_0100_0000_01df,
            0x0000_0100_0000_01f3,
        ];
        let mut state = SEEDS;
        let mix_u64 = |st: &mut [u64; 4], v: u64| {
            for (lane, slot) in st.iter_mut().enumerate() {
                *slot ^= v.wrapping_add((lane as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                *slot = slot.wrapping_mul(PRIMES[lane]).rotate_left(11 + (lane as u32) * 5);
            }
        };
        let mix_bytes = |st: &mut [u64; 4], bytes: &[u8]| {
            mix_u64(st, bytes.len() as u64);
            let mut chunks = bytes.chunks_exact(8);
            for c in chunks.by_ref() {
                mix_u64(st, u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
            }
            if !chunks.remainder().is_empty() {
                let mut tail = [0u8; 8];
                tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
                mix_u64(st, u64::from_le_bytes(tail));
            }
        };
        let mix_f32s = |st: &mut [u64; 4], vals: &[f32]| {
            mix_u64(st, vals.len() as u64);
            let mut pairs = vals.chunks_exact(2);
            for p in pairs.by_ref() {
                mix_u64(st, u64::from(p[0].to_bits()) | (u64::from(p[1].to_bits()) << 32));
            }
            if let Some(&last) = pairs.remainder().first() {
                mix_u64(st, u64::from(last.to_bits()));
            }
        };

        mix_u64(&mut state, active_count as u64);
        for ad in self.adapters.iter().filter(|a| a.strength != 0.0) {
            mix_bytes(&mut state, ad.name.as_bytes());
            mix_u64(&mut state, u64::from(ad.strength.to_bits()));
            mix_u64(&mut state, ad.layers.len() as u64);
            for (k, layer) in &ad.layers {
                mix_bytes(&mut state, k.as_bytes());
                mix_u64(&mut state, layer.in_features as u64);
                mix_u64(&mut state, layer.out_features as u64);
                mix_u64(&mut state, layer.rank as u64);
                mix_u64(&mut state, u64::from(layer.alpha.to_bits()));
                let fmt_code = match layer.format {
                    LoraFormat::StandardLora => 1u64,
                    LoraFormat::DiffusersLora => 2,
                    LoraFormat::LycorisLoha => 3,
                    LoraFormat::LycorisLokr => 4,
                    LoraFormat::Dora => 5,
                    LoraFormat::MiniMaxPlate => 6,
                };
                mix_u64(&mut state, fmt_code);
                mix_f32s(&mut state, &layer.down);
                mix_f32s(&mut state, &layer.up);
                if let Some(mag) = &layer.dora_magnitude {
                    mix_u64(&mut state, 1);
                    mix_f32s(&mut state, mag);
                } else {
                    mix_u64(&mut state, 0);
                }
            }
        }
        for lane in &mut state {
            let mut z = (*lane ^ (*lane >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *lane = z ^ (z >> 31);
        }
        let digest = LoraEpochDigest(state);
        if digest.is_zero() { LoraEpochDigest([1, 0, 0, 0]) } else { digest }
    }

    /// Returns `true` if any active (non-zero strength) adapter in this set contains a DoRA
    /// per-row magnitude vector requiring eager weight baking.
    pub fn has_dora(&self) -> bool {
        self.adapters.iter().any(|adapter| {
            adapter.strength != 0.0
                && adapter
                    .layers
                    .values()
                    .any(|layer| layer.dora_magnitude.is_some())
        })
    }

    /// Sorted, deduplicated canonical module keys touched by at least one active (non-zero finite
    /// strength) adapter in this set. Used by [`BakedLoraTracker`] so reverts DMA-copy, unbake,
    /// or reload **only** the touched tensors rather than the entire model.
    pub fn touched_modules(&self) -> Vec<String> {
        let mut keys = BTreeSet::new();
        for adapter in &self.adapters {
            if !adapter.strength.is_finite() || adapter.strength.abs() == 0.0 {
                continue;
            }
            for k in adapter.target_modules() {
                keys.insert(k.to_owned());
            }
        }
        keys.into_iter().collect()
    }

    /// Return all active (non-zero strength) low-rank [`LoraDelta`] descriptors targeting
    /// `module_key` for runtime application inside `nn::Linear`.
    pub fn deltas_for<'a>(&'a self, module_key: &str) -> Vec<LoraDelta<'a>> {
        let mut out = Vec::new();
        for adapter in &self.adapters {
            if adapter.strength == 0.0 {
                continue;
            }
            if let Some(layer) = adapter.get(module_key) {
                let lora_scale = layer.alpha / layer.rank as f32;
                let effective_scale = lora_scale * adapter.strength;
                out.push(LoraDelta {
                    adapter_name: &adapter.name,
                    target_module: &layer.target_module,
                    in_features: layer.in_features,
                    out_features: layer.out_features,
                    rank: layer.rank,
                    lora_scale,
                    strength: adapter.strength,
                    effective_scale,
                    down: &layer.down,
                    up: &layer.up,
                    dora_magnitude: layer.dora_magnitude.as_deref(),
                    format: layer.format,
                });
            }
        }
        out
    }

    /// Eagerly bake all matching adapters into an F32 `[out_features, in_features]` weight matrix
    /// using `f64` accumulation (`W_baked = W_base + sum_k (alpha_k / r_k) * s_k * (B_k @ A_k)`,
    /// plus DoRA per-row magnitude rescaling when present).
    pub fn bake_f32_weight(
        &self,
        module_key: &str,
        base: &[f32],
        out_features: usize,
        in_features: usize,
    ) -> Result<Vec<f32>> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| Error::Weights("LoRA bake weight size overflow".into()))?;
        if base.len() != expected {
            return Err(Error::Weights(format!(
                "LoRA bake {module_key:?}: base f32 length {} != [{out_features}, {in_features}] ({expected})",
                base.len()
            )));
        }
        let deltas = self.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base.to_vec());
        }
        let mut acc: Vec<f64> = base.iter().map(|&v| f64::from(v)).collect();
        apply_deltas_f64(module_key, &mut acc, out_features, in_features, &deltas, 1.0)?;
        Ok(acc.into_iter().map(|v| v as f32).collect())
    }

    /// Reversibly un-bake all matching standard LoRA adapters in-place from an F32
    /// `[out_features, in_features]` weight matrix by subtracting
    /// `sum_k (alpha_k / r_k) * s_k * (B_k @ A_k)` in `f64` accumulation.
    ///
    /// Refuses adapters containing DoRA magnitude vectors (which are non-linear and must be
    /// restored from a clean base buffer rather than algebraically subtracted).
    pub fn unbake_f32_weight(
        &self,
        module_key: &str,
        baked: &mut [f32],
        out_features: usize,
        in_features: usize,
    ) -> Result<()> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| Error::Weights("LoRA unbake weight size overflow".into()))?;
        if baked.len() != expected {
            return Err(Error::Weights(format!(
                "LoRA unbake {module_key:?}: f32 length {} != [{out_features}, {in_features}] ({expected})",
                baked.len()
            )));
        }
        let deltas = self.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(());
        }
        let mut acc: Vec<f64> = baked.iter().map(|&v| f64::from(v)).collect();
        apply_deltas_f64(module_key, &mut acc, out_features, in_features, &deltas, -1.0)?;
        for (dst, v) in baked.iter_mut().zip(acc) {
            *dst = v as f32;
        }
        Ok(())
    }

    /// Eagerly bake all matching adapters into a little-endian BF16 `[out_features, in_features]`
    /// weight buffer. When no active adapters match (or all matching adapters have `strength == 0`),
    /// returns an exact bit-identical copy of `base_le_bytes`.
    pub fn bake_bf16_weight(
        &self,
        module_key: &str,
        base_le_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Vec<u8>> {
        let expected_elems = out_features
            .checked_mul(in_features)
            .ok_or_else(|| Error::Weights("LoRA bake weight size overflow".into()))?;
        let expected_bytes = expected_elems
            .checked_mul(2)
            .ok_or_else(|| Error::Weights("LoRA bake byte length overflow".into()))?;
        if base_le_bytes.len() != expected_bytes {
            return Err(Error::Weights(format!(
                "LoRA bake {module_key:?}: base bf16 byte length {} != [{out_features}, {in_features}] ({expected_bytes} B)",
                base_le_bytes.len()
            )));
        }
        let deltas = self.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base_le_bytes.to_vec());
        }
        let mut acc = Vec::with_capacity(expected_elems);
        for &[lo, hi] in base_le_bytes.as_chunks::<2>().0 {
            acc.push(f64::from(bf16_bits_to_f32(u16::from_le_bytes([lo, hi]))));
        }
        apply_deltas_f64(module_key, &mut acc, out_features, in_features, &deltas, 1.0)?;
        let mut out = Vec::with_capacity(expected_bytes);
        for v in acc {
            out.extend_from_slice(&f32_to_bf16_bits(v as f32).to_le_bytes());
        }
        Ok(out)
    }

    /// Reversibly un-bake all matching standard LoRA adapters in-place from a little-endian BF16
    /// `[out_features, in_features]` weight buffer by subtracting
    /// `sum_k (alpha_k / r_k) * s_k * (B_k @ A_k)` in `f64` accumulation.
    ///
    /// Refuses DoRA adapters (which require restoring from a clean base buffer).
    pub fn unbake_bf16_weight(
        &self,
        module_key: &str,
        baked_le_bytes: &mut [u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<()> {
        let expected_elems = out_features
            .checked_mul(in_features)
            .ok_or_else(|| Error::Weights("LoRA unbake weight size overflow".into()))?;
        let expected_bytes = expected_elems
            .checked_mul(2)
            .ok_or_else(|| Error::Weights("LoRA unbake byte length overflow".into()))?;
        if baked_le_bytes.len() != expected_bytes {
            return Err(Error::Weights(format!(
                "LoRA unbake {module_key:?}: bf16 byte length {} != [{out_features}, {in_features}] ({expected_bytes} B)",
                baked_le_bytes.len()
            )));
        }
        let deltas = self.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(());
        }
        let mut acc = Vec::with_capacity(expected_elems);
        for &[lo, hi] in baked_le_bytes.as_chunks::<2>().0 {
            acc.push(f64::from(bf16_bits_to_f32(u16::from_le_bytes([lo, hi]))));
        }
        apply_deltas_f64(module_key, &mut acc, out_features, in_features, &deltas, -1.0)?;
        for (dst, v) in baked_le_bytes.as_chunks_mut::<2>().0.iter_mut().zip(acc) {
            *dst = f32_to_bf16_bits(v as f32).to_le_bytes();
        }
        Ok(())
    }

    /// Eagerly bake all matching adapters into a little-endian FP16 `[out_features, in_features]`
    /// weight buffer.
    pub fn bake_fp16_weight(
        &self,
        module_key: &str,
        base_le_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Vec<u8>> {
        let expected_elems = out_features
            .checked_mul(in_features)
            .ok_or_else(|| Error::Weights("LoRA bake weight size overflow".into()))?;
        let expected_bytes = expected_elems
            .checked_mul(2)
            .ok_or_else(|| Error::Weights("LoRA bake byte length overflow".into()))?;
        if base_le_bytes.len() != expected_bytes {
            return Err(Error::Weights(format!(
                "LoRA bake {module_key:?}: base fp16 byte length {} != [{out_features}, {in_features}] ({expected_bytes} B)",
                base_le_bytes.len()
            )));
        }
        let deltas = self.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base_le_bytes.to_vec());
        }
        let mut acc = Vec::with_capacity(expected_elems);
        for &[lo, hi] in base_le_bytes.as_chunks::<2>().0 {
            acc.push(f64::from(f16_bits_to_f32(u16::from_le_bytes([lo, hi]))));
        }
        apply_deltas_f64(module_key, &mut acc, out_features, in_features, &deltas, 1.0)?;
        let mut out = Vec::with_capacity(expected_bytes);
        for v in acc {
            out.extend_from_slice(&f32_to_f16_bits(v as f32).to_le_bytes());
        }
        Ok(out)
    }

    /// Reversibly un-bake all matching standard LoRA adapters in-place from a little-endian FP16
    /// `[out_features, in_features]` weight buffer. Refuses DoRA adapters.
    pub fn unbake_fp16_weight(
        &self,
        module_key: &str,
        baked_le_bytes: &mut [u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<()> {
        let expected_elems = out_features
            .checked_mul(in_features)
            .ok_or_else(|| Error::Weights("LoRA unbake weight size overflow".into()))?;
        let expected_bytes = expected_elems
            .checked_mul(2)
            .ok_or_else(|| Error::Weights("LoRA unbake byte length overflow".into()))?;
        if baked_le_bytes.len() != expected_bytes {
            return Err(Error::Weights(format!(
                "LoRA unbake {module_key:?}: fp16 byte length {} != [{out_features}, {in_features}] ({expected_bytes} B)",
                baked_le_bytes.len()
            )));
        }
        let deltas = self.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(());
        }
        let mut acc = Vec::with_capacity(expected_elems);
        for &[lo, hi] in baked_le_bytes.as_chunks::<2>().0 {
            acc.push(f64::from(f16_bits_to_f32(u16::from_le_bytes([lo, hi]))));
        }
        apply_deltas_f64(module_key, &mut acc, out_features, in_features, &deltas, -1.0)?;
        for (dst, v) in baked_le_bytes.as_chunks_mut::<2>().0.iter_mut().zip(acc) {
            *dst = f32_to_f16_bits(v as f32).to_le_bytes();
        }
        Ok(())
    }
}

fn apply_deltas_f64(
    module_key: &str,
    acc: &mut [f64],
    out_features: usize,
    in_features: usize,
    deltas: &[LoraDelta<'_>],
    sign: f64,
) -> Result<()> {
    for delta in deltas {
        if delta.out_features != out_features || delta.in_features != in_features {
            return Err(Error::Weights(format!(
                "LoRA adapter {:?} layer {module_key:?} shape [{}, {}] does not match base weight [{out_features}, {in_features}]",
                delta.adapter_name, delta.out_features, delta.in_features
            )));
        }
        if !delta.strength.is_finite() || !delta.lora_scale.is_finite() {
            return Err(Error::Weights(format!(
                "LoRA adapter {:?} layer {module_key:?} has non-finite scale/strength",
                delta.adapter_name
            )));
        }
        let rank = delta.rank;
        if let Some(mag) = delta.dora_magnitude {
            if sign < 0.0 {
                return Err(Error::Unsupported(format!(
                    "LoRA adapter {:?} layer {module_key:?} contains DoRA magnitude rescaling and cannot be algebraically un-baked in-place; restore from clean base weights",
                    delta.adapter_name
                )));
            }
            let lora_scale = f64::from(delta.lora_scale);
            let strength = f64::from(delta.strength);
            let mut v_row = vec![0.0f64; in_features];
            for o in 0..out_features {
                let row = &mut acc[o * in_features..(o + 1) * in_features];
                v_row.copy_from_slice(row);
                let b_row = &delta.up[o * rank..(o + 1) * rank];
                for (r, &b_val) in b_row.iter().enumerate() {
                    let s_b = lora_scale * f64::from(b_val);
                    if s_b == 0.0 {
                        continue;
                    }
                    let a_row = &delta.down[r * in_features..(r + 1) * in_features];
                    for (dst, &a_val) in v_row.iter_mut().zip(a_row.iter()) {
                        *dst += s_b * f64::from(a_val);
                    }
                }
                let norm = v_row.iter().map(|&v| v * v).sum::<f64>().sqrt();
                let m = f64::from(mag[o]);
                for (w, &v_val) in row.iter_mut().zip(v_row.iter()) {
                    let d_val = if norm > 0.0 {
                        (m / norm) * v_val
                    } else {
                        v_val
                    };
                    *w += strength * (d_val - *w);
                }
            }
        } else {
            let scale = sign * f64::from(delta.effective_scale);
            for o in 0..out_features {
                let row = &mut acc[o * in_features..(o + 1) * in_features];
                let b_row = &delta.up[o * rank..(o + 1) * rank];
                for (r, &b_val) in b_row.iter().enumerate() {
                    let s_b = scale * f64::from(b_val);
                    if s_b == 0.0 {
                        continue;
                    }
                    let a_row = &delta.down[r * in_features..(r + 1) * in_features];
                    for (dst, &a_val) in row.iter_mut().zip(a_row.iter()) {
                        *dst += s_b * f64::from(a_val);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Maximum allowed safetensors JSON header length (`100 MiB`, anti-DoS cap).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

#[derive(Deserialize)]
struct RawSafetensorsEntry { dtype: String, shape: Vec<u64>, data_offsets: [u64; 2] }

#[derive(Debug, Clone)]
struct SafetensorsTensorMeta { dtype: DType, shape: Vec<usize>, start: usize, end: usize }

/// Zero-copy view of one validated tensor inside a [`SafetensorsArchive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafetensorsTensorView<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl<'a> SafetensorsTensorView<'a> {
    #[inline] pub fn numel(&self) -> usize { self.shape.iter().product() }
    #[inline] pub fn byte_len(&self) -> usize { self.data.len() }
    #[inline] pub fn as_bytes(&self) -> &'a [u8] { self.data }

    /// Decode tensor elements into `Vec<f32>` across F32, BF16, F16, FP8 E4M3FN, I8, U8, I32, I64.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        Ok(match self.dtype {
            DType::F32 => self.data.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect(),
            DType::Bf16 => self.data.as_chunks::<2>().0.iter().map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b))).collect(),
            DType::Fp16 => self.data.as_chunks::<2>().0.iter().map(|&b| f16_bits_to_f32(u16::from_le_bytes(b))).collect(),
            DType::Fp8E4m3 => self.data.iter().map(|&b| fp8_e4m3_to_f32(b)).collect(),
            DType::I8 => self.data.iter().map(|&b| f32::from(b as i8)).collect(),
            DType::U8 => self.data.iter().map(|&b| f32::from(b)).collect(),
            DType::I32 => self.data.as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b) as f32).collect(),
            DType::I64 => self.data.as_chunks::<8>().0.iter().map(|&b| i64::from_le_bytes(b) as f32).collect(),
        })
    }

    /// Decode an `I32` tensor strictly into `Vec<i32>`.
    pub fn to_i32_vec(&self) -> Result<Vec<i32>> {
        if self.dtype != DType::I32 {
            return Err(Error::Weights(format!("safetensors tensor {:?}: expected I32, got {}", self.name, self.dtype)));
        }
        Ok(self.data.as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b)).collect())
    }

    /// Decode an `I64` tensor strictly into `Vec<i64>`.
    pub fn to_i64_vec(&self) -> Result<Vec<i64>> {
        if self.dtype != DType::I64 {
            return Err(Error::Weights(format!("safetensors tensor {:?}: expected I64, got {}", self.name, self.dtype)));
        }
        Ok(self.data.as_chunks::<8>().0.iter().map(|&b| i64::from_le_bytes(b)).collect())
    }

    /// Upload this tensor directly into a persistent [`Tensor`] on `ctx` preserving its exact dtype.
    pub fn to_tensor(&self, ctx: &StepCtx) -> Result<Tensor> {
        let mut t = ctx.alloc_persistent(self.shape, self.dtype)?;
        ctx.upload_bytes_into(&mut t, self.data)?;
        Ok(t)
    }
}

/// Safe, zero-copy (borrowed slice/mmap or owned bytes) `.safetensors` archive reader supporting
/// F32, F16, BF16, FP8 (`F8_E4M3`), I8, U8, I32, and I64 tensors with anti-DoS header-size,
/// overflow, non-overlap, and byte-range bounds guards.
#[derive(Debug, Clone)]
pub struct SafetensorsArchive<'a> {
    data: Cow<'a, [u8]>,
    data_start: usize,
    entries: BTreeMap<String, SafetensorsTensorMeta>,
    metadata: Option<serde_json::Map<String, Value>>,
}

fn parse_safetensors_dtype(name: &str, raw: &str) -> Result<DType> {
    match raw {
        "F32" => Ok(DType::F32), "F16" => Ok(DType::Fp16), "BF16" => Ok(DType::Bf16),
        "F8_E4M3" => Ok(DType::Fp8E4m3), "I8" => Ok(DType::I8), "U8" => Ok(DType::U8),
        "I32" => Ok(DType::I32), "I64" => Ok(DType::I64),
        other => Err(Error::Weights(format!("safetensors tensor {name:?}: unsupported dtype {other:?}"))),
    }
}

impl<'a> SafetensorsArchive<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> { Self::parse_cow(Cow::Borrowed(bytes), MAX_SAFETENSORS_HEADER_BYTES) }
    pub fn from_bytes_with_max_header(bytes: &'a [u8], max_header_bytes: u64) -> Result<Self> { Self::parse_cow(Cow::Borrowed(bytes), max_header_bytes) }
    pub fn from_owned(bytes: Vec<u8>) -> Result<SafetensorsArchive<'static>> { SafetensorsArchive::parse_cow(Cow::Owned(bytes), MAX_SAFETENSORS_HEADER_BYTES) }
    pub fn from_owned_with_max_header(bytes: Vec<u8>, max_header_bytes: u64) -> Result<SafetensorsArchive<'static>> { SafetensorsArchive::parse_cow(Cow::Owned(bytes), max_header_bytes) }
    pub fn from_file(path: impl AsRef<Path>) -> Result<SafetensorsArchive<'static>> { Self::from_owned(std::fs::read(path.as_ref())?) }

    fn parse_cow(data: Cow<'a, [u8]>, max_header_bytes: u64) -> Result<Self> {
        let bytes: &[u8] = data.as_ref();
        let hdr_len_bytes: [u8; 8] = bytes.get(..8).and_then(|s| s.try_into().ok()).ok_or_else(|| {
            Error::Weights(format!("safetensors truncated ({} B < 8 B header prefix)", bytes.len()))
        })?;
        let header_len = u64::from_le_bytes(hdr_len_bytes);
        if header_len == 0 || header_len > max_header_bytes {
            return Err(Error::Weights(format!("safetensors header length {header_len} out of bounds (allowed 1..={max_header_bytes})")));
        }
        let data_start_u64 = 8u64.checked_add(header_len).ok_or_else(|| Error::Weights("safetensors header length overflow".into()))?;
        let file_len = bytes.len() as u64;
        if data_start_u64 > file_len {
            return Err(Error::Weights(format!("safetensors header length {header_len} exceeds file length {file_len}")));
        }
        let data_start = usize::try_from(data_start_u64).map_err(|_| Error::Weights("safetensors data start overflows usize".into()))?;
        let header_str = std::str::from_utf8(&bytes[8..data_start]).map_err(|e| Error::Weights(format!("safetensors header UTF-8 error: {e}")))?;
        let mut doc: BTreeMap<String, Value> = serde_json::from_str(header_str).map_err(|e| Error::Weights(format!("safetensors header JSON error: {e}")))?;
        let metadata = match doc.remove("__metadata__") {
            Some(Value::Object(map)) => Some(map),
            Some(Value::Null) | None => None,
            Some(_) => return Err(Error::Weights("safetensors __metadata__ must be an object or null".into())),
        };

        let payload_len = file_len - data_start_u64;
        let mut entries = BTreeMap::new();
        let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(doc.len());
        for (name, val) in doc {
            let raw: RawSafetensorsEntry = serde_json::from_value(val).map_err(|e| Error::Weights(format!("safetensors {name:?}: invalid entry: {e}")))?;
            let dtype = parse_safetensors_dtype(&name, &raw.dtype)?;
            let mut shape = Vec::with_capacity(raw.shape.len());
            let mut numel = 1usize;
            for &d in &raw.shape {
                let dim = usize::try_from(d).map_err(|_| Error::Weights(format!("safetensors {name:?}: dim {d} overflows usize")))?;
                numel = numel.checked_mul(dim).ok_or_else(|| Error::Weights(format!("safetensors {name:?}: shape {:?} overflows numel", raw.shape)))?;
                shape.push(dim);
            }
            let expected_bytes = numel.checked_mul(dtype.byte_size()).ok_or_else(|| Error::Weights(format!("safetensors {name:?}: byte size overflow")))?;
            let [s_u64, e_u64] = raw.data_offsets;
            if s_u64 > e_u64 || e_u64 > payload_len {
                return Err(Error::Weights(format!("safetensors {name:?}: offsets [{s_u64}..{e_u64}) out of bounds for {payload_len} B payload")));
            }
            if e_u64 - s_u64 != expected_bytes as u64 {
                return Err(Error::Weights(format!("safetensors {name:?}: span {} != expected {expected_bytes} B for {shape:?} ({dtype})", e_u64 - s_u64)));
            }
            let start = usize::try_from(s_u64).map_err(|_| Error::Weights("safetensors start overflows usize".into()))?;
            let end = usize::try_from(e_u64).map_err(|_| Error::Weights("safetensors end overflows usize".into()))?;
            spans.push((s_u64, e_u64, name.clone()));
            entries.insert(name, SafetensorsTensorMeta { dtype, shape, start, end });
        }

        spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
        for pair in spans.windows(2) {
            let ((s0, e0, n0), (s1, e1, n1)) = (&pair[0], &pair[1]);
            if e0 > s1 {
                return Err(Error::Weights(format!("safetensors overlapping offsets: {n0:?} [{s0}..{e0}) overlaps {n1:?} [{s1}..{e1})")));
            }
        }
        Ok(Self { data, data_start, entries, metadata })
    }

    #[inline] pub fn len(&self) -> usize { self.entries.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    #[inline] pub fn contains(&self, name: &str) -> bool { self.entries.contains_key(name) }
    #[inline] pub fn metadata(&self) -> Option<&serde_json::Map<String, Value>> { self.metadata.as_ref() }
    #[inline] pub fn metadata_str(&self, key: &str) -> Option<&str> { self.metadata.as_ref()?.get(key)?.as_str() }
    pub fn names(&self) -> impl Iterator<Item = &str> { self.entries.keys().map(String::as_str) }

    fn make_view<'b>(&'b self, name: &'b str, m: &'b SafetensorsTensorMeta) -> SafetensorsTensorView<'b> {
        SafetensorsTensorView { name, dtype: m.dtype, shape: &m.shape, data: &self.data[self.data_start..][m.start..m.end] }
    }
    pub fn get(&self, name: &str) -> Option<SafetensorsTensorView<'_>> { self.entries.get_key_value(name).map(|(k, m)| self.make_view(k, m)) }
    pub fn tensor(&self, name: &str) -> Result<SafetensorsTensorView<'_>> { self.get(name).ok_or_else(|| Error::Weights(format!("safetensors missing tensor {name:?}"))) }
    pub fn iter(&self) -> impl Iterator<Item = SafetensorsTensorView<'_>> { self.entries.iter().map(|(k, m)| self.make_view(k, m)) }
    pub fn read_f32(&self, name: &str) -> Result<(&[usize], Vec<f32>)> { let v = self.tensor(name)?; Ok((v.shape, v.to_f32_vec()?)) }
    pub fn read_i32(&self, name: &str) -> Result<(&[usize], Vec<i32>)> { let v = self.tensor(name)?; Ok((v.shape, v.to_i32_vec()?)) }
}

/// Exact OCP FP8 E4M3FN (`F8_E4M3`: 1 sign, 4 exp bias=7, 3 mantissa, `0x7f`/`0xff` = NaN) to `f32`.
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let (sign, exp, mant) = (if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 }, (bits >> 3) & 0x0f, bits & 0x07);
    if exp == 0x0f && mant == 0x07 { return f32::NAN; }
    if exp == 0 {
        return if mant == 0 { if (bits & 0x80) != 0 { -0.0 } else { 0.0 } } else { sign * f32::from(mant) * (1.0 / 512.0) };
    }
    sign * (1.0 + f32::from(mant) * 0.125) * f32::from_bits(((i32::from(exp) + 120) as u32) << 23)
}

/// One Kronecker factor in a LyCORIS LoKr layer: dense [`Self::Full`], low-rank [`Self::Decomposed`]
/// (`a @ b`), or Tucker [`Self::Tucker`] (`einsum("ij, ki, lj -> kl", t2, a, b)`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LokrFactor {
    Full { rows: usize, cols: usize, data: Vec<f32> },
    Decomposed { rows: usize, cols: usize, rank: usize, a: Vec<f32>, b: Vec<f32> },
    Tucker { rows: usize, cols: usize, r_out: usize, r_in: usize, a: Vec<f32>, b: Vec<f32>, t2: Vec<f32> },
}

fn checked_dim_prod(label: &str, rows: usize, cols: usize) -> Result<usize> {
    if rows == 0 || cols == 0 { return Err(Error::Weights(format!("{label}: dims must be positive, got [{rows}, {cols}]"))); }
    rows.checked_mul(cols).ok_or_else(|| Error::Weights(format!("{label}: [{rows}, {cols}] overflows usize")))
}

fn validate_row_indices(module: &str, full_out: usize, rows: &[usize]) -> Result<()> {
    if rows.is_empty() { return Err(Error::Weights(format!("LoKr {module:?}: row_indices must be non-empty"))); }
    if let Some(&bad) = rows.iter().find(|&&r| r >= full_out) {
        return Err(Error::Weights(format!("LoKr {module:?}: row index {bad} out of bounds for {full_out}")));
    }
    Ok(())
}

impl LokrFactor {
    pub fn full(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        let exp = checked_dim_prod("LoKr full factor", rows, cols)?;
        if data.len() != exp || data.iter().any(|v| !v.is_finite()) {
            return Err(Error::Weights(format!("LoKr full factor invalid len={} or non-finite for [{rows},{cols}]", data.len())));
        }
        Ok(Self::Full { rows, cols, data })
    }

    pub fn decomposed(rows: usize, cols: usize, rank: usize, a: Vec<f32>, b: Vec<f32>) -> Result<Self> {
        let (ea, eb, _) = (checked_dim_prod("LoKr a", rows, rank)?, checked_dim_prod("LoKr b", rank, cols)?, checked_dim_prod("LoKr out", rows, cols)?);
        if a.len() != ea || b.len() != eb || a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
            return Err(Error::Weights(format!("LoKr decomposed invalid lens ({},{}) or non-finite for [{rows},{rank}]@[{rank},{cols}]", a.len(), b.len())));
        }
        Ok(Self::Decomposed { rows, cols, rank, a, b })
    }

    pub fn tucker(rows: usize, cols: usize, r_out: usize, r_in: usize, a: Vec<f32>, b: Vec<f32>, t2: Vec<f32>) -> Result<Self> {
        let (ea, eb, et, _) = (checked_dim_prod("LoKr Tucker a", rows, r_out)?, checked_dim_prod("LoKr Tucker b", cols, r_in)?, checked_dim_prod("LoKr Tucker t2", r_out, r_in)?, checked_dim_prod("LoKr Tucker out", rows, cols)?);
        if a.len() != ea || b.len() != eb || t2.len() != et || a.iter().chain(b.iter()).chain(t2.iter()).any(|v| !v.is_finite()) {
            return Err(Error::Weights(format!("LoKr Tucker invalid lens ({},{},{}) or non-finite", a.len(), b.len(), t2.len())));
        }
        Ok(Self::Tucker { rows, cols, r_out, r_in, a, b, t2 })
    }

    #[inline] pub fn rows(&self) -> usize { match self { Self::Full { rows, .. } | Self::Decomposed { rows, .. } | Self::Tucker { rows, .. } => *rows } }
    #[inline] pub fn cols(&self) -> usize { match self { Self::Full { cols, .. } | Self::Decomposed { cols, .. } | Self::Tucker { cols, .. } => *cols } }
    #[inline] pub fn decomposed_rank(&self) -> Option<usize> {
        match self { Self::Full { .. } => None, Self::Decomposed { rank, .. } => Some(*rank), Self::Tucker { r_out, .. } => Some(*r_out) }
    }

    /// Materialize this factor as row-major `[rows, cols]` in `f64` for exact Kronecker expansion.
    pub fn materialize_f64(&self) -> Result<Vec<f64>> {
        match self {
            Self::Full { rows, cols, data } => {
                if data.len() != checked_dim_prod("LoKr full", *rows, *cols)? { return Err(Error::Weights("LoKr full len mismatch".into())); }
                Ok(data.iter().map(|&v| f64::from(v)).collect())
            }
            Self::Decomposed { rows, cols, rank, a, b } => {
                let (ea, eb, eo) = (checked_dim_prod("LoKr a", *rows, *rank)?, checked_dim_prod("LoKr b", *rank, *cols)?, checked_dim_prod("LoKr out", *rows, *cols)?);
                if a.len() != ea || b.len() != eb { return Err(Error::Weights("LoKr decomposed len mismatch".into())); }
                let mut out = vec![0.0_f64; eo];
                for r in 0..*rows {
                    let dst = &mut out[r * cols..(r + 1) * cols];
                    for k in 0..*rank {
                        let av = f64::from(a[r * rank + k]);
                        for (d, &bv) in dst.iter_mut().zip(&b[k * cols..(k + 1) * cols]) { *d += av * f64::from(bv); }
                    }
                }
                Ok(out)
            }
            Self::Tucker { rows, cols, r_out, r_in, a, b, t2 } => {
                let (ea, eb, et) = (checked_dim_prod("Tucker a", *rows, *r_out)?, checked_dim_prod("Tucker b", *cols, *r_in)?, checked_dim_prod("Tucker t2", *r_out, *r_in)?);
                let (em, eo) = (checked_dim_prod("Tucker mid", *rows, *r_in)?, checked_dim_prod("Tucker out", *rows, *cols)?);
                if a.len() != ea || b.len() != eb || t2.len() != et { return Err(Error::Weights("LoKr Tucker len mismatch".into())); }
                let mut mid = vec![0.0_f64; em];
                for r in 0..*rows {
                    let dst = &mut mid[r * r_in..(r + 1) * r_in];
                    for i in 0..*r_out {
                        let av = f64::from(a[r * r_out + i]);
                        for (d, &tv) in dst.iter_mut().zip(&t2[i * r_in..(i + 1) * r_in]) { *d += av * f64::from(tv); }
                    }
                }
                let mut out = vec![0.0_f64; eo];
                for r in 0..*rows {
                    let m_row = &mid[r * r_in..(r + 1) * r_in];
                    for (c, slot) in out[r * cols..(r + 1) * cols].iter_mut().enumerate() {
                        *slot = m_row.iter().zip(&b[c * r_in..(c + 1) * r_in]).map(|(&m, &bv)| m * f64::from(bv)).sum();
                    }
                }
                Ok(out)
            }
        }
    }
}

/// One validated LyCORIS LoKr layer computing `ΔW = (alpha / rank) * kron(W1, W2)[row_indices, :]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LokrLayer {
    pub target_module: String,
    pub w1: LokrFactor,
    pub w2: LokrFactor,
    pub alpha: Option<f32>,
    pub row_indices: Option<Vec<usize>>,
}

impl LokrLayer {
    pub fn new(target_module: impl Into<String>, w1: LokrFactor, w2: LokrFactor, alpha: Option<f32>, row_indices: Option<Vec<usize>>) -> Result<Self> {
        let target_module = canonicalize_module_key(&target_module.into());
        if alpha.is_some_and(|a| !a.is_finite()) { return Err(Error::Weights(format!("LoKr {target_module:?}: non-finite alpha"))); }
        let full_out = checked_dim_prod("LoKr out_features", w1.rows(), w2.rows())?;
        let _ = checked_dim_prod("LoKr in_features", w1.cols(), w2.cols())?;
        if let Some(ref rows) = row_indices { validate_row_indices(&target_module, full_out, rows)?; }
        Ok(Self { target_module, w1, w2, alpha, row_indices })
    }

    pub fn with_row_indices(mut self, rows: Vec<usize>) -> Result<Self> {
        let full_out = checked_dim_prod("LoKr out_features", self.w1.rows(), self.w2.rows())?;
        validate_row_indices(&self.target_module, full_out, &rows)?;
        self.row_indices = Some(rows);
        Ok(self)
    }

    #[inline] pub fn effective_rank(&self) -> usize { self.w2.decomposed_rank().or_else(|| self.w1.decomposed_rank()).unwrap_or(1) }
    #[inline] pub fn intrinsic_scale(&self) -> f32 { let r = self.effective_rank() as f32; self.alpha.unwrap_or(r) / r }
    pub fn out_features(&self) -> Result<usize> {
        match &self.row_indices { Some(r) => Ok(r.len()), None => checked_dim_prod("LoKr out", self.w1.rows(), self.w2.rows()) }
    }
    pub fn in_features(&self) -> Result<usize> { checked_dim_prod("LoKr in", self.w1.cols(), self.w2.cols()) }

    /// Accumulate `strength * (alpha / rank) * kron(W1, W2)[row_indices, :]` into row-major `f64` `acc`.
    pub fn accumulate_into_f64(&self, acc: &mut [f64], out_features: usize, in_features: usize, strength: f32) -> Result<()> {
        if !strength.is_finite() { return Err(Error::Weights(format!("LoKr {:?}: non-finite strength {strength}", self.target_module))); }
        let ((a, b), (c, d)) = ((self.w1.rows(), self.w1.cols()), (self.w2.rows(), self.w2.cols()));
        let (full_out, in_f, out_f) = (checked_dim_prod("LoKr full_out", a, c)?, checked_dim_prod("LoKr in_f", b, d)?, self.out_features()?);
        if out_f != out_features || in_f != in_features || acc.len() != checked_dim_prod("LoKr acc", out_features, in_features)? {
            return Err(Error::Weights(format!("LoKr {:?} [{out_f},{in_f}] shape/len mismatch for [{out_features},{in_features}]", self.target_module)));
        }
        if strength == 0.0 { return Ok(()); }
        let (m1, m2) = (self.w1.materialize_f64()?, self.w2.materialize_f64()?);
        let scale = f64::from(self.intrinsic_scale()) * f64::from(strength);
        if !scale.is_finite() { return Err(Error::Weights(format!("LoKr {:?}: non-finite scale", self.target_module))); }
        let mut accum_row = |dst_r: usize, src_r: usize| {
            let (i, k) = (src_r / c, src_r % c);
            let out_row = &mut acc[dst_r * in_f..(dst_r + 1) * in_f];
            let w2_row = &m2[k * d..(k + 1) * d];
            for j in 0..b {
                let s_w1 = scale * m1[i * b + j];
                for (dst, &w2v) in out_row[j * d..(j + 1) * d].iter_mut().zip(w2_row) { *dst += s_w1 * w2v; }
            }
        };
        if let Some(ref rows) = self.row_indices {
            validate_row_indices(&self.target_module, full_out, rows)?;
            for (dst_r, &src_r) in rows.iter().enumerate() { accum_row(dst_r, src_r); }
        } else {
            for src_r in 0..full_out { accum_row(src_r, src_r); }
        }
        Ok(())
    }

    pub fn delta_f32(&self) -> Result<Vec<f32>> { self.scaled_delta_f32(1.0) }
    pub fn scaled_delta_f32(&self, strength: f32) -> Result<Vec<f32>> {
        let (out_f, in_f) = (self.out_features()?, self.in_features()?);
        let mut acc = vec![0.0_f64; checked_dim_prod("LoKr dense delta", out_f, in_f)?];
        self.accumulate_into_f64(&mut acc, out_f, in_f, strength)?;
        Ok(acc.into_iter().map(|v| v as f32).collect())
    }

    /// Materialize `ΔW = (alpha / rank) * kron(W1, W2)` into a persistent `[out, in]` [`Tensor`].
    pub fn materialize_delta_tensor(&self, ctx: &StepCtx, dtype: DType) -> Result<Tensor> { self.materialize_scaled_delta_tensor(ctx, dtype, 1.0) }
    pub fn materialize_scaled_delta_tensor(&self, ctx: &StepCtx, dtype: DType, strength: f32) -> Result<Tensor> {
        let (out_f, in_f, delta) = (self.out_features()?, self.in_features()?, self.scaled_delta_f32(strength)?);
        match dtype {
            DType::F32 => ctx.from_host_f32(&delta, [out_f, in_f]),
            DType::Bf16 => ctx.from_host_f32_as_bf16(&delta, [out_f, in_f]),
            DType::Fp16 => ctx.from_host_f32_as_fp16(&delta, [out_f, in_f]),
            other => Err(Error::Unsupported(format!("LokrLayer::materialize_delta_tensor unsupported dtype {other}"))),
        }
    }
}

/// Apply `strength * (alpha / rank) * kron(W1, W2)[row_indices, :]` in-place onto a row-major
/// `[out_features, in_features]` FP32 weight buffer using `f64` accumulation.
pub fn apply_lokr_delta(weight_f32: &mut [f32], out_features: usize, in_features: usize, layer: &LokrLayer, strength: f32) -> Result<()> {
    if weight_f32.len() != checked_dim_prod("apply_lokr_delta", out_features, in_features)? {
        return Err(Error::Weights(format!("apply_lokr_delta {:?}: weight len {} != [{out_features},{in_features}]", layer.target_module, weight_f32.len())));
    }
    let mut acc: Vec<f64> = weight_f32.iter().map(|&v| f64::from(v)).collect();
    layer.accumulate_into_f64(&mut acc, out_features, in_features, strength)?;
    for (dst, v) in weight_f32.iter_mut().zip(acc) { *dst = v as f32; }
    Ok(())
}

/// Parsed collection of LyCORIS LoKr layers loaded from a [`SafetensorsArchive`].
#[derive(Debug, Clone, Default)]
pub struct LokrSpec {
    pub name: String,
    pub strength: f32,
    layers: BTreeMap<String, LokrLayer>,
    underscore_index: HashMap<String, String>,
}

impl LokrSpec {
    pub fn new(name: impl Into<String>, strength: f32, layer_list: Vec<LokrLayer>) -> Result<Self> {
        let name = name.into();
        if !strength.is_finite() { return Err(Error::Weights(format!("LoKr {name:?}: non-finite strength"))); }
        let (mut layers, mut underscore_index) = (BTreeMap::new(), HashMap::new());
        for layer in layer_list {
            underscore_index.insert(layer.target_module.replace('.', "_"), layer.target_module.clone());
            layers.insert(layer.target_module.clone(), layer);
        }
        Ok(Self { name, strength, layers, underscore_index })
    }

    pub fn from_archive(name: impl Into<String>, archive: &SafetensorsArchive<'_>, strength: f32) -> Result<Self> {
        Self::from_archive_filtered(name, archive, strength, None)
    }

    pub fn from_safetensors_bytes(name: impl Into<String>, bytes: &[u8], strength: f32) -> Result<Self> {
        Self::from_archive(name, &SafetensorsArchive::from_bytes(bytes)?, strength)
    }

    pub fn from_archive_filtered(name: impl Into<String>, archive: &SafetensorsArchive<'_>, strength: f32, prefix: Option<&str>) -> Result<Self> {
        let name = name.into();
        if !strength.is_finite() { return Err(Error::Weights(format!("LoKr {name:?}: non-finite strength"))); }
        #[derive(Default)]
        struct PartialLokr {
            w1: Option<(Vec<usize>, Vec<f32>)>, w2: Option<(Vec<usize>, Vec<f32>)>,
            w1_a: Option<(Vec<usize>, Vec<f32>)>, w1_b: Option<(Vec<usize>, Vec<f32>)>,
            w2_a: Option<(Vec<usize>, Vec<f32>)>, w2_b: Option<(Vec<usize>, Vec<f32>)>,
            t2: Option<(Vec<usize>, Vec<f32>)>, rows: Option<Vec<usize>>,
        }
        let (mut partials, mut alphas): (BTreeMap<String, PartialLokr>, BTreeMap<String, f32>) = (BTreeMap::new(), BTreeMap::new());
        for view in archive.iter() {
            let eff_key = match prefix { Some(p) if !p.is_empty() => match view.name.strip_prefix(p) { Some(r) => r, None => continue }, _ => view.name };
            let Some(parsed) = parse_lora_key(eff_key) else { continue };
            match parsed.role {
                LoraTensorRole::Alpha => {
                    let vals = view.to_f32_vec()?;
                    if vals.len() != 1 || !vals[0].is_finite() { return Err(Error::Weights(format!("LoKr {name:?} {:?}: invalid scalar alpha", view.name))); }
                    alphas.insert(parsed.target_module, vals[0]);
                }
                LoraTensorRole::LokrRows => {
                    if view.shape.len() != 1 { return Err(Error::Weights(format!("LoKr {name:?} {:?}: lokr_rows must be 1D", view.name))); }
                    let rows = view.to_i32_vec()?.into_iter().map(|r| usize::try_from(r).map_err(|_| Error::Weights(format!("LoKr {name:?} {:?}: negative row {r}", view.name)))).collect::<Result<Vec<_>>>()?;
                    partials.entry(parsed.target_module).or_default().rows = Some(rows);
                }
                LoraTensorRole::LokrW1 | LoraTensorRole::LokrW2 | LoraTensorRole::LokrW1A | LoraTensorRole::LokrW1B | LoraTensorRole::LokrW2A | LoraTensorRole::LokrW2B | LoraTensorRole::LokrT2 => {
                    let vals = view.to_f32_vec()?;
                    if vals.iter().any(|v| !v.is_finite()) { return Err(Error::Weights(format!("LoKr {name:?} {:?}: non-finite value", view.name))); }
                    let e = partials.entry(parsed.target_module).or_default();
                    let slot = match parsed.role {
                        LoraTensorRole::LokrW1 => &mut e.w1, LoraTensorRole::LokrW2 => &mut e.w2,
                        LoraTensorRole::LokrW1A => &mut e.w1_a, LoraTensorRole::LokrW1B => &mut e.w1_b,
                        LoraTensorRole::LokrW2A => &mut e.w2_a, LoraTensorRole::LokrW2B => &mut e.w2_b,
                        LoraTensorRole::LokrT2 => &mut e.t2, _ => unreachable!(),
                    };
                    if slot.is_some() { return Err(Error::Weights(format!("LoKr {name:?}: duplicate tensor {:?}", view.name))); }
                    *slot = Some((view.shape.to_vec(), vals));
                }
                _ => {}
            }
        }
        let mut layers = Vec::with_capacity(partials.len());
        for (target, p) in partials {
            let w1 = assemble_lokr_factor(&name, &target, "w1", p.w1, p.w1_a, p.w1_b, None)?;
            let w2 = assemble_lokr_factor(&name, &target, "w2", p.w2, p.w2_a, p.w2_b, p.t2)?;
            layers.push(LokrLayer::new(target.clone(), w1, w2, alphas.get(&target).copied(), p.rows)?);
        }
        Self::new(name, strength, layers)
    }

    #[inline] pub fn len(&self) -> usize { self.layers.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.layers.is_empty() }
    #[inline] pub fn layers(&self) -> &BTreeMap<String, LokrLayer> { &self.layers }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &LokrLayer)> { self.layers.iter().map(|(k, v)| (k.as_str(), v)) }
    pub fn get(&self, module_key: &str) -> Option<&LokrLayer> {
        let canon = canonicalize_module_key(module_key);
        self.layers.get(&canon).or_else(|| self.layers.get(self.underscore_index.get(&canon.replace('.', "_"))?))
    }

    pub fn bake_f32_weight(&self, module_key: &str, base: &[f32], out_features: usize, in_features: usize) -> Result<Vec<f32>> {
        let mut out = base.to_vec();
        if self.strength != 0.0 && let Some(layer) = self.get(module_key) {
            apply_lokr_delta(&mut out, out_features, in_features, layer, self.strength)?;
        }
        Ok(out)
    }

    pub fn bake_bf16_weight(&self, module_key: &str, base_le_bytes: &[u8], out_features: usize, in_features: usize) -> Result<Vec<u8>> {
        let expected_bytes = checked_dim_prod("LoKr bake bf16", checked_dim_prod("LoKr elems", out_features, in_features)?, 2)?;
        if base_le_bytes.len() != expected_bytes { return Err(Error::Weights(format!("LoKr bake {module_key:?}: bf16 len {} != {expected_bytes}", base_le_bytes.len()))); }
        let Some(layer) = (self.strength != 0.0).then(|| self.get(module_key)).flatten() else { return Ok(base_le_bytes.to_vec()); };
        let mut acc: Vec<f64> = base_le_bytes.as_chunks::<2>().0.iter().map(|&b| f64::from(bf16_bits_to_f32(u16::from_le_bytes(b)))).collect();
        layer.accumulate_into_f64(&mut acc, out_features, in_features, self.strength)?;
        let mut out = Vec::with_capacity(expected_bytes);
        for v in acc { out.extend_from_slice(&f32_to_bf16_bits(v as f32).to_le_bytes()); }
        Ok(out)
    }
}

fn assemble_lokr_factor(
    adapter_name: &str, module: &str, label: &str,
    full: Option<(Vec<usize>, Vec<f32>)>, a: Option<(Vec<usize>, Vec<f32>)>,
    b: Option<(Vec<usize>, Vec<f32>)>, t2: Option<(Vec<usize>, Vec<f32>)>,
) -> Result<LokrFactor> {
    match (full, a, b, t2) {
        (Some((s, d)), None, None, None) if s.len() == 2 => LokrFactor::full(s[0], s[1], d),
        (None, Some((sa, da)), Some((sb, db)), None) if sa.len() == 2 && sb.len() == 2 && sa[1] == sb[0] => {
            LokrFactor::decomposed(sa[0], sb[1], sa[1], da, db)
        }
        (None, Some((sa, da)), Some((sb, db)), Some((st, dt))) if sa.len() == 2 && sb.len() == 2 && st.len() == 2 && sa[1] == st[0] && sb[1] == st[1] => {
            LokrFactor::tucker(sa[0], sb[0], st[0], st[1], da, db, dt)
        }
        _ => Err(Error::Weights(format!("LoKr {adapter_name:?} {module:?}.{label}: invalid or mismatched factor combination"))),
    }
}

/// Exact IEEE-754 binary16 (`fp16`) to `f32` widening.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal fp16: normalize mantissa
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 0x1f {
        if mant == 0 {
            sign | 0x7f80_0000 // Inf
        } else {
            sign | 0x7fc0_0000 | (mant << 13) // Quiet NaN
        }
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Exact IEEE-754 round-to-nearest-even `f32` to binary16 (`fp16`) bit conversion.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // Overflow to Inf
    }
    if unbiased < -25 {
        return sign; // Underflow to signed zero
    }
    if unbiased < -14 {
        // Subnormal fp16
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_lsb = 1u32 << (shift - 1);
        let lsb = (full_mant >> shift) & 1;
        let rounded = (full_mant + (half_lsb - 1) + lsb) >> shift;
        return sign | (rounded as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0fff + lsb;
    let h_mant = rounded >> 13;
    if h_mant >= 0x400 {
        // Mantissa overflow increments exponent
        let bumped = h_exp + (1 << 10);
        if bumped >= 0x7c00 {
            sign | 0x7c00
        } else {
            sign | (bumped as u16)
        }
    } else {
        sign | ((h_exp | h_mant) as u16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        dot / (na * nb)
    }

    fn build_safetensors(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut header_map = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, raw) in tensors {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            header_map.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn key_normalization_diffusers_kohya_minimax_h3_and_orb360() {
        // 1. Diffusers / PEFT FLUX.2 Turbo & Qwen-Image-2 Fun Acc
        let k1 =
            parse_lora_key("transformer.transformer_blocks.0.attn.to_q.lora_A.weight").unwrap();
        assert_eq!(k1.target_module, "transformer_blocks.0.attn.to_q");
        assert_eq!(k1.role, LoraTensorRole::Down);
        assert_eq!(k1.format, LoraFormat::DiffusersLora);
        assert_eq!(k1.adapter_slot, None);

        let k2 = parse_lora_key(
            "transformer.single_transformer_blocks.5.proj_mlp.lora_B.default.weight",
        )
        .unwrap();
        assert_eq!(k2.target_module, "single_transformer_blocks.5.proj_mlp");
        assert_eq!(k2.role, LoraTensorRole::Up);
        assert_eq!(k2.adapter_slot.as_deref(), Some("default"));

        // 2. Kohya / LyCORIS `lora_down` / `lora_up` / `alpha`
        let k3 =
            parse_lora_key("lora_unet_down_blocks_0_attentions_0_to_q.lora_down.weight").unwrap();
        assert_eq!(k3.target_module, "down_blocks_0_attentions_0_to_q");
        assert_eq!(k3.role, LoraTensorRole::Down);

        let k4 = parse_lora_key("double_blocks.2.img_attn.qkv.alpha").unwrap();
        assert_eq!(k4.target_module, "double_blocks.2.img_attn.qkv");
        assert_eq!(k4.role, LoraTensorRole::Alpha);

        // 3. MiniMax-H3 plate (`xs-238` / Owner decision 2026-12-07)
        let k5 = parse_lora_key("plates.minimax_h3.blocks.12.attn.to_q.lora_A.weight").unwrap();
        assert_eq!(k5.target_module, "blocks.12.attn.to_q");
        assert_eq!(k5.role, LoraTensorRole::Down);
        assert_eq!(k5.format, LoraFormat::MiniMaxPlate);

        let k6 = parse_lora_key("h3_plate.blocks.12.attn.to_q.lora_B.default.weight").unwrap();
        assert_eq!(k6.target_module, "blocks.12.attn.to_q");
        assert_eq!(k6.role, LoraTensorRole::Up);
        assert_eq!(k6.format, LoraFormat::MiniMaxPlate);

        // 4. Orbit `orb360`
        let k7 = parse_lora_key("orb360.blocks.3.attn.to_v.lora_A.weight").unwrap();
        assert_eq!(k7.target_module, "blocks.3.attn.to_v");
        assert_eq!(k7.role, LoraTensorRole::Down);

        let k8 = parse_lora_key("transformer.blocks.3.attn.to_v.lora_B.orb360.weight").unwrap();
        assert_eq!(k8.target_module, "blocks.3.attn.to_v");
        assert_eq!(k8.role, LoraTensorRole::Up);
        assert_eq!(k8.adapter_slot.as_deref(), Some("orb360"));

        // 5. DoRA & LyCORIS detection
        let k9 = parse_lora_key("transformer.blocks.0.attn.to_q.dora_scale").unwrap();
        assert_eq!(k9.role, LoraTensorRole::DoraMagnitude);
        assert_eq!(k9.format, LoraFormat::Dora);

        let k10 = parse_lora_key("blocks.0.ff.linear_in.hada_w1_a").unwrap();
        assert_eq!(k10.role, LoraTensorRole::HadaW1A);
        assert_eq!(k10.format, LoraFormat::LycorisLoha);

        let k11 = parse_lora_key("blocks.0.ff.linear_in.lokr_w1").unwrap();
        assert_eq!(k11.role, LoraTensorRole::LokrW1);
        assert_eq!(k11.format, LoraFormat::LycorisLokr);

        // 6. Bare `.lora_A` / `.lora_B` without `.weight` (e.g. `chinoll/Moss-Image-Edit`)
        let k12 = parse_lora_key("layers.0.proj.ffn_down.lora_A").unwrap();
        assert_eq!(k12.target_module, "layers.0.proj.ffn_down");
        assert_eq!(k12.role, LoraTensorRole::Down);
        let k13 = parse_lora_key("layers.0.proj.ffn_down.lora_B").unwrap();
        assert_eq!(k13.target_module, "layers.0.proj.ffn_down");
        assert_eq!(k13.role, LoraTensorRole::Up);
    }

    #[test]
    fn bake_bf16_accuracy_stacked_loras_strength_zero_and_dora() {
        let (out_f, in_f, rank) = (16usize, 24usize, 4usize);
        let mut base_f64 = Vec::with_capacity(out_f * in_f);
        let mut base_bf16 = Vec::with_capacity(out_f * in_f * 2);
        for i in 0..(out_f * in_f) {
            let v = (((i * 37) % 101) as f32 - 50.0) * 0.03;
            let bits = f32_to_bf16_bits(v);
            base_bf16.extend_from_slice(&bits.to_le_bytes());
            base_f64.push(f64::from(bf16_bits_to_f32(bits)));
        }

        // Adapter 1 (Diffusers style)
        let a1: Vec<f32> = (0..(rank * in_f))
            .map(|i| (((i * 13 + 7) % 41) as f32 - 20.0) * 0.015)
            .collect();
        let b1: Vec<f32> = (0..(out_f * rank))
            .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.015)
            .collect();
        let alpha1 = 8.0f32;
        let strength1 = 0.75f32;

        // Adapter 2 (MiniMax-H3 plate style)
        let a2: Vec<f32> = (0..(rank * in_f))
            .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.02)
            .collect();
        let b2: Vec<f32> = (0..(out_f * rank))
            .map(|i| (((i * 29 + 5) % 31) as f32 - 15.0) * 0.02)
            .collect();
        let alpha2 = 4.0f32;
        let strength2 = 0.5f32;

        // Strength = 0 adapter must be a bit-exact no-op!
        let zero_adapter = LoraAdapter::from_layers(
            "zero",
            LoraFormat::StandardLora,
            0.0,
            vec![
                LoraLayerDelta::new(
                    "blocks.0.attn.to_q",
                    in_f,
                    out_f,
                    rank,
                    alpha1,
                    a1.clone(),
                    b1.clone(),
                    None,
                    LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        );
        let zero_set = LoraSet::empty().with_adapter(zero_adapter);
        let baked_zero = zero_set
            .bake_bf16_weight("blocks.0.attn.to_q", &base_bf16, out_f, in_f)
            .unwrap();
        assert_eq!(
            baked_zero, base_bf16,
            "strength=0 must be bit-identical no-op"
        );
        assert!(zero_set.deltas_for("blocks.0.attn.to_q").is_empty());

        // Stacked adapters (Diffusers + MiniMax-H3 plate) via safetensors parser!
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let st1 = build_safetensors(&[
            (
                "transformer.blocks.0.attn.to_q.lora_A.weight",
                "F32",
                vec![rank, in_f],
                f32_bytes(&a1),
            ),
            (
                "transformer.blocks.0.attn.to_q.lora_B.weight",
                "F32",
                vec![out_f, rank],
                f32_bytes(&b1),
            ),
            (
                "transformer.blocks.0.attn.to_q.alpha",
                "F32",
                vec![1],
                f32_bytes(&[alpha1]),
            ),
        ]);
        let st2 = build_safetensors(&[
            (
                "plates.minimax_h3.blocks.0.attn.to_q.lora_down.weight",
                "F32",
                vec![rank, in_f],
                f32_bytes(&a2),
            ),
            (
                "plates.minimax_h3.blocks.0.attn.to_q.lora_up.weight",
                "F32",
                vec![out_f, rank],
                f32_bytes(&b2),
            ),
            (
                "plates.minimax_h3.blocks.0.attn.to_q.alpha",
                "F32",
                vec![1],
                f32_bytes(&[alpha2]),
            ),
        ]);
        let ad1 = LoraAdapter::from_safetensors_bytes("turbo", &st1, strength1).unwrap();
        let ad2 = LoraAdapter::from_safetensors_bytes("h3_plate", &st2, strength2).unwrap();
        assert_eq!(ad1.format, LoraFormat::DiffusersLora);
        assert_eq!(ad2.format, LoraFormat::MiniMaxPlate);

        let set = LoraSet::empty().with_adapter(ad1).with_adapter(ad2);
        assert_eq!(set.deltas_for("blocks.0.attn.to_q").len(), 2);

        let baked_bf16 = set
            .bake_bf16_weight(
                "transformer.blocks.0.attn.to_q.weight",
                &base_bf16,
                out_f,
                in_f,
            )
            .unwrap();
        let baked_f64: Vec<f64> = baked_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f64::from(bf16_bits_to_f32(u16::from_le_bytes(b))))
            .collect();

        // Exact f64 reference
        let mut ref_f64 = base_f64.clone();
        let s1 = f64::from(alpha1 / rank as f32) * f64::from(strength1);
        let s2 = f64::from(alpha2 / rank as f32) * f64::from(strength2);
        for o in 0..out_f {
            for i in 0..in_f {
                let mut d = 0.0f64;
                for r in 0..rank {
                    d += s1 * f64::from(b1[o * rank + r]) * f64::from(a1[r * in_f + i]);
                    d += s2 * f64::from(b2[o * rank + r]) * f64::from(a2[r * in_f + i]);
                }
                ref_f64[o * in_f + i] += d;
            }
        }
        // Quantized BF16 reference vs baked BF16 must be bit-identical (cos == 1.0),
        // and vs unquantized f64 reference cos > 0.99999!
        let ref_bf16_f64: Vec<f64> = ref_f64
            .iter()
            .map(|&v| f64::from(bf16_bits_to_f32(f32_to_bf16_bits(v as f32))))
            .collect();
        assert_eq!(baked_f64, ref_bf16_f64);
        assert!(cosine_sim(&baked_f64, &ref_bf16_f64) > 0.999999);
        let cos = cosine_sim(&baked_f64, &ref_f64);
        assert!(
            cos > 0.99999,
            "expected BF16 baked cos > 0.99999, got {cos}"
        );

        // With dyadic (BF16-exact) inputs, bake_bf16_weight matches unquantized f64 at cos > 0.999999!
        let dyadic_base: Vec<u8> = (0..(out_f * in_f))
            .flat_map(|i| f32_to_bf16_bits(((i % 8) as f32 - 3.5) * 0.5).to_le_bytes())
            .collect();
        let dyadic_a: Vec<f32> = (0..(rank * in_f))
            .map(|i| ((i % 4) as f32 - 1.5) * 0.25)
            .collect();
        let dyadic_b: Vec<f32> = (0..(out_f * rank))
            .map(|i| ((i % 4) as f32 - 1.5) * 0.25)
            .collect();
        let dyadic_set = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "dyadic",
            LoraFormat::StandardLora,
            0.5,
            vec![
                LoraLayerDelta::new(
                    "blocks.0.attn.to_q",
                    in_f,
                    out_f,
                    rank,
                    4.0,
                    dyadic_a.clone(),
                    dyadic_b.clone(),
                    None,
                    LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        ));
        let dyadic_baked = dyadic_set
            .bake_bf16_weight("blocks.0.attn.to_q", &dyadic_base, out_f, in_f)
            .unwrap();
        let dyadic_baked_f64: Vec<f64> = dyadic_baked
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f64::from(bf16_bits_to_f32(u16::from_le_bytes(b))))
            .collect();
        let mut dyadic_ref_f64: Vec<f64> = dyadic_base
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f64::from(bf16_bits_to_f32(u16::from_le_bytes(b))))
            .collect();
        for o in 0..out_f {
            for i in 0..in_f {
                let mut d = 0.0f64;
                for r in 0..rank {
                    d +=
                        0.5 * f64::from(dyadic_b[o * rank + r]) * f64::from(dyadic_a[r * in_f + i]);
                }
                dyadic_ref_f64[o * in_f + i] += d;
            }
        }
        let dyadic_cos = cosine_sim(&dyadic_baked_f64, &dyadic_ref_f64);
        assert!(
            dyadic_cos > 0.999999,
            "expected dyadic BF16 baked cos > 0.999999 vs f64 ref, got {dyadic_cos}"
        );

        // F32 bake vs f64 reference must exceed 0.999999999
        let base_f32: Vec<f32> = base_f64.iter().map(|&v| v as f32).collect();
        let baked_f32 = set
            .bake_f32_weight("blocks.0.attn.to_q", &base_f32, out_f, in_f)
            .unwrap();
        let baked_f32_as_f64: Vec<f64> = baked_f32.iter().map(|&v| f64::from(v)).collect();
        let cos_f32 = cosine_sim(&baked_f32_as_f64, &ref_f64);
        assert!(
            cos_f32 > 0.999999,
            "expected F32 baked cos > 0.999999, got {cos_f32}"
        );

        // DoRA magnitude rescaling: every output row L2 norm must match target magnitude `m[o]`!
        let mag: Vec<f32> = (0..out_f).map(|o| 1.5 + 0.1 * o as f32).collect();
        let st_dora = build_safetensors(&[
            (
                "blocks.0.attn.to_q.lora_A.weight",
                "F32",
                vec![rank, in_f],
                f32_bytes(&a1),
            ),
            (
                "blocks.0.attn.to_q.lora_B.weight",
                "F32",
                vec![out_f, rank],
                f32_bytes(&b1),
            ),
            (
                "blocks.0.attn.to_q.dora_scale",
                "F32",
                vec![out_f],
                f32_bytes(&mag),
            ),
        ]);
        let dora_ad = LoraAdapter::from_safetensors_bytes("dora", &st_dora, 1.0).unwrap();
        assert_eq!(dora_ad.format, LoraFormat::Dora);
        let dora_set = LoraSet::empty().with_adapter(dora_ad);
        let baked_dora = dora_set
            .bake_f32_weight("blocks.0.attn.to_q", &base_f32, out_f, in_f)
            .unwrap();
        for o in 0..out_f {
            let row = &baked_dora[o * in_f..(o + 1) * in_f];
            let norm = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm - f64::from(mag[o])).abs() < 1e-5,
                "DoRA row {o} norm {norm} != target {}",
                mag[o]
            );
        }
    }

    #[test]
    fn kohya_underscore_fallback_and_fp16_roundtrip() {
        let layer = LoraLayerDelta::new(
            "down_blocks_0_attentions_0_to_q",
            4,
            4,
            2,
            2.0,
            vec![1.0; 8],
            vec![0.5; 8],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let adapter = LoraAdapter::from_layers("kohya", LoraFormat::StandardLora, 1.0, vec![layer]);
        let set = LoraSet::empty().with_adapter(adapter);
        // Dotted lookup automatically resolves Kohya underscore key!
        assert_eq!(set.deltas_for("down_blocks.0.attentions.0.to_q").len(), 1);

        // FP16 roundtrip + baking check
        let base_f32 = [0.25f32; 16];
        let base_f16: Vec<u8> = base_f32
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let baked_f16 = set
            .bake_fp16_weight("down_blocks.0.attentions.0.to_q", &base_f16, 4, 4)
            .unwrap();
        for &[lo, hi] in baked_f16.as_chunks::<2>().0 {
            let v = f16_bits_to_f32(u16::from_le_bytes([lo, hi]));
            // base=0.25, delta = (2/2)*1.0 * sum_r=2 (0.5 * 1.0) = 1.0 -> 1.25 exact in fp16!
            assert!((v - 1.25).abs() < 1e-3, "expected 1.25, got {v}");
        }
    }

    #[test]
    fn quant_and_attention_policy_resolution() {
        let qp = QuantPolicy::auto().with_layer_override("blocks.0.attn", QuantLane::Bf16);
        assert_eq!(
            qp.resolve_lane("blocks.0.attn.to_q", QuantLane::Int8ConvRot, SmArch::Sm89),
            QuantLane::Bf16
        );
        // Native INT8 ConvRot is enabled on every SM with hardware INT8 Tensor Cores
        // (SM80..SM89/SM120/SM121 mma.sync, SM90 WGMMA, SM100 tcgen05).
        for arch in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm90,
            SmArch::Sm100,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            assert_eq!(
                qp.resolve_lane("blocks.1.attn.to_q", QuantLane::Int8ConvRot, arch),
                QuantLane::Int8ConvRot,
                "expected QuantPreference::Auto to preserve Int8ConvRot on {arch:?}"
            );
        }
        // B300 (sm_103) lacks hardware INT8 Tensor Cores and must stay on BF16.
        assert_eq!(
            qp.resolve_lane("blocks.1.attn.to_q", QuantLane::Int8ConvRot, SmArch::Sm103),
            QuantLane::Bf16
        );

        let ap = AttentionPolicy::auto()
            .with_backend(AttentionBackend::BlockSparseInt8Mma)
            .with_dense_windows(2, 1)
            .with_outlier_layers(vec![0, 19])
            .with_protected_prefix(512);
        assert!(ap.should_use_dense(5, 0, 10)); // first dense step
        assert!(ap.should_use_dense(5, 9, 10)); // last dense step
        assert!(ap.should_use_dense(19, 5, 10)); // outlier layer
        assert!(!ap.should_use_dense(5, 5, 10)); // sparse step & layer
        assert_eq!(ap.protected_prefix, 512);
    }

    #[test]
    fn safetensors_parser_rejects_malformed_inputs() {
        assert!(LoraAdapter::from_safetensors_bytes("short", &[1, 2, 3], 1.0).is_err());
        // Header length exceeds buffer size
        let mut bad_len = Vec::new();
        bad_len.extend_from_slice(&999u64.to_le_bytes());
        bad_len.extend_from_slice(b"{}");
        assert!(LoraAdapter::from_safetensors_bytes("oob_hdr", &bad_len, 1.0).is_err());

        // Rank mismatch between lora_A [2, 4] and lora_B [4, 3]
        let f32_bytes = |n: usize| vec![0u8; n * 4];
        let bad_rank = build_safetensors(&[
            (
                "blocks.0.to_q.lora_A.weight",
                "F32",
                vec![2, 4],
                f32_bytes(8),
            ),
            (
                "blocks.0.to_q.lora_B.weight",
                "F32",
                vec![4, 3],
                f32_bytes(12),
            ),
        ]);
        assert!(LoraAdapter::from_safetensors_bytes("bad_rank", &bad_rank, 1.0).is_err());

        // Overflowing shape dims ([4294967296, 4294967296] wraps to 0 on 64-bit!) with [0, 0] payload
        let overflow_hdr = serde_json::json!({
            "blocks.0.to_q.lora_A.weight": {
                "dtype": "F32",
                "shape": [4_294_967_296u64, 4_294_967_296u64],
                "data_offsets": [0u64, 0u64],
            },
            "blocks.0.to_q.lora_B.weight": {
                "dtype": "F32",
                "shape": [4, 2],
                "data_offsets": [0u64, 0u64],
            }
        });
        let hdr_bytes = serde_json::to_vec(&overflow_hdr).unwrap();
        let mut overflow_st = Vec::with_capacity(8 + hdr_bytes.len());
        overflow_st.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        overflow_st.extend_from_slice(&hdr_bytes);
        assert!(LoraAdapter::from_safetensors_bytes("overflow_shape", &overflow_st, 1.0).is_err());

        // LoraLayerDelta::new rejects overflowing dimensions and non-finite alpha
        assert!(
            LoraLayerDelta::new(
                "blocks.0.to_q",
                usize::MAX,
                4,
                2,
                2.0,
                vec![],
                vec![0.0; 8],
                None,
                LoraFormat::StandardLora,
            )
            .is_err()
        );
        assert!(
            LoraLayerDelta::new(
                "blocks.0.to_q",
                4,
                4,
                2,
                f32::NAN,
                vec![0.0; 8],
                vec![0.0; 8],
                None,
                LoraFormat::StandardLora,
            )
            .is_err()
        );

        // Non-scalar alpha (shape [2]) and non-finite alpha / strength must be rejected
        let non_scalar_alpha = build_safetensors(&[
            (
                "blocks.0.to_q.lora_A.weight",
                "F32",
                vec![2, 4],
                f32_bytes(8),
            ),
            (
                "blocks.0.to_q.lora_B.weight",
                "F32",
                vec![4, 2],
                f32_bytes(8),
            ),
            ("blocks.0.to_q.alpha", "F32", vec![2], f32_bytes(2)),
        ]);
        assert!(
            LoraAdapter::from_safetensors_bytes("bad_alpha_vec", &non_scalar_alpha, 1.0).is_err()
        );

        let nan_alpha = build_safetensors(&[
            (
                "blocks.0.to_q.lora_A.weight",
                "F32",
                vec![2, 4],
                f32_bytes(8),
            ),
            (
                "blocks.0.to_q.lora_B.weight",
                "F32",
                vec![4, 2],
                f32_bytes(8),
            ),
            (
                "blocks.0.to_q.alpha",
                "F32",
                vec![1],
                f32::INFINITY.to_le_bytes().to_vec(),
            ),
        ]);
        assert!(LoraAdapter::from_safetensors_bytes("inf_alpha", &nan_alpha, 1.0).is_err());

        let valid_st = build_safetensors(&[
            (
                "blocks.0.to_q.lora_A.weight",
                "F32",
                vec![2, 4],
                f32_bytes(8),
            ),
            (
                "blocks.0.to_q.lora_B.weight",
                "F32",
                vec![4, 2],
                f32_bytes(8),
            ),
        ]);
        assert!(LoraAdapter::from_safetensors_bytes("nan_str", &valid_st, f32::NAN).is_err());

        // Conflicting adapter slots on the same target module must be rejected
        let conflicting_slots = build_safetensors(&[
            (
                "transformer.blocks.0.to_q.lora_A.slot_a.weight",
                "F32",
                vec![2, 4],
                f32_bytes(8),
            ),
            (
                "transformer.blocks.0.to_q.lora_B.slot_b.weight",
                "F32",
                vec![4, 2],
                f32_bytes(8),
            ),
        ]);
        assert!(LoraAdapter::from_safetensors_bytes("conflict", &conflicting_slots, 1.0).is_err());

        // Duplicate Down/Up/Alpha/DoraMagnitude tensors for the same canonical module must be rejected
        let a_b = [
            ("blocks.0.to_q.lora_A.weight", "F32", vec![2, 4], f32_bytes(8)),
            ("blocks.0.to_q.lora_B.weight", "F32", vec![4, 2], f32_bytes(8)),
        ];
        for (case, extra) in [
            ("dup_down", vec![("transformer.blocks.0.to_q.lora_down.weight", "F32", vec![2, 4], f32_bytes(8))]),
            ("dup_up", vec![("blocks.0.to_q.lora_up.weight", "F32", vec![4, 2], f32_bytes(8))]),
            ("dup_alpha", vec![
                ("blocks.0.to_q.alpha", "F32", vec![1], 4.0f32.to_le_bytes().to_vec()),
                ("blocks.0.to_q.lora_alpha", "F32", vec![1], 8.0f32.to_le_bytes().to_vec()),
            ]),
            ("dup_dora", vec![
                ("blocks.0.to_q.lora_magnitude_vector", "F32", vec![4], f32_bytes(4)),
                ("blocks.0.to_q.dora_scale", "F32", vec![4], f32_bytes(4)),
            ]),
        ] {
            let mut specs = a_b.to_vec();
            specs.extend(extra);
            let buf = build_safetensors(&specs);
            assert!(
                matches!(LoraAdapter::from_safetensors_bytes(case, &buf, 1.0), Err(Error::Weights(_))),
                "{case} must fail with Error::Weights"
            );
        }
    }

    #[test]
    fn dora_strength_blending_midpoint_continuity_and_zero_norm_row() {
        // 3 output rows x 4 input cols, rank 2:
        // Row 0 & 1: normal non-zero rows; Row 2: zero-norm row (W=0 and B@A=0) -> must produce 0, no NaN!
        let (out_f, in_f, rank) = (3usize, 4usize, 2usize);
        let base = vec![
            1.0f32, 0.0, 0.0, 0.0, // row 0 (norm 1)
            0.0, 3.0, 4.0, 0.0, // row 1 (norm 5)
            0.0, 0.0, 0.0, 0.0, // row 2 (zero norm!)
        ];
        let down = vec![
            1.0f32, 2.0, 0.0, -1.0, // rank 0
            0.0, -1.0, 1.0, 2.0, // rank 1
        ];
        let up = vec![
            0.5f32, -0.25, // row 0
            0.25, 0.5, // row 1
            0.0, 0.0, // row 2 (keeps V[2] == 0)
        ];
        let mag = vec![10.0f32, 2.0, 5.0];
        let alpha = 4.0f32; // lora_scale = alpha / rank = 2.0

        let make_set = |strength: f32| {
            let layer = LoraLayerDelta::new(
                "blocks.0.proj",
                in_f,
                out_f,
                rank,
                alpha,
                down.clone(),
                up.clone(),
                Some(mag.clone()),
                LoraFormat::Dora,
            )
            .unwrap();
            LoraSet::empty().with_adapter(LoraAdapter::from_layers(
                "dora",
                LoraFormat::Dora,
                strength,
                vec![layer],
            ))
        };

        let full = make_set(1.0)
            .bake_f32_weight("blocks.0.proj", &base, out_f, in_f)
            .unwrap();
        let half = make_set(0.5)
            .bake_f32_weight("blocks.0.proj", &base, out_f, in_f)
            .unwrap();
        let tiny = make_set(1e-6)
            .bake_f32_weight("blocks.0.proj", &base, out_f, in_f)
            .unwrap();

        // 1. Check strength = 0.5 is the exact linear midpoint between base and full DoRA (strength = 1.0)!
        for i in 0..base.len() {
            let expected_mid = 0.5 * (f64::from(base[i]) + f64::from(full[i]));
            assert!(
                (f64::from(half[i]) - expected_mid).abs() < 1e-6,
                "DoRA strength=0.5 index {i}: got {}, expected midpoint {expected_mid}",
                half[i]
            );
        }

        // 2. Check continuity near strength -> 0: must stay within O(1e-5) of base (not jump to mag!)
        for i in 0..base.len() {
            let diff = (f64::from(tiny[i]) - f64::from(base[i])).abs();
            assert!(
                diff < 1e-4,
                "DoRA strength=1e-6 must be continuous near base at index {i}: diff={diff}"
            );
        }

        // 3. Zero-norm row 2 must remain finite zeros (no NaN / Inf)
        for &v in &full[8..12] {
            assert!(v.is_finite() && v == 0.0, "zero-norm row produced {v}");
        }
        for &v in &half[8..12] {
            assert!(v.is_finite() && v == 0.0, "zero-norm row produced {v}");
        }

        // 4. Verify LoraDelta exposes lora_scale and strength explicitly
        let set_half = make_set(0.5);
        let deltas = set_half.deltas_for("blocks.0.proj");
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].lora_scale, 2.0);
        assert_eq!(deltas[0].strength, 0.5);
        assert_eq!(deltas[0].effective_scale, 1.0);
    }

    #[test]
    fn fp16_ieee754_rne_subnormal_overflow_and_special_boundaries() {
        // Exact tie 2^-25 rounds to even -> 0x0000
        let two_neg_25 = 2.0f32.powi(-25);
        assert_eq!(f32_to_f16_bits(two_neg_25), 0x0000);
        assert_eq!(f32_to_f16_bits(-two_neg_25), 0x8000);

        // Strictly above tie (1.5 * 2^-25) rounds up -> smallest subnormal 0x0001
        let one_half_2_neg_25 = 1.5 * two_neg_25;
        assert_eq!(f32_to_f16_bits(one_half_2_neg_25), 0x0001);
        assert_eq!(f32_to_f16_bits(-one_half_2_neg_25), 0x8001);

        // Exact smallest subnormal 2^-24 -> 0x0001
        let two_neg_24 = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_bits(two_neg_24), 0x0001);
        assert_eq!(f16_bits_to_f32(0x0001), two_neg_24);

        // Largest subnormal (0x03ff = 1023 * 2^-24) + 0.5 ULP -> rounds to even smallest normal 0x0400
        let subnormal_to_normal_tie = 1023.5 * two_neg_24;
        assert_eq!(f32_to_f16_bits(subnormal_to_normal_tie), 0x0400);
        assert_eq!(f16_bits_to_f32(0x0400), 2.0f32.powi(-14));

        // Overflow to +/-Inf
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(-100_000.0), 0xfc00);

        // Signed zero, +/-Inf, NaN
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
        assert!(
            f16_bits_to_f32(0x7c00).is_infinite() && f16_bits_to_f32(0x7c00).is_sign_positive()
        );
        assert!(
            f16_bits_to_f32(0xfc00).is_infinite() && f16_bits_to_f32(0xfc00).is_sign_negative()
        );
        let nan_bits = f32_to_f16_bits(f32::NAN);
        assert_eq!(nan_bits & 0x7c00, 0x7c00);
        assert_ne!(nan_bits & 0x03ff, 0);
        assert!(f16_bits_to_f32(nan_bits).is_nan());
    }

    #[test]
    fn adaptive_lora_execution_mode_policy_matrix() {
        let no_quant_bake = QuantBakeSupport::none();
        let all_quant_bake = QuantBakeSupport::all_copy_on_write();
        let no_revert = QuantBakeSupport::new(true, true, true, false);

        // 1. Without sidecar bake support or without clean-revert guarantee, ALL quantized lanes
        //    stay strictly on LiveLowRank regardless of step count, batch size, or DoRA.
        for support in [no_quant_bake, no_revert] {
            for lane in [
                QuantLane::Int8ConvRot,
                QuantLane::Fp8Rowwise,
                QuantLane::Fp8Tensorwise,
                QuantLane::Nvfp4,
                QuantLane::SvdqNvfp4,
                QuantLane::W4A8ConvRot,
            ] {
                assert_eq!(
                    choose_lora_execution_mode(lane, false, 4, 1, support),
                    LoraExecutionMode::LiveLowRank,
                    "quantized lane {lane:?} must stay LiveLowRank with {support:?}"
                );
                assert_eq!(
                    choose_lora_execution_mode(lane, true, 50, 8, support),
                    LoraExecutionMode::LiveLowRank,
                    "quantized lane {lane:?} must never EagerBake without kernel+revert support"
                );
            }
        }

        // 2. With sidecar bake kernel AND clean-revert support, Fp8Rowwise / Int8ConvRot / Nvfp4
        //    select EagerBake when has_dora || steps >= 4 || queued_same_lora_runs >= 2, and
        //    LiveLowRank on trivial 1-step single-shot non-DoRA probes.
        for lane in [
            QuantLane::Fp8Rowwise,
            QuantLane::Int8ConvRot,
            QuantLane::Nvfp4,
        ] {
            assert_eq!(
                choose_lora_execution_mode(lane, false, 1, 1, all_quant_bake),
                LoraExecutionMode::LiveLowRank
            );
            assert_eq!(
                choose_lora_execution_mode(lane, false, 4, 1, all_quant_bake),
                LoraExecutionMode::EagerBake
            );
            assert_eq!(
                choose_lora_execution_mode(lane, false, 1, 2, all_quant_bake),
                LoraExecutionMode::EagerBake
            );
            assert_eq!(
                choose_lora_execution_mode(lane, true, 1, 0, all_quant_bake),
                LoraExecutionMode::EagerBake
            );
            assert_eq!(
                choose_lora_execution_mode(lane, false, 50, 4, all_quant_bake),
                LoraExecutionMode::EagerBake
            );
        }

        // Per-lane capability isolation: enabling only fp8_rowwise must NOT enable Int8ConvRot or Nvfp4.
        let fp8_only = QuantBakeSupport::new(true, false, false, true);
        assert_eq!(
            choose_lora_execution_mode(QuantLane::Fp8Rowwise, false, 8, 1, fp8_only),
            LoraExecutionMode::EagerBake
        );
        assert_eq!(
            choose_lora_execution_mode(QuantLane::Int8ConvRot, false, 8, 1, fp8_only),
            LoraExecutionMode::LiveLowRank
        );
        assert_eq!(
            choose_lora_execution_mode(QuantLane::Nvfp4, false, 8, 1, fp8_only),
            LoraExecutionMode::LiveLowRank
        );

        // Non-bakeable quantized lanes ALWAYS stay LiveLowRank even when all 3 bake kernels exist.
        for lane in [
            QuantLane::Fp8Tensorwise,
            QuantLane::SvdqNvfp4,
            QuantLane::W4A8ConvRot,
        ] {
            assert_eq!(
                choose_lora_execution_mode(lane, true, 50, 8, all_quant_bake),
                LoraExecutionMode::LiveLowRank
            );
        }

        // 3. BF16/FP16 with DoRA ALWAYS uses EagerBake (even for 1-step single-shot runs).
        for lane in [QuantLane::Bf16, QuantLane::Fp16] {
            assert_eq!(
                choose_lora_execution_mode(lane, true, 1, 0, no_quant_bake),
                LoraExecutionMode::EagerBake
            );
            assert_eq!(
                choose_lora_execution_mode(lane, true, 4, 1, no_quant_bake),
                LoraExecutionMode::EagerBake
            );

            // 4. BF16/FP16 standard LoRA: LiveLowRank for short single-shot runs (< 20 steps & < 2 queued).
            assert_eq!(
                choose_lora_execution_mode(lane, false, 4, 0, no_quant_bake),
                LoraExecutionMode::LiveLowRank
            );
            assert_eq!(
                choose_lora_execution_mode(lane, false, 19, 1, no_quant_bake),
                LoraExecutionMode::LiveLowRank
            );

            // 5. BF16/FP16 standard LoRA: EagerBake when steps >= 20 OR queued_same_lora_runs >= 2.
            assert_eq!(
                choose_lora_execution_mode(lane, false, 20, 1, no_quant_bake),
                LoraExecutionMode::EagerBake
            );
            assert_eq!(
                choose_lora_execution_mode(lane, false, 4, 2, no_quant_bake),
                LoraExecutionMode::EagerBake
            );
            assert_eq!(
                choose_lora_execution_mode(lane, false, 30, 4, no_quant_bake),
                LoraExecutionMode::EagerBake
            );
        }
    }

    #[test]
    fn reversible_unbake_roundtrip_and_live_vs_baked_numerical_parity() {
        let (out_f, in_f, rank, batch_m) = (16usize, 24usize, 4usize, 6usize);

        let base_f32: Vec<f32> = (0..(out_f * in_f))
            .map(|i| (((i * 37 + 5) % 101) as f32 - 50.0) * 0.004)
            .collect();
        let base_bf16: Vec<u8> = base_f32
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let base_bf16_f32: Vec<f32> = base_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let base_fp16: Vec<u8> = base_f32
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let base_fp16_f32: Vec<f32> = base_fp16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();

        let a1: Vec<f32> = (0..(rank * in_f))
            .map(|i| (((i * 13 + 7) % 41) as f32 - 20.0) * 0.005)
            .collect();
        let b1: Vec<f32> = (0..(out_f * rank))
            .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.005)
            .collect();
        let a2: Vec<f32> = (0..(rank * in_f))
            .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.006)
            .collect();
        let b2: Vec<f32> = (0..(out_f * rank))
            .map(|i| (((i * 29 + 5) % 31) as f32 - 15.0) * 0.006)
            .collect();

        let ad1 = LoraAdapter::from_layers(
            "lora_a:sha1",
            LoraFormat::StandardLora,
            0.75,
            vec![
                LoraLayerDelta::new(
                    "blocks.0.attn.to_q",
                    in_f,
                    out_f,
                    rank,
                    8.0,
                    a1,
                    b1,
                    None,
                    LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        );
        let ad2 = LoraAdapter::from_layers(
            "lora_b:sha2",
            LoraFormat::DiffusersLora,
            0.5,
            vec![
                LoraLayerDelta::new(
                    "blocks.0.attn.to_q",
                    in_f,
                    out_f,
                    rank,
                    4.0,
                    a2,
                    b2,
                    None,
                    LoraFormat::DiffusersLora,
                )
                .unwrap(),
            ],
        );
        let set = LoraSet::empty().with_adapter(ad1).with_adapter(ad2);
        assert!(!set.has_dora());

        // 1. Reversible un-bake round-trip parity: F32, BF16, and FP16!
        let mut baked_f32 = set
            .bake_f32_weight("blocks.0.attn.to_q", &base_f32, out_f, in_f)
            .unwrap();
        set.unbake_f32_weight("blocks.0.attn.to_q", &mut baked_f32, out_f, in_f)
            .unwrap();
        let max_diff_f32 = base_f32
            .iter()
            .zip(baked_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_f32 < 1e-6,
            "F32 bake->unbake round-trip max_diff {max_diff_f32} >= 1e-6"
        );

        let mut baked_bf16 = set
            .bake_bf16_weight("blocks.0.attn.to_q", &base_bf16, out_f, in_f)
            .unwrap();
        set.unbake_bf16_weight("blocks.0.attn.to_q", &mut baked_bf16, out_f, in_f)
            .unwrap();
        let unbaked_bf16_f32: Vec<f32> = baked_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let max_diff_bf16 = base_bf16_f32
            .iter()
            .zip(unbaked_bf16_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_bf16 < 1e-3,
            "BF16 bake->unbake round-trip max_diff {max_diff_bf16} >= 1e-3"
        );

        let mut baked_fp16 = set
            .bake_fp16_weight("blocks.0.attn.to_q", &base_fp16, out_f, in_f)
            .unwrap();
        set.unbake_fp16_weight("blocks.0.attn.to_q", &mut baked_fp16, out_f, in_f)
            .unwrap();
        let unbaked_fp16_f32: Vec<f32> = baked_fp16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let max_diff_fp16 = base_fp16_f32
            .iter()
            .zip(unbaked_fp16_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_fp16 < 1e-3,
            "FP16 bake->unbake round-trip max_diff {max_diff_fp16} >= 1e-3"
        );

        // 2. Live low-rank (`x @ W_base^T + sum_k eff_scale * (x @ A_k^T) @ B_k^T`) vs Eager-Baked
        //    (`x @ W_baked^T`) numerical parity!
        let x: Vec<f32> = (0..(batch_m * in_f))
            .map(|i| (((i * 17 + 1) % 53) as f32 - 26.0) * 0.02)
            .collect();

        let matmul_nt = |x_in: &[f32], w: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0f32; batch_m * out_f];
            for m in 0..batch_m {
                for o in 0..out_f {
                    let mut sum = 0.0f64;
                    for i in 0..in_f {
                        sum += f64::from(x_in[m * in_f + i]) * f64::from(w[o * in_f + i]);
                    }
                    y[m * out_f + o] = sum as f32;
                }
            }
            y
        };

        let eval_live = |x_in: &[f32], w_base: &[f32]| -> Vec<f32> {
            let mut y = matmul_nt(x_in, w_base);
            for delta in set.deltas_for("blocks.0.attn.to_q") {
                let mut h = vec![0.0f64; batch_m * delta.rank];
                for m in 0..batch_m {
                    for r in 0..delta.rank {
                        let mut acc = 0.0f64;
                        for i in 0..in_f {
                            acc += f64::from(x_in[m * in_f + i])
                                * f64::from(delta.down[r * in_f + i]);
                        }
                        h[m * delta.rank + r] = acc;
                    }
                }
                for m in 0..batch_m {
                    for o in 0..out_f {
                        let mut acc = 0.0f64;
                        for r in 0..delta.rank {
                            acc += h[m * delta.rank + r] * f64::from(delta.up[o * delta.rank + r]);
                        }
                        y[m * out_f + o] += (f64::from(delta.effective_scale) * acc) as f32;
                    }
                }
            }
            y
        };

        // F32 live vs baked parity
        let baked_f32_fresh = set
            .bake_f32_weight("blocks.0.attn.to_q", &base_f32, out_f, in_f)
            .unwrap();
        let y_baked_f32 = matmul_nt(&x, &baked_f32_fresh);
        let y_live_f32 = eval_live(&x, &base_f32);
        let live_vs_baked_f32 = y_baked_f32
            .iter()
            .zip(y_live_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            live_vs_baked_f32 < 1e-5,
            "F32 live vs baked max_diff {live_vs_baked_f32} >= 1e-5"
        );

        // BF16 live vs baked parity
        let baked_bf16_fresh = set
            .bake_bf16_weight("blocks.0.attn.to_q", &base_bf16, out_f, in_f)
            .unwrap();
        let baked_bf16_f32: Vec<f32> = baked_bf16_fresh
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let y_baked_bf16 = matmul_nt(&x, &baked_bf16_f32);
        let y_live_bf16 = eval_live(&x, &base_bf16_f32);
        let live_vs_baked_bf16 = y_baked_bf16
            .iter()
            .zip(y_live_bf16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            live_vs_baked_bf16 < 1e-3,
            "BF16 live vs baked max_diff {live_vs_baked_bf16} >= 1e-3"
        );

        // 3. DoRA un-bake must fail loudly with Unsupported rather than corrupting weights!
        let dora_layer = LoraLayerDelta::new(
            "blocks.0.attn.to_q",
            in_f,
            out_f,
            rank,
            4.0,
            vec![0.01; rank * in_f],
            vec![0.01; out_f * rank],
            Some(vec![1.0; out_f]),
            LoraFormat::Dora,
        )
        .unwrap();
        let dora_set = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "dora",
            LoraFormat::Dora,
            1.0,
            vec![dora_layer],
        ));
        assert!(dora_set.has_dora());
        let mut dora_buf = base_f32.clone();
        assert!(
            dora_set
                .unbake_f32_weight("blocks.0.attn.to_q", &mut dora_buf, out_f, in_f)
                .is_err(),
            "DoRA unbake must fail loudly"
        );
        let mut dora_bf16_buf = base_bf16.clone();
        assert!(
            dora_set
                .unbake_bf16_weight("blocks.0.attn.to_q", &mut dora_bf16_buf, out_f, in_f)
                .is_err(),
            "DoRA BF16 unbake must fail loudly"
        );
    }

    #[test]
    fn inference_profile_default_is_quality_and_retired_backends_fail_loudly() {
        assert_eq!(InferenceProfile::default(), InferenceProfile::Quality);
        assert!(!InferenceProfile::Quality.allows_lossy_attention());
        assert!(!InferenceProfile::Quality.allows_consumer_int8_vae());
        assert!(!InferenceProfile::Exact.allows_lossy_attention());
        assert!(InferenceProfile::Fast.allows_lossy_attention());
        assert!(InferenceProfile::Fast.allows_consumer_int8_vae());
        assert!(InferenceProfile::Aggressive.allows_lossy_attention());
        assert!(InferenceProfile::Aggressive.allows_consumer_int8_vae());

        assert_eq!(InferenceProfile::parse("exact").unwrap(), InferenceProfile::Exact);
        assert_eq!(InferenceProfile::parse("Quality").unwrap(), InferenceProfile::Quality);
        assert_eq!(InferenceProfile::parse(" FAST ").unwrap(), InferenceProfile::Fast);
        assert_eq!(
            InferenceProfile::parse("aggressive").unwrap(),
            InferenceProfile::Aggressive
        );
        assert!(InferenceProfile::parse("turbo").is_err());
        assert!(InferenceProfile::parse("lossy").is_err());

        // Retired backend names MUST fail loudly (Rule #2 — never silently ignore!).
        for &retired in RETIRED_ATTENTION_BACKENDS {
            let err = AttentionBackend::parse(retired)
                .expect_err("retired attention backend must fail loudly");
            assert!(
                err.to_string().contains("retired"),
                "expected 'retired' in error for {retired}: {err}"
            );
            let underscore = retired.replace('-', "_");
            assert!(
                AttentionBackend::parse(&underscore).is_err(),
                "underscore alias {underscore} of retired key must also fail loudly"
            );
        }
        assert!(AttentionBackend::parse("unknown-backend").is_err());

        // Valid backend parsing (one canonical pin value per backend, no aliases)
        assert_eq!(AttentionBackend::parse("auto").unwrap(), AttentionBackend::Auto);
        assert_eq!(AttentionBackend::parse("cudnn").unwrap(), AttentionBackend::Cudnn);
        assert_eq!(
            AttentionBackend::parse("flash-attention").unwrap(),
            AttentionBackend::FlashAttention
        );
        assert_eq!(AttentionBackend::parse("fp16-accum").unwrap(), AttentionBackend::Fp16Accum);
        assert_eq!(AttentionBackend::parse("int8-mma").unwrap(), AttentionBackend::Int8Mma);
        assert_eq!(
            AttentionBackend::parse("int8-fp8-wgmma").unwrap(),
            AttentionBackend::Int8Fp8Wgmma
        );
        assert_eq!(AttentionBackend::parse("fp8-tcgen05").unwrap(), AttentionBackend::Fp8Tcgen05);
        assert_eq!(
            AttentionBackend::parse("block-sparse-int8-mma").unwrap(),
            AttentionBackend::BlockSparseInt8Mma
        );
        assert_eq!(
            AttentionBackend::parse("block-sparse-int8-fp8-wgmma").unwrap(),
            AttentionBackend::BlockSparseInt8Fp8Wgmma
        );
        assert_eq!(
            AttentionBackend::parse("block-sparse-fp8-tcgen05").unwrap(),
            AttentionBackend::BlockSparseFp8Tcgen05
        );
        // Deleted 4-bit backends (`attn4` / `int4`) must fail loudly as retired.
        for deleted in ["attn4", "int4"] {
            assert!(
                AttentionBackend::parse(deleted)
                    .unwrap_err()
                    .to_string()
                    .contains("retired"),
                "deleted backend {deleted:?} must fail loudly as retired"
            );
        }
        // Legacy aliases must be refused loudly (xs-257: one value each, no aliases).
        for legacy in [
            "cudnn9",
            "fa2",
            "flash-attn2",
            "int8-dense",
            "int8",
            "sage2-fp8",
            "sage2",
            "sageattention",
            "fp8-dense",
            "fp8",
            "sol",
            "sol-attn",
            "sol-int8",
            "sol-wgmma",
            "sol-sage2",
            "sol-fp8",
        ] {
            assert!(
                AttentionBackend::parse(legacy).is_err(),
                "legacy alias {legacy:?} must be refused"
            );
        }
        assert!(
            AttentionBackend::parse("sage3")
                .unwrap_err()
                .to_string()
                .contains("retired")
        );
        assert!(
            AttentionBackend::parse("sageattention3")
                .unwrap_err()
                .to_string()
                .contains("retired")
        );
    }

    #[test]
    fn attention_table_enforces_zero_4bit_defaults_and_hardware_invariants() {
        // Exhaustive invariant: NO (ModelWorkload, InferenceProfile, SmArch, QuantLane) entry in
        // AttentionTable may EVER resolve to a 4-bit backend, and every resolved
        // backend must validate cleanly on its target SM architecture.
        for &workload in ModelWorkload::ALL {
            for &profile in InferenceProfile::ALL {
                for &arch in SmArch::ALL {
                    for &lane in QuantLane::ALL {
                        let pol = AttentionPolicy::from_table_for_lane(workload, profile, arch, lane);
                        assert!(
                            !pol.backend.is_4bit(),
                            "AttentionTable({workload:?}, {profile:?}, {arch:?}, {lane:?}) must never select 4-bit backend {:?}",
                            pol.backend
                        );
                        assert!(
                            !pol.dense_step_backend.is_4bit(),
                            "AttentionTable({workload:?}, {profile:?}, {arch:?}, {lane:?}) must never select 4-bit dense_step_backend {:?}",
                            pol.dense_step_backend
                        );
                        assert!(
                            !pol.exact_backend.is_4bit(),
                            "AttentionTable({workload:?}, {profile:?}, {arch:?}, {lane:?}) must never select 4-bit exact_backend {:?}",
                            pol.exact_backend
                        );
                        pol.backend.validate_for_arch(arch).unwrap_or_else(|e| {
                            panic!("AttentionTable({workload:?}, {profile:?}, {arch:?}, {lane:?}) invalid backend: {e}")
                        });
                        pol.dense_step_backend.validate_for_arch(arch).unwrap_or_else(|e| {
                            panic!("AttentionTable({workload:?}, {profile:?}, {arch:?}, {lane:?}) invalid dense_step_backend: {e}")
                        });
                        pol.exact_backend.validate_for_arch(arch).unwrap_or_else(|e| {
                            panic!("AttentionTable({workload:?}, {profile:?}, {arch:?}, {lane:?}) invalid exact_backend: {e}")
                        });

                        assert_eq!(
                            pol.exact_backend, AttentionBackend::Auto,
                            "AttentionTable({workload:?}, {profile:?}, {arch:?}, {lane:?}) exact_backend must default to Auto"
                        );

                        let is_consumer_quant_image_quality = matches!(workload, ModelWorkload::ImageDit)
                            && matches!(profile, InferenceProfile::Quality)
                            && matches!(ArchClass::from_sm_arch(arch), ArchClass::MmaSync)
                            && lane.is_quantized();

                        for (layer_idx, step_idx, total_steps, live_tokens, prefix, exact, dense) in [
                            (0usize, 0usize, 8usize, 1024usize, 0usize, false, false),
                            (0, 6, 8, 48_000, 1000, false, true),
                            (1, 6, 8, 48_000, 1000, false, true),
                            (5, 0, 8, 1024, 0, false, false),
                            (5, 2, 8, 48_000, 1000, false, false),
                            (5, 6, 8, 48_000, 1000, false, false),
                            (5, 10, 30, 99_000, 1000, false, false),
                            (45, 6, 8, 48_000, 1000, true, false),
                        ] {
                            let eff = pol
                                .effective_backend_with_dense(
                                    arch,
                                    layer_idx,
                                    step_idx,
                                    total_steps,
                                    live_tokens,
                                    prefix,
                                    exact,
                                    dense,
                                )
                                .unwrap_or_else(|e| {
                                    panic!("effective_backend failed for ({workload:?}, {profile:?}, {arch:?}, {lane:?}): {e}")
                                });
                            assert!(
                                !eff.is_4bit(),
                                "effective_backend resolved to 4-bit {eff:?} for ({workload:?}, {profile:?}, {arch:?}, {lane:?})"
                            );
                            assert_ne!(
                                eff, AttentionBackend::Fp16Accum,
                                "default AttentionTable must never auto-select Fp16Accum for ({workload:?}, {profile:?}, {arch:?}, {lane:?})"
                            );
                            eff.validate_for_arch(arch).unwrap();

                            // VAEs/decoders and InferenceProfile::Exact are ALWAYS 16-bit lossless Auto/cuDNN,
                            // as is Quality everywhere EXCEPT consumer mma.sync quantized image DiTs.
                            if matches!(workload, ModelWorkload::VaeOrDecoder)
                                || matches!(profile, InferenceProfile::Exact)
                                || (matches!(profile, InferenceProfile::Quality)
                                    && !is_consumer_quant_image_quality)
                            {
                                assert_eq!(eff, AttentionBackend::Auto);
                                assert!(!eff.is_lossy());
                            }
                            if is_consumer_quant_image_quality {
                                let expected = if exact
                                    || layer_idx == 0
                                    || live_tokens < IMAGE_QUANTIZED_DENSE_MIN_SEQ_LEN
                                {
                                    AttentionBackend::Auto
                                } else {
                                    AttentionBackend::Int8Mma
                                };
                                assert_eq!(
                                    eff, expected,
                                    "consumer quantized ImageDit Quality mismatch for ({arch:?}, {lane:?}, layer={layer_idx}, tokens={live_tokens}, exact={exact})"
                                );
                            }
                            // B300 (Sm103) NEVER resolves to any INT8 or Hopper WGMMA backend.
                            if arch == SmArch::Sm103 {
                                assert!(!matches!(
                                    eff,
                                    AttentionBackend::Int8Mma
                                        | AttentionBackend::BlockSparseInt8Mma
                                        | AttentionBackend::Int8Fp8Wgmma
                                        | AttentionBackend::BlockSparseInt8Fp8Wgmma
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn attention_policy_sol_schedules_prefix_cutoff_outliers_and_arch_guards() {
        // 1. Exact & BF16 Quality profiles are strictly 100% lossless dense on every arch.
        for arch in [SmArch::Sm89, SmArch::Sm90, SmArch::Sm100, SmArch::Sm103, SmArch::Sm120] {
            let q = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Quality, arch);
            assert_eq!(q.backend, AttentionBackend::Auto);
            assert!(!q.is_sparse_call(10, 6, 8, 10000, 100, false));
        }

        // 2. H3 Turbo 4+4 (`Fast`) & 2+6 (`Aggressive`), Regular 10+20 (`Fast`), Regenerate (`1+rest` / `0+all tau=1.75`).
        //    Per `official.py:165-170`: blocks 0 & 1 are always dense (never sparse); on consumer
        //    `MmaSync`, blocks 0 & 1 run dense `Int8Mma`, while outlier-key blocks (45/48/49 with
        //    `is_exact_layer=true`) stay 16-bit exact `Auto`.
        let turbo_fast = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm89);
        assert_eq!(turbo_fast.backend, AttentionBackend::BlockSparseInt8Mma);
        assert_eq!(turbo_fast.dense_step_backend, AttentionBackend::Int8Mma);
        assert_eq!(turbo_fast.dense_layers, vec![0, 1]);
        assert!(turbo_fast.outlier_layers.is_empty());
        assert_eq!(turbo_fast.dense_first_steps, 4);
        assert_eq!(turbo_fast.tau, 1.0);
        assert!(!turbo_fast.is_sparse_call(5, 3, 8, 10000, 1000, false)); // step 3 < 4 -> dense
        assert!(turbo_fast.is_sparse_call(5, 4, 8, 10000, 1000, false)); // step 4 >= 4 -> sparse
        assert!(!turbo_fast.is_sparse_call(0, 4, 8, 10000, 1000, false)); // block 0 -> dense (never sparse)
        assert!(!turbo_fast.is_sparse_call(1, 4, 8, 10000, 1000, false)); // block 1 -> dense (never sparse)
        assert!(!turbo_fast.is_sparse_call(45, 4, 8, 10000, 1000, true)); // outlier layer -> exact
        assert_eq!(
            turbo_fast
                .effective_backend_with_dense(SmArch::Sm89, 0, 4, 8, 10000, 1000, false, true)
                .unwrap(),
            AttentionBackend::Int8Mma
        );
        assert_eq!(
            turbo_fast
                .effective_backend_with_dense(SmArch::Sm89, 1, 4, 8, 10000, 1000, false, true)
                .unwrap(),
            AttentionBackend::Int8Mma
        );
        assert_eq!(
            turbo_fast
                .effective_backend_with_dense(SmArch::Sm89, 45, 4, 8, 10000, 1000, true, false)
                .unwrap(),
            AttentionBackend::Auto
        );

        let turbo_agg = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Aggressive, SmArch::Sm89);
        assert_eq!(turbo_agg.dense_first_steps, 2);
        assert!(!turbo_agg.is_sparse_call(5, 1, 8, 10000, 1000, false));
        assert!(turbo_agg.is_sparse_call(5, 2, 8, 10000, 1000, false));
        assert_eq!(
            turbo_agg
                .effective_backend(SmArch::Sm89, 5, 1, 8, 10000, 1000, false)
                .unwrap(),
            AttentionBackend::Int8Mma
        );

        let reg_fast_4090 = AttentionPolicy::from_table(ModelWorkload::H3Regular, InferenceProfile::Fast, SmArch::Sm89);
        assert_eq!(reg_fast_4090.dense_first_steps, 10);
        assert_eq!(reg_fast_4090.min_seq_len, 0);
        assert!(!reg_fast_4090.is_sparse_call(5, 9, 30, 10000, 1000, false));
        assert!(reg_fast_4090.is_sparse_call(5, 10, 30, 10000, 1000, false));

        // On Hopper Sm90, native WGMMA block-sparse (`BlockSparseInt8Fp8Wgmma`) engages above
        // `H3_DATACENTER_MIN_SOL_SEQ_LEN` (`16,384` tokens), while dense warmup steps, blocks 0 & 1
        // (`dense_layers`), and short sequences route to `Cudnn` BF16 (measured 37.4s/step vs
        // 44.6s/step for `Int8Fp8Wgmma` on H100 — already exact 16-bit BF16, so `outlier_layers`
        // is empty), and auto-detected outlier-key blocks (45/48/49) stay on 16-bit lossless `Auto`.
        let turbo_h100 = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm90);
        assert_eq!(turbo_h100.backend, AttentionBackend::BlockSparseInt8Fp8Wgmma);
        assert_eq!(turbo_h100.dense_step_backend, AttentionBackend::Cudnn);
        assert_eq!(turbo_h100.dense_layers, vec![0, 1]);
        assert!(turbo_h100.outlier_layers.is_empty());
        assert_eq!(turbo_h100.min_seq_len, H3_DATACENTER_MIN_SOL_SEQ_LEN);
        assert_eq!(
            turbo_h100
                .effective_backend(SmArch::Sm90, 5, 2, 8, 33_000, 1000, false)
                .unwrap(),
            AttentionBackend::Cudnn
        );
        assert_eq!(
            turbo_h100
                .effective_backend(SmArch::Sm90, 5, 4, 8, 8_192, 512, false)
                .unwrap(),
            AttentionBackend::Cudnn
        );
        for seq_len in [16_384usize, 33_000, 99_000] {
            assert!(turbo_h100.is_sparse_call(5, 4, 8, seq_len, 1000, false));
            assert_eq!(
                turbo_h100
                    .effective_backend(SmArch::Sm90, 5, 4, 8, seq_len, 1000, false)
                    .unwrap(),
                AttentionBackend::BlockSparseInt8Fp8Wgmma
            );
        }
        assert_eq!(
            turbo_h100
                .effective_backend_with_dense(SmArch::Sm90, 0, 4, 8, 99_000, 1000, false, true)
                .unwrap(),
            AttentionBackend::Cudnn
        );
        assert_eq!(
            turbo_h100
                .effective_backend_with_dense(SmArch::Sm90, 1, 4, 8, 99_000, 1000, false, true)
                .unwrap(),
            AttentionBackend::Cudnn
        );

        // Explicit block-sparse pin on H100 clears `min_seq_len` to 0.
        let h100_pinned_sol = turbo_h100
            .with_validated_backend(AttentionBackend::BlockSparseInt8Fp8Wgmma, SmArch::Sm90)
            .unwrap();
        assert_eq!(h100_pinned_sol.min_seq_len, 0);
        assert!(h100_pinned_sol.is_sparse_call(5, 4, 8, 4_096, 256, false));

        // On Datacenter Blackwell Sm100 / Sm103 (`cr-387`), native `tcgen05` `BlockSparseFp8Tcgen05`
        // engages above `H3_DATACENTER_MIN_SOL_SEQ_LEN`, while dense warmup steps, blocks 0 & 1
        // (`dense_layers`), and short sequences route to `Cudnn` BF16 (matching Hopper #4772 —
        // already exact 16-bit BF16, so `outlier_layers` is empty), and outlier-key layers stay exact `Auto`.
        for arch in [SmArch::Sm100, SmArch::Sm103] {
            let pol = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, arch);
            assert_eq!(pol.backend, AttentionBackend::BlockSparseFp8Tcgen05);
            assert_eq!(pol.dense_step_backend, AttentionBackend::Cudnn);
            assert_eq!(pol.dense_layers, vec![0, 1]);
            assert!(pol.outlier_layers.is_empty());
            assert_eq!(pol.min_seq_len, H3_DATACENTER_MIN_SOL_SEQ_LEN);
            assert_eq!(
                pol.effective_backend(arch, 5, 2, 8, 99_000, 1000, false)
                    .unwrap(),
                AttentionBackend::Cudnn
            );
            assert_eq!(
                pol.effective_backend(arch, 5, 4, 8, 99_000, 1000, false)
                    .unwrap(),
                AttentionBackend::BlockSparseFp8Tcgen05
            );
            assert_eq!(
                pol.effective_backend_with_dense(arch, 0, 4, 8, 99_000, 1000, false, true)
                    .unwrap(),
                AttentionBackend::Cudnn
            );
            assert_eq!(
                pol.effective_backend_with_dense(arch, 1, 4, 8, 99_000, 1000, false, true)
                    .unwrap(),
                AttentionBackend::Cudnn
            );
        }

        // Legacy AttentionPolicy JSON using `min_sol_seq_len` alias deserializes cleanly.
        let legacy_json = r#"{"profile":"fast","backend":"block_sparse_int8_mma","exact_backend":"auto","dense_first_steps":4,"dense_last_steps":0,"outlier_layers":[0,1],"protected_prefix":0,"tau":1.0,"sol_block_size":64,"min_sol_seq_len":0}"#;
        let legacy_pol: AttentionPolicy = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy_pol.min_seq_len, 0);
        assert!(legacy_pol.dense_layers.is_empty());

        let regen_fast = AttentionPolicy::from_table(ModelWorkload::H3Regenerate, InferenceProfile::Fast, SmArch::Sm120);
        assert_eq!(regen_fast.dense_first_steps, 1);
        assert_eq!(regen_fast.tau, 1.0);
        let regen_agg = AttentionPolicy::from_table(ModelWorkload::H3Regenerate, InferenceProfile::Aggressive, SmArch::Sm120);
        assert_eq!(regen_agg.dense_first_steps, 0);
        assert_eq!(regen_agg.tau, 1.75);

        // 3. Prefix-heavy cutoff: 2*(2*N*P - P^2) < N^2 <=> P/N < 1 - 1/sqrt(2) ~= 29.2893%.
        assert!(!AttentionPolicy::is_prefix_heavy(10000, 2928)); // 29.28% -> sparse allowed
        assert!(AttentionPolicy::is_prefix_heavy(10000, 2929)); // 29.29% -> prefix-heavy -> dense!
        assert!(turbo_fast.is_sparse_call(5, 4, 8, 10000, 2928, false));
        assert!(!turbo_fast.is_sparse_call(5, 4, 8, 10000, 2929, false));

        // 4. KEY_GAIN_CREST = 3.0 outlier-key detection (catches H3 blocks 45, 48, 49).
        assert_eq!(KEY_GAIN_CREST, 3.0);
        let normal_weights = vec![1.0f32; 128];
        assert!(!has_outlier_key_gain(&normal_weights));
        let mut h3_blk45_weights = vec![1.0f32; 128];
        h3_blk45_weights[17] = 6.0; // crest ~= 5.33 >= 3.0
        assert!(has_outlier_key_gain(&h3_blk45_weights));
        assert!(!has_outlier_key_gain(&[]));

        // 5. Arch validation: Sm103 refuses INT8 & WGMMA; Int8Fp8Wgmma/BlockSparseInt8Fp8Wgmma require Sm90;
        //    Fp8Tcgen05/BlockSparseFp8Tcgen05 require Blackwell tcgen05 (Sm100/Sm103).
        assert!(AttentionBackend::Int8Mma.validate_for_arch(SmArch::Sm89).is_ok());
        assert!(AttentionBackend::BlockSparseInt8Mma.validate_for_arch(SmArch::Sm89).is_ok());
        assert!(AttentionBackend::Int8Mma.validate_for_arch(SmArch::Sm103).is_err());
        assert!(AttentionBackend::BlockSparseInt8Mma.validate_for_arch(SmArch::Sm103).is_err());
        assert!(AttentionBackend::Int8Fp8Wgmma.validate_for_arch(SmArch::Sm90).is_ok());
        assert!(AttentionBackend::Int8Fp8Wgmma.validate_for_arch(SmArch::Sm89).is_err());
        assert!(AttentionBackend::BlockSparseInt8Fp8Wgmma.validate_for_arch(SmArch::Sm90).is_ok());
        assert!(AttentionBackend::BlockSparseInt8Fp8Wgmma.validate_for_arch(SmArch::Sm100).is_err());
        assert!(AttentionBackend::Fp8Tcgen05.validate_for_arch(SmArch::Sm100).is_ok());
        assert!(AttentionBackend::Fp8Tcgen05.validate_for_arch(SmArch::Sm103).is_ok());
        assert!(AttentionBackend::Fp8Tcgen05.validate_for_arch(SmArch::Sm89).is_err());
        assert!(AttentionBackend::Fp8Tcgen05.validate_for_arch(SmArch::Sm90).is_err());
        assert!(AttentionBackend::Fp8Tcgen05.validate_for_arch(SmArch::Sm120).is_err());
        assert!(AttentionBackend::BlockSparseFp8Tcgen05.validate_for_arch(SmArch::Sm100).is_ok());
        assert!(AttentionBackend::BlockSparseFp8Tcgen05.validate_for_arch(SmArch::Sm103).is_ok());
        assert!(AttentionBackend::BlockSparseFp8Tcgen05.validate_for_arch(SmArch::Sm89).is_err());
        assert!(AttentionBackend::BlockSparseFp8Tcgen05.validate_for_arch(SmArch::Sm120).is_err());

        // 6. Banked ImageDiT policy:
        //    - Under `Fast`/`Aggressive`: block 0 exact, seq_len >= 2048 uses per-ArchClass dense
        //      (`Cudnn` on Hopper until FA3-class 8-bit beats it; strictly zero 4-bit!).
        //    - Under default `Quality` (Owner decision 2026-12-17): consumer `MmaSync` quantized lanes
        //      (`Int8ConvRot`/`Fp8Rowwise`/`Nvfp4`...) use `Int8Mma` (`seq_len >= 2048`, block 0 exact),
        //      while `--lane bf16`/`fp16`, `Exact`, and datacenter `Wgmma`/`Tcgen05` stay exact 16-bit `Auto`.
        for (arch, expected_dense) in [
            (SmArch::Sm80, AttentionBackend::Int8Mma),
            (SmArch::Sm86, AttentionBackend::Int8Mma),
            (SmArch::Sm89, AttentionBackend::Int8Mma),
            (SmArch::Sm120, AttentionBackend::Int8Mma),
            (SmArch::Sm121, AttentionBackend::Int8Mma),
            (SmArch::Sm90, AttentionBackend::Cudnn),
            (SmArch::Sm100, AttentionBackend::Cudnn),
            (SmArch::Sm103, AttentionBackend::Cudnn),
        ] {
            for profile in [InferenceProfile::Fast, InferenceProfile::Aggressive] {
                let img = AttentionPolicy::from_table(ModelWorkload::ImageDit, profile, arch);
                assert_eq!(img.min_seq_len, IMAGE_QUANTIZED_DENSE_MIN_SEQ_LEN);
                assert_eq!(img.exact_backend, AttentionBackend::Auto);
                // Block 0 is always 16-bit FP32-accumulate exact (`Auto`/cuDNN).
                assert_eq!(
                    img.effective_backend(arch, 0, 0, 8, 4096, 0, false).unwrap(),
                    AttentionBackend::Auto
                );
                // Short sequences (< 2048) stay 16-bit FP32-accumulate (`Auto` for lossy backends, `Cudnn` on Sm90/100/103).
                let short_eff = img.effective_backend(arch, 1, 0, 8, 1024, 0, false).unwrap();
                assert!(
                    !short_eff.is_lossy(),
                    "short sequence (< 2048) must stay 16-bit lossless on {arch:?}, got {short_eff:?}"
                );
                if expected_dense.is_lossy() {
                    assert_eq!(short_eff, AttentionBackend::Auto);
                } else {
                    assert_eq!(short_eff, expected_dense);
                }
                // Long sequences (>= 2048) use per-ArchClass dense (never 4-bit!).
                assert_eq!(
                    img.effective_backend(arch, 1, 0, 8, 4096, 0, false).unwrap(),
                    expected_dense
                );
            }

            // Quality + BF16 is ALWAYS exact 16-bit Auto/cuDNN on every arch.
            let q_bf16 = AttentionPolicy::from_table_for_lane(
                ModelWorkload::ImageDit,
                InferenceProfile::Quality,
                arch,
                QuantLane::Bf16,
            );
            assert_eq!(q_bf16.backend, AttentionBackend::Auto);
            assert_eq!(q_bf16.exact_backend, AttentionBackend::Auto);
            assert_eq!(
                q_bf16.effective_backend(arch, 1, 0, 8, 4096, 0, false).unwrap(),
                AttentionBackend::Auto
            );

            // Quality + quantized lanes: Int8Mma on consumer MmaSync, exact Auto on datacenter.
            for q_lane in [QuantLane::Int8ConvRot, QuantLane::Fp8Rowwise, QuantLane::Nvfp4] {
                let q_pol = AttentionPolicy::from_table_for_lane(
                    ModelWorkload::ImageDit,
                    InferenceProfile::Quality,
                    arch,
                    q_lane,
                );
                assert_eq!(q_pol.exact_backend, AttentionBackend::Auto);
                if matches!(ArchClass::from_sm_arch(arch), ArchClass::MmaSync) {
                    assert_eq!(q_pol.backend, AttentionBackend::Int8Mma);
                    assert_eq!(q_pol.min_seq_len, IMAGE_QUANTIZED_DENSE_MIN_SEQ_LEN);
                    assert_eq!(q_pol.outlier_layers, vec![0]);
                    assert_eq!(
                        q_pol.effective_backend(arch, 0, 0, 8, 4096, 0, false).unwrap(),
                        AttentionBackend::Auto
                    );
                    assert_eq!(
                        q_pol.effective_backend(arch, 1, 0, 8, 1024, 0, false).unwrap(),
                        AttentionBackend::Auto
                    );
                    assert_eq!(
                        q_pol.effective_backend(arch, 1, 0, 8, 4096, 0, false).unwrap(),
                        AttentionBackend::Int8Mma
                    );
                    assert_eq!(
                        q_pol.effective_backend(arch, 1, 0, 8, 16384, 0, false).unwrap(),
                        AttentionBackend::Int8Mma
                    );
                } else {
                    assert_eq!(q_pol.backend, AttentionBackend::Auto);
                    assert_eq!(
                        q_pol.effective_backend(arch, 1, 0, 8, 16384, 0, false).unwrap(),
                        AttentionBackend::Auto
                    );
                }

                // InferenceProfile::Exact is ALWAYS 16-bit lossless Auto/cuDNN even on consumer quantized lanes.
                let exact_pol = AttentionPolicy::from_table_for_lane(
                    ModelWorkload::ImageDit,
                    InferenceProfile::Exact,
                    arch,
                    q_lane,
                );
                assert_eq!(exact_pol.backend, AttentionBackend::Auto);
                assert_eq!(exact_pol.exact_backend, AttentionBackend::Auto);
                assert_eq!(
                    exact_pol.effective_backend(arch, 1, 0, 8, 16384, 0, false).unwrap(),
                    AttentionBackend::Auto
                );
            }
        }

        // 7. Hybrid 8-bit Dense + Block-Sparse under Fast on sm_120: dense steps 0..4 and always-dense
        //    blocks 0/1 route to `Int8Mma`, steps 4..8 on blocks >= 2 route to `BlockSparseInt8Mma`, and
        //    outlier-key blocks (`is_exact_layer=true`, e.g. blocks 45/48/49) stay FP32-accum `Auto`.
        let h3_fast_5090 = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm120);
        assert_eq!(h3_fast_5090.exact_backend, AttentionBackend::Auto);
        assert_eq!(
            h3_fast_5090
                .effective_backend(SmArch::Sm120, 5, 2, 8, 48000, 1000, false)
                .unwrap(),
            AttentionBackend::Int8Mma
        );
        assert_eq!(
            h3_fast_5090
                .effective_backend(SmArch::Sm120, 5, 4, 8, 48000, 1000, false)
                .unwrap(),
            AttentionBackend::BlockSparseInt8Mma
        );
        assert_eq!(
            h3_fast_5090
                .effective_backend_with_dense(SmArch::Sm120, 0, 4, 8, 48000, 1000, false, true)
                .unwrap(),
            AttentionBackend::Int8Mma
        );
        assert_eq!(
            h3_fast_5090
                .effective_backend_with_dense(SmArch::Sm120, 1, 4, 8, 48000, 1000, false, true)
                .unwrap(),
            AttentionBackend::Int8Mma
        );
        assert_eq!(
            h3_fast_5090
                .effective_backend_with_dense(SmArch::Sm120, 45, 4, 8, 48000, 1000, true, false)
                .unwrap(),
            AttentionBackend::Auto
        );

        // 8. Explicit non-sparse backend pins clear `dense_first_steps` / `dense_last_steps`
        //    and `min_seq_len` so callers never flip backends mid-denoise, while explicit sparse
        //    pins preserve `dense_first_steps` and clear only `min_seq_len`.
        for dense_pin in [
            AttentionBackend::Auto,
            AttentionBackend::Cudnn,
            AttentionBackend::FlashAttention,
            AttentionBackend::Fp16Accum,
            AttentionBackend::Int8Mma,
        ] {
            let pinned = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm120)
                .with_dense_windows(4, 2)
                .with_validated_backend(dense_pin, SmArch::Sm120)
                .unwrap();
            assert_eq!(pinned.dense_first_steps, 0, "dense pin {dense_pin:?} must clear dense_first_steps");
            assert_eq!(pinned.dense_last_steps, 0, "dense pin {dense_pin:?} must clear dense_last_steps");
            assert_eq!(pinned.min_seq_len, 0, "dense pin {dense_pin:?} must clear min_seq_len");
            for step in 0..8 {
                assert_eq!(
                    pinned
                        .effective_backend(SmArch::Sm120, 5, step, 8, 48000, 1000, false)
                        .unwrap(),
                    dense_pin,
                    "dense pin {dense_pin:?} must not flip mid-denoise at step {step}"
                );
            }
            // Exact outlier layers (`is_exact_layer=true`, e.g. blocks 45/48/49) honor explicit
            // 16-bit pins (`Auto`/`Cudnn`/`FlashAttention`/`Fp16Accum`) and stay `Auto` under
            // lossy pins (`Int8Mma`).
            let expected_exact_for_pin = if dense_pin.is_lossy() {
                AttentionBackend::Auto
            } else {
                dense_pin
            };
            assert_eq!(
                pinned
                    .effective_backend(SmArch::Sm120, 45, 0, 8, 48000, 1000, true)
                    .unwrap(),
                expected_exact_for_pin
            );
        }
        let sparse_pin_turbo = AttentionPolicy::from_table(ModelWorkload::H3Turbo, InferenceProfile::Fast, SmArch::Sm120)
            .with_validated_backend(AttentionBackend::BlockSparseInt8Mma, SmArch::Sm120)
            .unwrap();
        assert_eq!(sparse_pin_turbo.dense_first_steps, 4);
        assert_eq!(sparse_pin_turbo.exact_backend, AttentionBackend::Auto);
        let sparse_pin_reg = AttentionPolicy::from_table(ModelWorkload::H3Regular, InferenceProfile::Fast, SmArch::Sm90)
            .with_validated_backend(AttentionBackend::BlockSparseInt8Fp8Wgmma, SmArch::Sm90)
            .unwrap();
        assert_eq!(sparse_pin_reg.dense_first_steps, 10);
        assert_eq!(sparse_pin_reg.min_seq_len, 0);
        assert_eq!(sparse_pin_reg.exact_backend, AttentionBackend::Auto);
    }

    #[test]
    fn attention_table_defaults_stay_fp32_accum_auto_and_fp16_accum_is_explicit_opt_in() {
        // Default `Quality` (and `Fast`/`Aggressive`/`Exact`) on sm_86/sm_89/sm_120/sm_121 must
        // ALWAYS resolve protected/exact/block-0/short-seq attention to FP32-accumulate `Auto`,
        // NEVER `Fp16Accum` (reverts #5092).
        for arch in [SmArch::Sm86, SmArch::Sm89, SmArch::Sm120, SmArch::Sm121] {
            for &workload in ModelWorkload::ALL {
                for &profile in InferenceProfile::ALL {
                    for &lane in QuantLane::ALL {
                        let entry = AttentionTable::lookup_for_arch(workload, profile, arch, lane);
                        let pol = AttentionPolicy::from_table_for_lane(workload, profile, arch, lane);
                        assert_eq!((entry.exact_backend, pol.exact_backend), (AttentionBackend::Auto, AttentionBackend::Auto));
                        // Protected/exact blocks (e.g. H3 blocks 0/1/45/48/49 & refiners) stay Auto.
                        for layer in [0usize, 1, 45, 48, 49] {
                            let eff = pol.effective_backend(arch, layer, 4, 8, 48_000, 1000, true).unwrap();
                            assert_eq!(eff, AttentionBackend::Auto);
                        }
                    }
                }
            }
            // Default Quality on ImageDiT (BF16 & quantized): block 0 and short seqs (<2048) stay Auto.
            for lane in [QuantLane::Bf16, QuantLane::Int8ConvRot, QuantLane::Fp8Rowwise, QuantLane::Nvfp4] {
                let img_q = AttentionPolicy::from_table_for_lane(ModelWorkload::ImageDit, InferenceProfile::Quality, arch, lane);
                assert_eq!(img_q.effective_backend(arch, 0, 0, 8, 4096, 0, false).unwrap(), AttentionBackend::Auto);
                assert_eq!(img_q.effective_backend(arch, 1, 0, 8, 1024, 0, false).unwrap(), AttentionBackend::Auto);
                assert_eq!(img_q.effective_backend(arch, 5, 0, 8, 4096, 0, true).unwrap(), AttentionBackend::Auto);
            }
            // Explicit opt-in pin (`with_validated_backend(AttentionBackend::Fp16Accum, arch)`) still
            // routes regular, exact, block-0, and short-seq calls to `Fp16Accum`.
            let pinned = AttentionPolicy::from_table_for_lane(
                ModelWorkload::ImageDit,
                InferenceProfile::Quality,
                arch,
                QuantLane::Int8ConvRot,
            )
            .with_validated_backend(AttentionBackend::Fp16Accum, arch)
            .unwrap();
            assert_eq!((pinned.backend, pinned.exact_backend, pinned.explicit_backend, pinned.min_seq_len), (AttentionBackend::Fp16Accum, AttentionBackend::Fp16Accum, true, 0));
            assert_eq!(pinned.effective_backend(arch, 0, 0, 8, 4096, 0, false).unwrap(), AttentionBackend::Fp16Accum);
            assert_eq!(pinned.effective_backend(arch, 1, 0, 8, 1024, 0, false).unwrap(), AttentionBackend::Fp16Accum);
            assert_eq!(pinned.effective_backend(arch, 45, 4, 8, 48_000, 1000, true).unwrap(), AttentionBackend::Fp16Accum);
        }
        // Datacenter GPUs (Sm80/Sm90/Sm100/Sm103) stay Auto everywhere and refuse explicit Fp16Accum pins.
        for arch in [SmArch::Sm80, SmArch::Sm90, SmArch::Sm100, SmArch::Sm103] {
            let pol = AttentionPolicy::from_table_for_lane(ModelWorkload::H3Turbo, InferenceProfile::Quality, arch, QuantLane::Int8ConvRot);
            assert_eq!(pol.exact_backend, AttentionBackend::Auto);
            assert!(pol.with_validated_backend(AttentionBackend::Fp16Accum, arch).is_err());
        }
    }

    fn make_test_lora_set(
        name: &str,
        modules: &[&str],
        strength: f32,
        with_dora: bool,
    ) -> Arc<LoraSet> {
        let format = if with_dora {
            LoraFormat::Dora
        } else {
            LoraFormat::StandardLora
        };
        let layers: Vec<LoraLayerDelta> = modules
            .iter()
            .map(|&m| {
                LoraLayerDelta::new(
                    m,
                    2,
                    2,
                    1,
                    1.0,
                    vec![0.1, -0.2],
                    vec![0.3, 0.4],
                    with_dora.then(|| vec![1.0, 1.0]),
                    format,
                )
                .unwrap()
            })
            .collect();
        Arc::new(
            LoraSet::empty()
                .with_adapter(LoraAdapter::from_layers(name, format, strength, layers)),
        )
    }

    #[test]
    fn baked_lora_tracker_prefers_zero_drift_selective_host_ram_dma() {
        let mut tracker = BakedLoraTracker::default();
        assert_eq!(
            tracker.max_in_place_unbake_cycles(),
            DEFAULT_MAX_IN_PLACE_UNBAKE_CYCLES
        );
        assert!(tracker.plan_revert(true).is_none());

        let available = [
            "blk.0.attn.qkv",
            "blk.0.attn.out",
            "blk.0.mlp.fc1",
            "blk.0.mlp.fc2",
        ];
        let attn_only = make_test_lora_set(
            "attn_lora",
            &["blk.0.attn.qkv", "blk.0.attn.out", "blk.99.missing"],
            1.0,
            false,
        );

        // Over 20 swaps with clean base resident in host RAM: always selective host-RAM DMA of
        // ONLY the 2 touched attention layers (never the untouched MLP layers), 0 drift forever.
        for _ in 0..20 {
            let touched = tracker
                .record_bake(Arc::clone(&attn_only), &available)
                .unwrap();
            assert_eq!(touched, vec!["blk.0.attn.out", "blk.0.attn.qkv"]);
            let plan = tracker.plan_revert(true).expect("active revert plan");
            assert_eq!(plan.strategy, LoraRevertStrategy::SelectiveHostRamDma);
            assert_eq!(
                plan.touched_modules,
                vec!["blk.0.attn.out", "blk.0.attn.qkv"]
            );
            assert_eq!(plan.cycles_after_revert, 0);
            tracker.commit_revert(plan.strategy);
            assert_eq!(tracker.consecutive_in_place_unbakes(), 0);
        }
        assert_eq!(tracker.stats().host_ram_restores, 20);
        assert_eq!(tracker.stats().in_place_unbakes, 0);
        assert_eq!(tracker.stats().nvme_clean_refreshes, 0);
    }

    #[test]
    fn baked_lora_tracker_caps_evicted_in_place_unbakes_and_forces_selective_nvme_refresh() {
        let mut tracker = BakedLoraTracker::default();
        let lora = make_test_lora_set("style_lora", &["blk.0.qkv", "blk.1.qkv"], 0.8, false);

        // First 8 evicted reverts use fast in-place unbake (`cycles 1..=8`).
        for expected_cycle in 1..=DEFAULT_MAX_IN_PLACE_UNBAKE_CYCLES {
            let touched = tracker.record_bake(Arc::clone(&lora), &[]).unwrap();
            assert_eq!(touched, vec!["blk.0.qkv", "blk.1.qkv"]);
            let plan = tracker.plan_revert(false).expect("active revert plan");
            assert_eq!(plan.strategy, LoraRevertStrategy::InPlaceUnbake);
            assert_eq!(plan.touched_modules, vec!["blk.0.qkv", "blk.1.qkv"]);
            assert_eq!(plan.cycles_after_revert, expected_cycle);
            tracker.commit_revert(plan.strategy);
            assert_eq!(tracker.consecutive_in_place_unbakes(), expected_cycle);
        }

        // 9th evicted revert hits the cap (8 >= 8) and MUST force a clean selective NVMe reload
        // of only the touched tensors, resetting consecutive_in_place_unbakes back to 0.
        tracker.record_bake(Arc::clone(&lora), &[]).unwrap();
        let refresh_plan = tracker.plan_revert(false).expect("refresh plan");
        assert_eq!(
            refresh_plan.strategy,
            LoraRevertStrategy::SelectiveNvmeReload
        );
        assert_eq!(refresh_plan.touched_modules, vec!["blk.0.qkv", "blk.1.qkv"]);
        assert_eq!(refresh_plan.cycles_after_revert, 0);
        tracker.commit_revert(refresh_plan.strategy);
        assert_eq!(tracker.consecutive_in_place_unbakes(), 0);

        // Next evicted revert resumes fast in-place unbake from cycle 1.
        tracker.record_bake(Arc::clone(&lora), &[]).unwrap();
        let resumed = tracker.plan_revert(false).expect("resumed plan");
        assert_eq!(resumed.strategy, LoraRevertStrategy::InPlaceUnbake);
        assert_eq!(resumed.cycles_after_revert, 1);
        tracker.commit_revert(resumed.strategy);

        assert_eq!(tracker.stats().in_place_unbakes, 9);
        assert_eq!(tracker.stats().nvme_clean_refreshes, 1);
    }

    #[test]
    fn baked_lora_tracker_refuses_in_place_unbake_for_dora_zero_cap_and_double_bake() {
        let mut tracker = BakedLoraTracker::default();
        let dora = make_test_lora_set("dora_lora", &["blk.0.qkv"], 1.0, true);

        // DoRA with evicted host RAM MUST force SelectiveNvmeReload even at cycle 0.
        tracker.record_bake(Arc::clone(&dora), &[]).unwrap();
        // Recording a second bake before reverting must fail loudly.
        assert!(tracker.record_bake(Arc::clone(&dora), &[]).is_err());

        let plan = tracker.plan_revert(false).expect("dora revert plan");
        assert_eq!(plan.strategy, LoraRevertStrategy::SelectiveNvmeReload);
        assert_eq!(plan.cycles_after_revert, 0);
        tracker.commit_revert(plan.strategy);

        // Zero-strength LoRA touches nothing -> no active baked state.
        let zero_lora = make_test_lora_set("noop", &["blk.0.qkv"], 0.0, false);
        assert!(zero_lora.touched_modules().is_empty());
        assert!(tracker.record_bake(zero_lora, &[]).unwrap().is_empty());
        assert!(tracker.plan_revert(false).is_none());

        // Cap = 0 forbids in-place unbake whenever host RAM is evicted.
        let mut zero_cap = BakedLoraTracker::new(0);
        let std_lora = make_test_lora_set("std", &["blk.0.qkv"], 1.0, false);
        zero_cap.record_bake(std_lora, &[]).unwrap();
        assert_eq!(
            zero_cap.plan_revert(false).unwrap().strategy,
            LoraRevertStrategy::SelectiveNvmeReload
        );

        // Switching across distinct LoRAs unions previously unbaked dirty modules into the
        // forced clean selective NVMe refresh so zero drifted modules are left behind.
        let mut multi = BakedLoraTracker::new(2);
        let lora_a = make_test_lora_set("a", &["blk.0.qkv"], 1.0, false);
        let lora_b = make_test_lora_set("b", &["blk.1.qkv"], 1.0, false);
        let lora_c = make_test_lora_set("c", &["blk.2.qkv"], 1.0, false);

        multi.record_bake(lora_a, &[]).unwrap();
        let p1 = multi.plan_revert(false).unwrap();
        assert_eq!(p1.strategy, LoraRevertStrategy::InPlaceUnbake);
        assert_eq!(p1.touched_modules, vec!["blk.0.qkv"]);
        multi.commit_revert(p1.strategy);

        multi.record_bake(lora_b, &[]).unwrap();
        let p2 = multi.plan_revert(false).unwrap();
        assert_eq!(p2.strategy, LoraRevertStrategy::InPlaceUnbake);
        assert_eq!(p2.touched_modules, vec!["blk.1.qkv"]);
        multi.commit_revert(p2.strategy);

        multi.record_bake(lora_c, &[]).unwrap();
        let p3 = multi.plan_revert(false).unwrap();
        assert_eq!(p3.strategy, LoraRevertStrategy::SelectiveNvmeReload);
        assert_eq!(
            p3.touched_modules,
            vec!["blk.0.qkv", "blk.1.qkv", "blk.2.qkv"]
        );
        assert_eq!(p3.cycles_after_revert, 0);
        multi.commit_revert(p3.strategy);
        assert_eq!(multi.consecutive_in_place_unbakes(), 0);

        // Double-commit when no bake is active MUST be a clean no-op (preserving stats/state).
        let stats_before = multi.stats();
        multi.commit_revert(LoraRevertStrategy::InPlaceUnbake);
        assert_eq!(multi.stats(), stats_before);
        assert_eq!(multi.consecutive_in_place_unbakes(), 0);
    }

    #[test]
    fn baked_lora_tracker_edge_cases_host_dma_union_dora_kohya_nonfinite_and_clean_refresh() {
        // 1. DoRA with clean host-RAM base MUST pick SelectiveHostRamDma (not NVMe reload).
        let mut tracker = BakedLoraTracker::default();
        let dora = make_test_lora_set("dora_host", &["blk.0.qkv"], 1.0, true);
        tracker.record_bake(dora, &[]).unwrap();
        let dora_host_plan = tracker.plan_revert(true).unwrap();
        assert_eq!(
            dora_host_plan.strategy,
            LoraRevertStrategy::SelectiveHostRamDma
        );
        assert_eq!(dora_host_plan.touched_modules, vec!["blk.0.qkv"]);
        tracker.commit_revert(dora_host_plan.strategy);

        // 2. Evicted InPlaceUnbake on LoRA A, then host RAM becomes resident for LoRA B ->
        //    SelectiveHostRamDma unions A + B and resets consecutive_in_place_unbakes to 0.
        let lora_a = make_test_lora_set("a", &["blk.0.qkv"], 1.0, false);
        let lora_b = make_test_lora_set("b", &["blk.1.qkv"], 1.0, false);
        tracker.record_bake(lora_a, &[]).unwrap();
        let p_evicted = tracker.plan_revert(false).unwrap();
        assert_eq!(p_evicted.strategy, LoraRevertStrategy::InPlaceUnbake);
        tracker.commit_revert(p_evicted.strategy);
        assert_eq!(tracker.consecutive_in_place_unbakes(), 1);

        tracker.record_bake(lora_b, &[]).unwrap();
        let p_host = tracker.plan_revert(true).unwrap();
        assert_eq!(p_host.strategy, LoraRevertStrategy::SelectiveHostRamDma);
        assert_eq!(p_host.touched_modules, vec!["blk.0.qkv", "blk.1.qkv"]);
        assert_eq!(p_host.cycles_after_revert, 0);
        tracker.commit_revert(p_host.strategy);
        assert_eq!(tracker.consecutive_in_place_unbakes(), 0);

        // 3. `record_clean_base_refresh()` clears active bake, dirty modules, and cycle count
        //    while preserving cumulative stats.
        let lora_c = make_test_lora_set("c", &["blk.2.qkv"], 1.0, false);
        tracker.record_bake(Arc::clone(&lora_c), &[]).unwrap();
        tracker.commit_revert(LoraRevertStrategy::InPlaceUnbake);
        assert_eq!(tracker.consecutive_in_place_unbakes(), 1);
        tracker.record_bake(lora_c, &[]).unwrap();
        let stats_before_refresh = tracker.stats();
        tracker.record_clean_base_refresh();
        assert!(tracker.active_baked().is_none());
        assert!(tracker.touched_modules().is_empty());
        assert_eq!(tracker.consecutive_in_place_unbakes(), 0);
        assert_eq!(tracker.stats(), stats_before_refresh);

        // 4. Non-finite strengths (NaN / +inf / -inf) fail loudly regardless of available_modules;
        //    -0.0 is treated cleanly as a no-op.
        for bad_strength in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad = make_test_lora_set("bad", &["blk.0.qkv"], bad_strength, false);
            assert!(tracker.record_bake(Arc::clone(&bad), &[]).is_err());
            assert!(tracker.record_bake(bad, &["blk.0.qkv"]).is_err());
        }
        let neg_zero = make_test_lora_set("neg_zero", &["blk.0.qkv"], -0.0, false);
        assert!(neg_zero.touched_modules().is_empty());
        assert!(tracker.record_bake(neg_zero, &["blk.0.qkv"]).unwrap().is_empty());
        assert!(tracker.active_baked().is_none());

        // 5. Kohya underscore-flattened adapter keys match dotted `available_modules`.
        let kohya = make_test_lora_set("kohya", &["down_blocks_0_to_q"], 1.0, false);
        let touched = tracker
            .record_bake(kohya, &["down.blocks.0.to.q", "up.blocks.0.to.v"])
            .unwrap();
        assert_eq!(touched, vec!["down.blocks.0.to.q"]);
        tracker.commit_revert(LoraRevertStrategy::SelectiveHostRamDma);
    }

    #[test]
    fn lora_set_fingerprint_is_deterministic_and_sensitive_to_name_strength_and_layers() {
        let empty_a = LoraSet::empty();
        let empty_b = LoraSet::empty();
        assert_eq!(empty_a.fingerprint(), empty_b.fingerprint());

        let base = make_test_lora_set("style", &["blk.0.qkv"], 1.0, false);
        let same = make_test_lora_set("style", &["blk.0.qkv"], 1.0, false);
        let diff_name = make_test_lora_set("other", &["blk.0.qkv"], 1.0, false);
        let diff_strength = make_test_lora_set("style", &["blk.0.qkv"], 0.5, false);
        let diff_layers = make_test_lora_set("style", &["blk.0.qkv", "blk.1.qkv"], 1.0, false);

        assert_eq!(base.fingerprint(), same.fingerprint());
        assert_ne!(base.fingerprint(), empty_a.fingerprint());
        assert_ne!(base.fingerprint(), diff_name.fingerprint());
        assert_ne!(base.fingerprint(), diff_strength.fingerprint());
        assert_ne!(base.fingerprint(), diff_layers.fingerprint());

        let baked = (*base).clone().with_baked_modules(["blk.0.qkv"]);
        assert_ne!(base.fingerprint(), baked.fingerprint());
        assert!(baked.is_baked("blk.0.qkv"));
        assert!(baked.is_baked("transformer.blk.0.qkv.weight"));
        assert!(baked.is_baked("blk_0_qkv"));
        assert!(!baked.has_unbaked_deltas_for("blk.0.qkv"));
        assert!(baked.unbaked_deltas_for("blk.0.qkv").is_empty());
        // Full `deltas_for` remains available for tracker/unbake accounting.
        assert_eq!(baked.deltas_for("blk.0.qkv").len(), 1);
    }

    #[test]
    fn epoch_digest_is_kept_until_an_adapter_is_added() {
        let style = make_test_lora_set("style", &["blk.0.qkv"], 1.0, false);
        let detail = make_test_lora_set("detail", &["blk.1.qkv"], 0.5, false);
        let mut grown = (*style).clone();
        assert_eq!(grown.epoch_digest(), style.epoch_digest());
        assert!(grown.epoch_digest.get().is_some());

        grown.push(detail.adapters()[0].clone());
        let fresh = LoraSet::empty()
            .with_adapter(style.adapters()[0].clone())
            .with_adapter(detail.adapters()[0].clone());
        assert_eq!(grown.epoch_digest(), fresh.epoch_digest());
        assert_ne!(grown.epoch_digest(), style.epoch_digest());
    }

    #[test]
    fn quantized_baked_lora_tracker_never_uses_in_place_unbake() {
        let mut tracker = BakedLoraTracker::default();
        let lora_a = make_test_lora_set("quant_a", &["blk.0.attn.to_q", "blk.0.attn.to_v"], 1.0, false);
        let lora_b = make_test_lora_set("quant_b", &["blk.1.mlp.down"], 0.8, false);

        // 1. Copy-on-write overlay reverts via DropBakedOverlay (0 drift, 0 PCIe/NVMe traffic).
        tracker.record_bake(Arc::clone(&lora_a), &[]).unwrap();
        let plan_cow = tracker.plan_quantized_revert(true, false).unwrap();
        assert_eq!(plan_cow.strategy, LoraRevertStrategy::DropBakedOverlay);
        assert_eq!(
            plan_cow.touched_modules,
            vec!["blk.0.attn.to_q", "blk.0.attn.to_v"]
        );
        assert_eq!(plan_cow.cycles_after_revert, 0);
        tracker.commit_revert(plan_cow.strategy);
        assert_eq!(tracker.stats().overlay_drops, 1);
        assert_eq!(tracker.stats().in_place_unbakes, 0);
        assert!(tracker.active_baked().is_none());

        // 2. Without copy-on-write overlay, quantized revert uses SelectiveHostRamDma if host base
        //    is resident or SelectiveNvmeReload otherwise — NEVER InPlaceUnbake.
        tracker.record_bake(Arc::clone(&lora_b), &[]).unwrap();
        let plan_host = tracker.plan_quantized_revert(false, true).unwrap();
        assert_eq!(plan_host.strategy, LoraRevertStrategy::SelectiveHostRamDma);
        let plan_nvme = tracker.plan_quantized_revert(false, false).unwrap();
        assert_eq!(plan_nvme.strategy, LoraRevertStrategy::SelectiveNvmeReload);
        tracker.commit_revert(plan_nvme.strategy);
        assert_eq!(tracker.stats().nvme_clean_refreshes, 1);
        assert_eq!(tracker.stats().in_place_unbakes, 0);
    }

    #[test]
    fn safetensors_archive_roundtrips_all_dtypes_and_rejects_malformed_inputs() {
        let f32_vals = [1.5f32, -2.25, 0.0, 4.0];
        let bf16_b: Vec<u8> = f32_vals.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect();
        let f16_b: Vec<u8> = f32_vals.iter().flat_map(|&v| f32_to_f16_bits(v).to_le_bytes()).collect();
        let f32_b: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let i32_b: Vec<u8> = [-7i32, 42].iter().flat_map(|v| v.to_le_bytes()).collect();
        let i64_b: Vec<u8> = [-1024i64, 9001].iter().flat_map(|v| v.to_le_bytes()).collect();
        let (fp8_b, i8_b, u8_b) = ([0x38u8, 0xbe, 0x01, 0x7e], [(-3i8) as u8, 5u8], [0u8, 255u8]);

        let mut hdr_map = serde_json::Map::new();
        hdr_map.insert("__metadata__".into(), serde_json::json!({ "format": "pt" }));
        let mut payload = Vec::new();
        for (n, dt, sh, raw) in [
            ("t_f32", "F32", vec![2, 2], f32_b.as_slice()), ("t_bf16", "BF16", vec![4], bf16_b.as_slice()),
            ("t_f16", "F16", vec![4], f16_b.as_slice()), ("t_fp8", "F8_E4M3", vec![4], fp8_b.as_slice()),
            ("t_i8", "I8", vec![2], i8_b.as_slice()), ("t_u8", "U8", vec![2], u8_b.as_slice()),
            ("t_i32", "I32", vec![2], i32_b.as_slice()), ("t_i64", "I64", vec![2], i64_b.as_slice()),
        ] {
            let s = payload.len();
            payload.extend_from_slice(raw);
            hdr_map.insert(n.into(), serde_json::json!({ "dtype": dt, "shape": sh, "data_offsets": [s, payload.len()] }));
        }
        let hdr = serde_json::to_vec(&Value::Object(hdr_map)).unwrap();
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(&hdr);
        buf.extend_from_slice(&payload);

        let arch = SafetensorsArchive::from_bytes(&buf).unwrap();
        assert_eq!((arch.len(), arch.metadata_str("format")), (8, Some("pt")));
        assert_eq!(arch.tensor("t_f32").unwrap().to_f32_vec().unwrap(), f32_vals);
        assert_eq!(arch.tensor("t_bf16").unwrap().to_f32_vec().unwrap(), f32_vals);
        assert_eq!(arch.tensor("t_f16").unwrap().to_f32_vec().unwrap(), f32_vals);
        assert_eq!(arch.tensor("t_fp8").unwrap().to_f32_vec().unwrap(), vec![1.0, -1.75, 1.0 / 512.0, 448.0]);
        assert_eq!(arch.tensor("t_i8").unwrap().to_f32_vec().unwrap(), vec![-3.0, 5.0]);
        assert_eq!(arch.tensor("t_u8").unwrap().to_f32_vec().unwrap(), vec![0.0, 255.0]);
        assert_eq!(arch.tensor("t_i32").unwrap().to_i32_vec().unwrap(), vec![-7, 42]);
        assert_eq!(arch.tensor("t_i64").unwrap().to_i64_vec().unwrap(), vec![-1024, 9001]);
        assert!(fp8_e4m3_to_f32(0x7f).is_nan());
        let ctx = StepCtx::new(64 * 1024);
        let owned = SafetensorsArchive::from_owned(buf).unwrap();
        assert_eq!(ctx.to_host_f32(&owned.tensor("t_bf16").unwrap().to_tensor(&ctx).unwrap()).unwrap(), f32_vals);

        assert!(SafetensorsArchive::from_bytes(&[1, 2, 3]).is_err());
        for bad_len in [0u64, 128, MAX_SAFETENSORS_HEADER_BYTES + 1, u64::MAX] {
            let mut bad = bad_len.to_le_bytes().to_vec();
            bad.extend_from_slice(b"{}");
            assert!(SafetensorsArchive::from_bytes(&bad).is_err(), "len {bad_len}");
        }
        let mk = |h: &str, d: &[u8]| [((h.len() as u64).to_le_bytes()).as_slice(), h.as_bytes(), d].concat();
        assert!(SafetensorsArchive::from_bytes(&mk(r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, &[0; 4])).is_err());
        assert!(SafetensorsArchive::from_bytes(&mk(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#, &[0; 12])).is_err());
    }

    #[test]
    fn lokr_layer_direct_factorized_tucker_alpha_and_tensor_materialization_parity() {
        let f32_b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (w1, w2) = (vec![1.0f32, -2.0, 0.5, 3.0], vec![0.25f32, -0.5, 1.0, 2.0, 0.75, -1.25]);

        // 1. Direct (w1 [2, 2], w2 [2, 3]) with alpha = 0.5 -> [4, 6]
        let direct = LokrLayer::new("blocks.0.mlp.fc1", LokrFactor::full(2, 2, w1.clone()).unwrap(), LokrFactor::full(2, 3, w2.clone()).unwrap(), Some(0.5), None).unwrap();
        let d_direct = direct.delta_f32().unwrap();
        for i in 0..2 { for k in 0..2 { for j in 0..2 { for l in 0..3 {
            let exp = (0.5 * f64::from(w1[i * 2 + j]) * f64::from(w2[k * 3 + l])) as f32;
            assert!((d_direct[(i * 2 + k) * 6 + j * 3 + l] - exp).abs() < 1e-6);
        }}}}

        // 2. Factorized (w1_a @ w1_b, w2_a @ w2_b) + alpha + strength via LokrSpec + apply_lokr_delta
        let (w1_a, w1_b) = (vec![1.0f32, 0.5, -1.0, 2.0], vec![0.5f32, -1.5, 2.0, 0.25]);
        let (w2_a, w2_b) = (vec![0.25f32, 0.5, -0.75, 1.0], vec![1.0f32, 2.0, -1.0, 0.5, -0.5, 1.5]);
        let (alpha, strength) = (1.0f32, 0.8f32);
        let st = build_safetensors(&[
            ("diffusion_model.blocks.2.mlp.fc2.lokr_w1_a.weight", "F32", vec![2, 2], f32_b(&w1_a)),
            ("diffusion_model.blocks.2.mlp.fc2.lokr_w1_b.weight", "F32", vec![2, 2], f32_b(&w1_b)),
            ("diffusion_model.blocks.2.mlp.fc2.lokr_w2_a", "F32", vec![2, 2], f32_b(&w2_a)),
            ("diffusion_model.blocks.2.mlp.fc2.lokr_w2_b", "F32", vec![2, 3], f32_b(&w2_b)),
            ("diffusion_model.blocks.2.mlp.fc2.alpha", "F32", vec![1], f32_b(&[alpha])),
            ("diffusion_model.blocks.0.attn.to_q.alpha", "F32", vec![1], f32_b(&[4.0])),
        ]);
        let spec = LokrSpec::from_safetensors_bytes("orb_lokr", &st, strength).unwrap();
        let layer = spec.get("blocks.2.mlp.fc2").unwrap();
        assert_eq!((spec.len(), layer.effective_rank(), layer.intrinsic_scale()), (1, 2, 0.5));
        let orig_base: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.1).collect();
        let mut baked = orig_base.clone();
        apply_lokr_delta(&mut baked, 4, 6, layer, strength).unwrap();
        let mm = |a: &[f32], b: &[f32], m: usize, k: usize, n: usize| -> Vec<f64> {
            (0..m * n).map(|idx| (0..k).map(|p| f64::from(a[(idx / n) * k + p]) * f64::from(b[p * n + (idx % n)])).sum()).collect()
        };
        let (m1, m2, sc) = (mm(&w1_a, &w1_b, 2, 2, 2), mm(&w2_a, &w2_b, 2, 2, 3), f64::from(strength) * f64::from(alpha / 2.0));
        for i in 0..2 { for k in 0..2 { for j in 0..2 { for l in 0..3 {
            let idx = (i * 2 + k) * 6 + j * 3 + l;
            let exp = (f64::from(orig_base[idx]) + sc * m1[i * 2 + j] * m2[k * 3 + l]) as f32;
            assert!((baked[idx] - exp).abs() < 1e-5);
        }}}}

        // 3. Tucker core `t2` + `materialize_delta_tensor` in F32 & BF16
        let (t2, tw2_a, tw2_b) = (vec![1.0f32, 0.5, -0.25, 2.0], vec![1.0f32, -0.5, 0.25, 1.5], vec![0.5f32, 1.0, -1.0, 0.25, 2.0, -0.5]);
        let st_t = build_safetensors(&[
            ("blocks.3.proj.lokr_w1", "F32", vec![2, 2], f32_b(&w1)), ("blocks.3.proj.lokr_w2_a", "F32", vec![2, 2], f32_b(&tw2_a)),
            ("blocks.3.proj.lokr_w2_b", "F32", vec![3, 2], f32_b(&tw2_b)), ("blocks.3.proj.lokr_t2", "F32", vec![2, 2], f32_b(&t2)),
            ("blocks.3.proj.alpha", "F32", vec![1], f32_b(&[2.0])),
        ]);
        let t_layer = LokrSpec::from_safetensors_bytes("tucker", &st_t, 1.0).unwrap().get("blocks.3.proj").unwrap().clone();
        let got_t = t_layer.delta_f32().unwrap();
        let mut ref_w2 = [0.0_f64; 6];
        for k in 0..2 { for l in 0..3 { for i in 0..2 { for j in 0..2 {
            ref_w2[k * 3 + l] += f64::from(t2[i * 2 + j]) * f64::from(tw2_a[k * 2 + i]) * f64::from(tw2_b[l * 2 + j]);
        }}}}
        for i in 0..2 { for k in 0..2 { for j in 0..2 { for l in 0..3 {
            assert!((got_t[(i * 2 + k) * 6 + j * 3 + l] - (f64::from(w1[i * 2 + j]) * ref_w2[k * 3 + l]) as f32).abs() < 1e-5);
        }}}}
        let ctx = StepCtx::new(64 * 1024);
        let (t_f32, t_bf16) = (t_layer.materialize_delta_tensor(&ctx, DType::F32).unwrap(), t_layer.materialize_delta_tensor(&ctx, DType::Bf16).unwrap());
        assert_eq!((t_f32.shape(), t_bf16.dtype(), ctx.to_host_f32(&t_f32).unwrap()), (&[4, 6][..], DType::Bf16, got_t));

        // 4. Row selection (`lokr_rows`), BF16 baking, and malformed factor guards
        let sliced = direct.with_row_indices(vec![2, 0]).unwrap();
        let d_sliced = sliced.delta_f32().unwrap();
        assert_eq!((d_sliced.len(), &d_sliced[0..6], &d_sliced[6..12]), (12, &d_direct[12..18], &d_direct[0..6]));
        let base_bf16: Vec<u8> = orig_base.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect();
        let baked_bf16 = spec.bake_bf16_weight("blocks.2.mlp.fc2", &base_bf16, 4, 6).unwrap();
        assert_eq!(baked_bf16.len(), 48);
        assert!(LokrFactor::full(0, 2, vec![]).is_err());
        assert!(LokrLayer::new("bad", LokrFactor::full(2, 2, w1).unwrap(), LokrFactor::full(2, 3, w2).unwrap(), Some(f32::NAN), None).is_err());
    }
}
