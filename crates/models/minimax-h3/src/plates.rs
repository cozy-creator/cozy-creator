//! Video-Edit Plate LoRAs (all 5 modes), Orbit `orb360`, and MiniMax-H3
//! LoRA / DoRA / LoKr / AdaLN-Curve remapping & stacking (`xs-238` Track B).
//!
//! Matches the authoritative Python `minimax-h3` (`h3.py`, `orbit/__init__.py`) and
//! `crates/tensorfs/converters/h3.lora.json` / `crates/tensord/src/adapter.rs`:
//! - All 5 Alissonerdx plate edit LoRAs (`character_swap`, `head_swap`, `style_transfer`,
//!   `vfx_edit`, `motion_transfer`) targeting `transformer_ref` with ZERO extra input channels
//!   (plate conditioning travels through `guide_rows` + `unprotect_guide()`, never Qwen3-VL)
//!   and exact-case prompt triggers.
//! - MATLOWAI `orb360` (`matlowai/orb360@0.1.1`) targeting `transformer_ref`.
//! - Full H3 adapter key remapping across PEFT, Diffusers, Kohya (`lora_unet_`), ComfyUI /
//!   `ai-toolkit` / `musubi-tuner` / `lightx2v` (`diffusion_model.`):
//!   - `qkv_proj` -> 3-way split into `to_q`, `to_k`, `to_v`
//!   - `mlp.fc1` -> `ff.net.0.proj` with SwiGLU `[gate | up]` <-> `[up | gate]` half-swap
//!   - `out_proj` -> `to_out.0`, `mlp.fc2` -> `ff.net.2`
//!   - DoRA (`dora_scale` / `lora_magnitude_vector`)
//!   - LyCORIS LoKr Kronecker factorization (`kron(W1, W2)` with optional `_a @ _b` decomposition)
//!   - AdaLN curve deltas (`adaln_curve` `[1025, 8]` linear-interpolated table + low-rank curve projection)
//! - Deterministic composition of stacked adapters (e.g. `PDD-8 Turbo` + `Plate` + `User`) onto
//!   `strassen::v1::adapter::LoraSet`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, canonicalize_module_key, f16_bits_to_f32,
};
use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};

use crate::{H3_MODALITY_NUM, MinimaxH3Error, MinimaxH3Variant, Result};

// ============================================================================
// Built-In Plate Edit Modes & Orbit `orb360` Registry
// ============================================================================

/// Default model ref for `character_swap` plate edit LoRA.
pub const H3_PLATE_CHARACTER_SWAP_REF: &str = "alissonerdx/minimax-h3-character-swap@0.1.0";
/// Default model ref for `head_swap` plate edit LoRA.
pub const H3_PLATE_HEAD_SWAP_REF: &str = "alissonerdx/minimax-h3-head-swap@0.1.0";
/// Default model ref for `style_transfer` plate edit LoRA.
pub const H3_PLATE_STYLE_TRANSFER_REF: &str = "alissonerdx/minimax-h3-style-transfer@0.1.0";
/// Default model ref for `vfx_edit` plate edit LoRA.
pub const H3_PLATE_VFX_EDIT_REF: &str = "alissonerdx/minimax-h3-vfx-edit@0.1.0";
/// Default model ref for `motion_transfer` plate edit LoRA.
pub const H3_PLATE_MOTION_TRANSFER_REF: &str = "alissonerdx/minimax-h3-motion-transfer@0.1.0";

/// Default model ref for MATLOWAI's ORB360 clockwise 360-degree orbit LoRA.
pub const H3_ORB360_DEFAULT_REF: &str = "matlowai/orb360@0.1.1";
/// Exact-case prompt trigger for ORB360 (`orbit/__init__.py`).
pub const H3_ORB360_TRIGGER: &str = "ORB360_CW";
/// Default runtime strength for ORB360.
pub const H3_ORB360_DEFAULT_STRENGTH: f32 = 1.0;
/// Canonical ORB360 turn duration in seconds (`15 s -> 362` aligned frames).
pub const H3_ORB360_DURATION_S: u32 = 15;
/// Canonical ORB360 aligned frame count (`17 * 21 + 5 = 362`; frame `361` dropped to loop cleanly).
pub const H3_ORB360_ALIGNED_FRAMES: u32 = 362;

/// Number of curve grid points in ComfyUI / LMS Sharp `adaln_t_table` (`[1025, 8]`).
pub const H3_ADALN_CURVE_POINTS: usize = 1025;
/// Feature width of each `adaln_t_table` row (`[1025, 8]`).
pub const H3_ADALN_CURVE_DIM: usize = 8;

/// Built-in MiniMax-H3 video-edit plate modes (`packages/minimax-h3/h3.py::EDITS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlateMode {
    CharacterSwap,
    HeadSwap,
    StyleTransfer,
    VfxEdit,
    MotionTransfer,
}

impl PlateMode {
    /// All 5 built-in plate edit modes in canonical registry order.
    pub const ALL: [Self; 5] = [
        Self::CharacterSwap,
        Self::HeadSwap,
        Self::StyleTransfer,
        Self::VfxEdit,
        Self::MotionTransfer,
    ];

    /// Parse a plate mode name (`"character_swap"`, `"head_swap"`, `"style_transfer"`,
    /// `"vfx_edit"`, `"motion_transfer"`, plus hyphenated equivalents).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "character_swap" | "body_swap" => Ok(Self::CharacterSwap),
            "head_swap" => Ok(Self::HeadSwap),
            "style_transfer" => Ok(Self::StyleTransfer),
            "vfx_edit" => Ok(Self::VfxEdit),
            "motion_transfer" => Ok(Self::MotionTransfer),
            other => Err(MinimaxH3Error::Config(format!(
                "unknown MiniMax-H3 plate mode {other:?}; expected character_swap|head_swap|style_transfer|vfx_edit|motion_transfer"
            ))),
        }
    }

    /// Canonical snake_case identifier matching `h3.py::EDITS`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CharacterSwap => "character_swap",
            Self::HeadSwap => "head_swap",
            Self::StyleTransfer => "style_transfer",
            Self::VfxEdit => "vfx_edit",
            Self::MotionTransfer => "motion_transfer",
        }
    }

    /// Default Hub model reference (`alissonerdx/minimax-h3-*@0.1.0`).
    #[inline]
    pub const fn default_model_ref(self) -> &'static str {
        match self {
            Self::CharacterSwap => H3_PLATE_CHARACTER_SWAP_REF,
            Self::HeadSwap => H3_PLATE_HEAD_SWAP_REF,
            Self::StyleTransfer => H3_PLATE_STYLE_TRANSFER_REF,
            Self::VfxEdit => H3_PLATE_VFX_EDIT_REF,
            Self::MotionTransfer => H3_PLATE_MOTION_TRANSFER_REF,
        }
    }

    /// Exact-case prompt trigger phrase trained into each Alissonerdx plate edit LoRA.
    ///
    /// Note that MiniMax-H3 LoRA triggers are case-sensitive (`shot.py`: `vfx_edit:`, not `Vfx_edit:`;
    /// `README.md`: `body_swap:` for `character_swap`).
    #[inline]
    pub const fn prompt_trigger(self) -> &'static str {
        match self {
            Self::CharacterSwap => "body_swap:",
            Self::HeadSwap => "head_swap:",
            Self::StyleTransfer => "style_transfer:",
            Self::VfxEdit => "vfx_edit:",
            Self::MotionTransfer => "motion_transfer:",
        }
    }

    /// Trunk variant required by all plate edit modes (`Ref2va` -> `transformer_ref`).
    #[inline]
    pub const fn trunk(self) -> MinimaxH3Variant {
        MinimaxH3Variant::Ref2va
    }

    /// Default runtime LoRA strength (`1.0`).
    #[inline]
    pub const fn default_strength(self) -> f32 {
        1.0
    }

    /// Human-readable description matching `h3.py::Edit`.
    #[inline]
    pub const fn description(self) -> &'static str {
        match self {
            Self::CharacterSwap => {
                "Replace the main guide subject with the character in a reference image while following the guide performance"
            }
            Self::HeadSwap => {
                "Experimental reference-image head replacement over an aligned source video"
            }
            Self::StyleTransfer => {
                "Transfer a visual style from an image or text description onto a video"
            }
            Self::VfxEdit => "General prompt-directed VFX editing with an aligned source video",
            Self::MotionTransfer => {
                "The character in the reference performs the guide video's motion"
            }
        }
    }

    /// Full declarative specification for this plate mode.
    pub fn spec(self) -> PlateSpec {
        PlateSpec {
            mode: self,
            model_ref: self.default_model_ref().to_owned(),
            trunk: self.trunk(),
            trunk_component: self.trunk().component_name().to_owned(),
            trigger: self.prompt_trigger().to_owned(),
            default_strength: self.default_strength(),
            extra_input_channels: 0,
            uses_guide_rows: true,
            qwen_sees_plate: false,
            description: self.description().to_owned(),
        }
    }
}

/// Complete registry specification for one MiniMax-H3 video-edit plate mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlateSpec {
    pub mode: PlateMode,
    pub model_ref: String,
    pub trunk: MinimaxH3Variant,
    pub trunk_component: String,
    pub trigger: String,
    pub default_strength: f32,
    /// Plate LoRAs add ZERO extra DiT input channels (plate travels via `guide_rows`).
    pub extra_input_channels: usize,
    pub uses_guide_rows: bool,
    pub qwen_sees_plate: bool,
    pub description: String,
}

/// Registry entry for MATLOWAI's `orb360` clockwise 360-degree orbit adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Orb360Spec {
    pub model_ref: String,
    pub trunk: MinimaxH3Variant,
    pub trunk_component: String,
    pub trigger: String,
    pub default_strength: f32,
    pub duration_s: u32,
    pub aligned_frames: u32,
    pub silent_output: bool,
    pub keyframe_interval: u32,
}

impl Default for Orb360Spec {
    fn default() -> Self {
        Self {
            model_ref: H3_ORB360_DEFAULT_REF.to_owned(),
            trunk: MinimaxH3Variant::Ref2va,
            trunk_component: MinimaxH3Variant::Ref2va.component_name().to_owned(),
            trigger: H3_ORB360_TRIGGER.to_owned(),
            default_strength: H3_ORB360_DEFAULT_STRENGTH,
            duration_s: H3_ORB360_DURATION_S,
            aligned_frames: H3_ORB360_ALIGNED_FRAMES,
            silent_output: true,
            keyframe_interval: 1,
        }
    }
}

/// Return the full registry of all 5 built-in MiniMax-H3 plate edit modes.
pub fn plate_mode_registry() -> Vec<PlateSpec> {
    PlateMode::ALL.into_iter().map(PlateMode::spec).collect()
}

/// Inject an exact-case LoRA prompt trigger cleanly without duplicating it if already present.
///
/// Exact-case matching is intentional (`packages/minimax-h3/minimax_h3/shot.py`: triggers such as
/// `vfx_edit:` or `ORB360_CW` are recognized by exact case — `"Vfx_edit:"` does NOT satisfy
/// `"vfx_edit:"`!). Matching requires clean token boundaries so substrings inside unrelated words
/// never suppress injection.
pub fn inject_prompt_trigger(prompt: &str, trigger: &str) -> String {
    let trig = trigger.trim();
    let trimmed = prompt.trim();
    if trig.is_empty() {
        return trimmed.to_owned();
    }
    if trimmed.is_empty() {
        return trig.to_owned();
    }
    if contains_exact_trigger_token(trimmed, trig) {
        return trimmed.to_owned();
    }
    format!("{trig} {trimmed}")
}

/// Inject the exact-case trigger for a [`PlateMode`] cleanly into `prompt`.
pub fn inject_plate_trigger(prompt: &str, mode: PlateMode) -> String {
    inject_prompt_trigger(prompt, mode.prompt_trigger())
}

fn is_trigger_boundary_before(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '[' | ']' | '(' | ')' | '"' | '\'' | ',' | ';')
}

fn is_trigger_boundary_after(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '.' | ',' | ';' | '!' | '?' | ':' | ')' | ']' | '"' | '\'')
}

fn contains_exact_trigger_token(haystack: &str, needle: &str) -> bool {
    let mut offset = 0usize;
    while let Some(rel) = haystack[offset..].find(needle) {
        let start = offset + rel;
        let end = start + needle.len();
        let ok_before = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(is_trigger_boundary_before);
        let ok_after = haystack[end..]
            .chars()
            .next()
            .is_none_or(is_trigger_boundary_after);
        if ok_before && ok_after {
            return true;
        }
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        offset = start + step;
    }
    false
}

// ============================================================================
// Pure-Safe Safetensors Binary Reader (Shared by `plates.rs` and `pdd.rs`)
// ============================================================================

/// Parsed metadata for one tensor inside a `.safetensors` buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SafetensorsEntry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// Parsed `.safetensors` header & payload view (pure safe Rust, bounds-checked).
pub(crate) struct ParsedSafetensors<'a> {
    pub entries: BTreeMap<String, SafetensorsEntry>,
    pub payload: &'a [u8],
}

impl<'a> ParsedSafetensors<'a> {
    pub(crate) fn parse(name: &str, bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(MinimaxH3Error::Config(format!(
                "safetensors {name:?} truncated ({} B < 8 B header length)",
                bytes.len()
            )));
        }
        let header_len_u64 = u64::from_le_bytes(
            bytes[0..8]
                .try_into()
                .map_err(|_| MinimaxH3Error::Config("invalid safetensors header length".into()))?,
        );
        let header_len = usize::try_from(header_len_u64).map_err(|_| {
            MinimaxH3Error::Config(format!(
                "safetensors {name:?} header length {header_len_u64} overflows usize"
            ))
        })?;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| MinimaxH3Error::Config("safetensors header length overflow".into()))?;
        if data_start > bytes.len() {
            return Err(MinimaxH3Error::Config(format!(
                "safetensors {name:?} header length {header_len} exceeds file size {}",
                bytes.len()
            )));
        }
        let header_json: Value = serde_json::from_slice(&bytes[8..data_start])?;
        let obj = header_json.as_object().ok_or_else(|| {
            MinimaxH3Error::Config(format!("safetensors {name:?} header is not a JSON object"))
        })?;
        let payload = &bytes[data_start..];
        let mut entries = BTreeMap::new();

        for (key, meta) in obj {
            if key == "__metadata__" {
                continue;
            }
            let dtype = meta
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    MinimaxH3Error::Config(format!("safetensors {name:?} key {key:?} missing dtype"))
                })?
                .to_owned();
            let shape: Vec<usize> = meta
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    MinimaxH3Error::Config(format!("safetensors {name:?} key {key:?} missing shape"))
                })?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| {
                            MinimaxH3Error::Config(format!(
                                "safetensors {name:?} key {key:?} invalid shape dim"
                            ))
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            let offsets = meta
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    MinimaxH3Error::Config(format!(
                        "safetensors {name:?} key {key:?} missing data_offsets"
                    ))
                })?;
            if offsets.len() != 2 {
                return Err(MinimaxH3Error::Config(format!(
                    "safetensors {name:?} key {key:?} data_offsets must have 2 elements"
                )));
            }
            let start = offsets[0]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    MinimaxH3Error::Config(format!(
                        "safetensors {name:?} key {key:?} invalid start offset"
                    ))
                })?;
            let end = offsets[1]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    MinimaxH3Error::Config(format!(
                        "safetensors {name:?} key {key:?} invalid end offset"
                    ))
                })?;
            if start > end || end > payload.len() {
                return Err(MinimaxH3Error::Config(format!(
                    "safetensors {name:?} key {key:?} byte range [{start}..{end}) out of bounds for {} B payload",
                    payload.len()
                )));
            }
            entries.insert(
                key.clone(),
                SafetensorsEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }

        Ok(Self { entries, payload })
    }

    pub(crate) fn read_f32(&self, key: &str) -> Result<(&[usize], Vec<f32>)> {
        let entry = self.entries.get(key).ok_or_else(|| {
            MinimaxH3Error::Config(format!("safetensors missing tensor {key:?}"))
        })?;
        let expected_elems: usize = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                MinimaxH3Error::Config(format!("tensor {key:?} shape {:?} overflows", entry.shape))
            })?;
        let raw = &self.payload[entry.start..entry.end];
        let vals = decode_float_bytes(key, &entry.dtype, raw)?;
        if vals.len() != expected_elems {
            return Err(MinimaxH3Error::Config(format!(
                "tensor {key:?} decoded {} elems != shape {:?} ({expected_elems})",
                vals.len(),
                entry.shape
            )));
        }
        Ok((&entry.shape, vals))
    }

    pub(crate) fn read_i32(&self, key: &str) -> Result<(&[usize], Vec<i32>)> {
        let entry = self.entries.get(key).ok_or_else(|| {
            MinimaxH3Error::Config(format!("safetensors missing tensor {key:?}"))
        })?;
        let expected_elems: usize = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                MinimaxH3Error::Config(format!("tensor {key:?} shape {:?} overflows", entry.shape))
            })?;
        let raw = &self.payload[entry.start..entry.end];
        if entry.dtype != "I32" {
            return Err(MinimaxH3Error::Config(format!(
                "tensor {key:?} expected I32 dtype, got {:?}",
                entry.dtype
            )));
        }
        if !raw.len().is_multiple_of(4) {
            return Err(MinimaxH3Error::Config(format!(
                "tensor {key:?} I32 payload length {} not divisible by 4",
                raw.len()
            )));
        }
        let vals: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i32::from_le_bytes(b))
            .collect();
        if vals.len() != expected_elems {
            return Err(MinimaxH3Error::Config(format!(
                "tensor {key:?} decoded {} I32 elems != shape {:?}",
                vals.len(),
                entry.shape
            )));
        }
        Ok((&entry.shape, vals))
    }
}

pub(crate) fn decode_float_bytes(key: &str, dtype: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(MinimaxH3Error::Config(format!(
                    "tensor {key:?}: F32 byte length {} not divisible by 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        }
        "F64" => {
            if !raw.len().is_multiple_of(8) {
                return Err(MinimaxH3Error::Config(format!(
                    "tensor {key:?}: F64 byte length {} not divisible by 8",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| f64::from_le_bytes(b) as f32)
                .collect())
        }
        "BF16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(MinimaxH3Error::Config(format!(
                    "tensor {key:?}: BF16 byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        "F16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(MinimaxH3Error::Config(format!(
                    "tensor {key:?}: F16 byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        "I32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(MinimaxH3Error::Config(format!(
                    "tensor {key:?}: I32 byte length {} not divisible by 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i32::from_le_bytes(b) as f32)
                .collect())
        }
        "I64" => {
            if !raw.len().is_multiple_of(8) {
                return Err(MinimaxH3Error::Config(format!(
                    "tensor {key:?}: I64 byte length {} not divisible by 8",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| i64::from_le_bytes(b) as f32)
                .collect())
        }
        other => Err(MinimaxH3Error::Config(format!(
            "tensor {key:?}: unsupported safetensors dtype {other:?} (expected F32, BF16, F16, F64)"
        ))),
    }
}

// ============================================================================
// MiniMax-H3 Key Remapping (`h3.lora.json` parity)
// ============================================================================

/// Logical tensor role inside an H3 adapter checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H3AdapterRole {
    LoraDown,
    LoraUp,
    Alpha,
    DoraMagnitude,
    LokrW1,
    LokrW2,
    LokrW1A,
    LokrW1B,
    LokrW2A,
    LokrW2B,
    LokrRows,
    AdalnCurveTable,
}

/// Structural mapping from one source module path onto canonical MiniMax-H3 DiT target(s),
/// matching `crates/tensorfs/converters/h3.lora.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum H3ModuleMapping {
    /// Direct 1-to-1 linear target (no output row permutation).
    Direct(String),
    /// Fused `qkv_proj` split equally into `[to_q, to_k, to_v]` along the output row axis.
    QkvSplit {
        to_q: String,
        to_k: String,
        to_v: String,
    },
    /// ComfyUI / official `mlp.fc1` (`[gate | up]`) mapped to canonical `ff.net.0.proj`
    /// (`[up | gate]`) by swapping output row halves.
    SwiGluHalfSwap(String),
    /// Per-block AdaLN curve branch (`transformer_blocks.{block}.adaln_curve`).
    AdalnCurve { block_index: usize },
}

/// Parsed raw adapter key with canonical H3 mapping metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedH3AdapterKey {
    pub raw_module: String,
    pub mapping: H3ModuleMapping,
    pub role: H3AdapterRole,
    pub format: LoraFormat,
    pub adapter_slot: Option<String>,
}

/// Strip H3 / PEFT / ComfyUI / Kohya wrapper prefixes from a module path.
pub fn strip_h3_wrapper_prefixes(raw: &str) -> (&str, bool) {
    let mut s = raw.trim();
    if let Some(r) = s.strip_suffix(".weight") {
        s = r;
    }
    let mut is_plate = false;
    loop {
        let next = if let Some(r) = s.strip_prefix("base_model.model.") {
            r
        } else if let Some(r) = s.strip_prefix("plates.minimax_h3.") {
            is_plate = true;
            r
        } else if let Some(r) = s.strip_prefix("plates.minimax-h3.") {
            is_plate = true;
            r
        } else if let Some(r) = s.strip_prefix("minimax_plate.") {
            is_plate = true;
            r
        } else if let Some(r) = s.strip_prefix("h3_plate.") {
            is_plate = true;
            r
        } else if let Some(r) = s.strip_prefix("plate.") {
            is_plate = true;
            r
        } else if let Some(r) = s.strip_prefix("orb360.") {
            r
        } else if let Some(r) = s.strip_prefix("fl2va_turbo.") {
            r
        } else if let Some(r) = s.strip_prefix("ref2va_turbo.") {
            r
        } else if let Some(r) = s.strip_prefix("fl2va_regenerate.") {
            r
        } else if let Some(r) = s.strip_prefix("transformer_ref.") {
            r
        } else if let Some(r) = s.strip_prefix("transformer.") {
            r
        } else if let Some(r) = s.strip_prefix("diffusion_model.") {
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
    (s, is_plate)
}

/// Map a stripped H3 module path (PEFT, Diffusers, ComfyUI `diffusion_model.`, or Kohya `lora_unet_`)
/// to its canonical MiniMax-H3 target module(s) and row-transform semantics (`h3.lora.json`).
pub fn remap_h3_module_path(raw_module: &str) -> H3ModuleMapping {
    let (stripped, _) = strip_h3_wrapper_prefixes(raw_module);

    // Handle Kohya flattened `lora_unet_` / `lora_transformer_` names first.
    if let Some(rest) = stripped
        .strip_prefix("lora_unet_")
        .or_else(|| stripped.strip_prefix("lora_transformer_"))
    {
        if rest == "audio_patch_proj" {
            return H3ModuleMapping::Direct("audio_proj_in".into());
        }
        if rest == "final_layer_audio_out" {
            return H3ModuleMapping::Direct("audio_proj_out".into());
        }
        if let Some(rem) = rest.strip_prefix("blocks_")
            && let Some((idx_s, leaf)) = rem.split_once('_')
            && let Ok(idx) = idx_s.parse::<usize>()
        {
            return map_foreign_block_leaf("transformer_blocks", idx, leaf);
        }
        if let Some(rem) = rest.strip_prefix("token_refiner_blocks_")
            && let Some((idx_s, leaf)) = rem.split_once('_')
            && let Ok(idx) = idx_s.parse::<usize>()
        {
            return map_foreign_block_leaf("token_refiner.refiner_blocks", idx, leaf);
        }
        if let Some(rem) = rest.strip_prefix("transformer_blocks_")
            && let Some((idx_s, leaf)) = rem.split_once('_')
            && let Ok(idx) = idx_s.parse::<usize>()
        {
            return map_canonical_underscored_leaf("transformer_blocks", idx, leaf);
        }
        return H3ModuleMapping::Direct(rest.to_owned());
    }

    // Dotted foreign ComfyUI / ai-toolkit / musubi-tuner / lightx2v paths (`h3.lora.json`).
    if stripped == "audio_patch_proj" {
        return H3ModuleMapping::Direct("audio_proj_in".into());
    }
    if stripped == "final_layer.audio_out" {
        return H3ModuleMapping::Direct("audio_proj_out".into());
    }
    if let Some(rem) = stripped.strip_prefix("token_refiner.blocks.")
        && let Some((idx_s, leaf)) = rem.split_once('.')
        && let Ok(idx) = idx_s.parse::<usize>()
    {
        return map_foreign_block_leaf("token_refiner.refiner_blocks", idx, leaf);
    }
    if let Some(rem) = stripped.strip_prefix("blocks.")
        && let Some((idx_s, leaf)) = rem.split_once('.')
        && let Ok(idx) = idx_s.parse::<usize>()
    {
        return map_foreign_block_leaf("transformer_blocks", idx, leaf);
    }
    if let Some(rem) = stripped.strip_prefix("transformer_blocks.")
        && let Some((idx_s, leaf)) = rem.split_once('.')
        && let Ok(idx) = idx_s.parse::<usize>()
        && leaf == "adaln_curve"
    {
        return H3ModuleMapping::AdalnCurve { block_index: idx };
    }

    H3ModuleMapping::Direct(stripped.to_owned())
}

fn map_foreign_block_leaf(prefix: &str, idx: usize, leaf: &str) -> H3ModuleMapping {
    match leaf {
        "attn.qkv_proj" | "attn_qkv_proj" => H3ModuleMapping::QkvSplit {
            to_q: format!("{prefix}.{idx}.attn.to_q"),
            to_k: format!("{prefix}.{idx}.attn.to_k"),
            to_v: format!("{prefix}.{idx}.attn.to_v"),
        },
        "attn.out_proj" | "attn_out_proj" => {
            H3ModuleMapping::Direct(format!("{prefix}.{idx}.attn.to_out.0"))
        }
        "mlp.fc1" | "mlp_fc1" => {
            H3ModuleMapping::SwiGluHalfSwap(format!("{prefix}.{idx}.ff.net.0.proj"))
        }
        "mlp.fc2" | "mlp_fc2" => H3ModuleMapping::Direct(format!("{prefix}.{idx}.ff.net.2")),
        "adaln_curve" if prefix == "transformer_blocks" => {
            H3ModuleMapping::AdalnCurve { block_index: idx }
        }
        other => H3ModuleMapping::Direct(format!("{prefix}.{idx}.{other}")),
    }
}

fn map_canonical_underscored_leaf(prefix: &str, idx: usize, leaf: &str) -> H3ModuleMapping {
    match leaf {
        "attn_to_q" => H3ModuleMapping::Direct(format!("{prefix}.{idx}.attn.to_q")),
        "attn_to_k" => H3ModuleMapping::Direct(format!("{prefix}.{idx}.attn.to_k")),
        "attn_to_v" => H3ModuleMapping::Direct(format!("{prefix}.{idx}.attn.to_v")),
        "attn_to_out_0" => H3ModuleMapping::Direct(format!("{prefix}.{idx}.attn.to_out.0")),
        "ff_net_0_proj" => H3ModuleMapping::Direct(format!("{prefix}.{idx}.ff.net.0.proj")),
        "ff_net_2" => H3ModuleMapping::Direct(format!("{prefix}.{idx}.ff.net.2")),
        _ => map_foreign_block_leaf(prefix, idx, leaf),
    }
}

/// Parse one raw safetensors key into a normalized [`ParsedH3AdapterKey`].
pub fn parse_h3_adapter_key(raw_key: &str) -> Option<ParsedH3AdapterKey> {
    let key = raw_key.trim();
    if key.is_empty() {
        return None;
    }
    let (_, is_plate) = strip_h3_wrapper_prefixes(key);
    let is_diffusers = key.starts_with("transformer.")
        || key.starts_with("transformer_ref.")
        || key.starts_with("unet.");

    let (raw_prefix, role, adapter_slot, base_fmt, is_curve_factor) = parse_h3_role_suffix(key)?;
    if raw_prefix.is_empty() {
        return None;
    }
    let mapping = if is_curve_factor {
        remap_h3_curve_path(raw_prefix).unwrap_or_else(|| remap_h3_module_path(raw_prefix))
    } else {
        remap_h3_module_path(raw_prefix)
    };
    let format = if is_plate {
        LoraFormat::MiniMaxPlate
    } else if matches!(base_fmt, LoraFormat::Dora | LoraFormat::LycorisLokr) {
        base_fmt
    } else if is_diffusers {
        LoraFormat::DiffusersLora
    } else {
        base_fmt
    };
    Some(ParsedH3AdapterKey {
        raw_module: raw_prefix.to_owned(),
        mapping,
        role,
        format,
        adapter_slot,
    })
}

/// Route `*.adaln_proj.linear` / `*.adaln_curve` curve-branch factors (`.curve_A.weight` /
/// `.curve_B.weight` as defined in `crates/tensorfs/converters/h3.lora.json`) to
/// `H3ModuleMapping::AdalnCurve { block_index }`.
fn remap_h3_curve_path(raw_module: &str) -> Option<H3ModuleMapping> {
    let (stripped, _) = strip_h3_wrapper_prefixes(raw_module);
    if let Some(rest) = stripped
        .strip_prefix("lora_unet_")
        .or_else(|| stripped.strip_prefix("lora_transformer_"))
        && let Some(rem) = rest
            .strip_prefix("blocks_")
            .or_else(|| rest.strip_prefix("transformer_blocks_"))
        && let Some((idx_s, leaf)) = rem.split_once('_')
        && let Ok(idx) = idx_s.parse::<usize>()
        && matches!(leaf, "adaln_curve" | "adaln_proj_linear" | "adaln_proj")
    {
        return Some(H3ModuleMapping::AdalnCurve { block_index: idx });
    }
    if let Some(rem) = stripped
        .strip_prefix("transformer_blocks.")
        .or_else(|| stripped.strip_prefix("blocks."))
        && let Some((idx_s, leaf)) = rem.split_once('.')
        && let Ok(idx) = idx_s.parse::<usize>()
        && matches!(leaf, "adaln_curve" | "adaln_proj.linear" | "adaln_proj")
    {
        return Some(H3ModuleMapping::AdalnCurve { block_index: idx });
    }
    None
}

fn parse_h3_role_suffix(
    key: &str,
) -> Option<(&str, H3AdapterRole, Option<String>, LoraFormat, bool)> {
    // 1. Named-slot PEFT / Diffusers / Curve forms.
    for (marker, role, fmt, is_curve) in [
        (
            ".lora_A.",
            H3AdapterRole::LoraDown,
            LoraFormat::StandardLora,
            false,
        ),
        (
            ".lora_B.",
            H3AdapterRole::LoraUp,
            LoraFormat::StandardLora,
            false,
        ),
        (
            ".lora_down.",
            H3AdapterRole::LoraDown,
            LoraFormat::StandardLora,
            false,
        ),
        (
            ".lora_up.",
            H3AdapterRole::LoraUp,
            LoraFormat::StandardLora,
            false,
        ),
        (
            ".curve_A.",
            H3AdapterRole::LoraDown,
            LoraFormat::StandardLora,
            true,
        ),
        (
            ".curve_B.",
            H3AdapterRole::LoraUp,
            LoraFormat::StandardLora,
            true,
        ),
        (
            ".lora_magnitude_vector.",
            H3AdapterRole::DoraMagnitude,
            LoraFormat::Dora,
            false,
        ),
    ] {
        if let Some((prefix, rest)) = key.rsplit_once(marker) {
            if rest == "weight" {
                return Some((prefix, role, None, fmt, is_curve));
            }
            if let Some(slot) = rest.strip_suffix(".weight")
                && !slot.is_empty()
                && !slot.contains('.')
            {
                return Some((prefix, role, Some(slot.to_owned()), fmt, is_curve));
            }
            if !rest.is_empty() && !rest.contains('.') && role == H3AdapterRole::DoraMagnitude {
                return Some((prefix, role, Some(rest.to_owned()), fmt, is_curve));
            }
        }
    }

    // 2. Direct suffixes (no `.weight`, or `.lora_down` / `.lora_up` as used by prepared overlays,
    //    or LyCORIS LoKr factors, or AdaLN curve tables).
    for (suffix, role, fmt, is_curve) in [
        (
            ".lora.down.weight",
            H3AdapterRole::LoraDown,
            LoraFormat::DiffusersLora,
            false,
        ),
        (
            ".lora.up.weight",
            H3AdapterRole::LoraUp,
            LoraFormat::DiffusersLora,
            false,
        ),
        (
            ".lora_down",
            H3AdapterRole::LoraDown,
            LoraFormat::StandardLora,
            false,
        ),
        (
            ".lora_up",
            H3AdapterRole::LoraUp,
            LoraFormat::StandardLora,
            false,
        ),
        (
            ".curve_A",
            H3AdapterRole::LoraDown,
            LoraFormat::StandardLora,
            true,
        ),
        (
            ".curve_B",
            H3AdapterRole::LoraUp,
            LoraFormat::StandardLora,
            true,
        ),
        (
            ".lora_alpha",
            H3AdapterRole::Alpha,
            LoraFormat::StandardLora,
            false,
        ),
        (
            ".alpha",
            H3AdapterRole::Alpha,
            LoraFormat::StandardLora,
            false,
        ),
        (
            ".lora_magnitude_vector",
            H3AdapterRole::DoraMagnitude,
            LoraFormat::Dora,
            false,
        ),
        (
            ".dora_scale",
            H3AdapterRole::DoraMagnitude,
            LoraFormat::Dora,
            false,
        ),
        (
            ".lokr_w1_a.weight",
            H3AdapterRole::LokrW1A,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w1_b.weight",
            H3AdapterRole::LokrW1B,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w2_a.weight",
            H3AdapterRole::LokrW2A,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w2_b.weight",
            H3AdapterRole::LokrW2B,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w1.weight",
            H3AdapterRole::LokrW1,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w2.weight",
            H3AdapterRole::LokrW2,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w1_a",
            H3AdapterRole::LokrW1A,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w1_b",
            H3AdapterRole::LokrW1B,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w2_a",
            H3AdapterRole::LokrW2A,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w2_b",
            H3AdapterRole::LokrW2B,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w1",
            H3AdapterRole::LokrW1,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_w2",
            H3AdapterRole::LokrW2,
            LoraFormat::LycorisLokr,
            false,
        ),
        (
            ".lokr_rows",
            H3AdapterRole::LokrRows,
            LoraFormat::LycorisLokr,
            false,
        ),
    ] {
        if let Some(prefix) = key.strip_suffix(suffix) {
            return Some((prefix, role, None, fmt, is_curve));
        }
    }

    // 3. AdaLN curve table (`*.adaln_curve.table` or `*.adaln_proj.linear.table`).
    if let Some(prefix) = key.strip_suffix(".table")
        && (prefix.ends_with(".adaln_curve") || prefix.ends_with(".adaln_proj.linear"))
    {
        return Some((
            prefix,
            H3AdapterRole::AdalnCurveTable,
            None,
            LoraFormat::StandardLora,
            true,
        ));
    }

    None
}

// ============================================================================
// LyCORIS LoKr Kronecker Factorization (`kron(W1, W2)`)
// ============================================================================

/// One factor matrix in a LyCORIS LoKr layer: either dense `[rows, cols]` or low-rank
/// `a [rows, rank] @ b [rank, cols]`.
#[derive(Debug, Clone, PartialEq)]
pub enum LokrFactor {
    Full {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Decomposed {
        rows: usize,
        cols: usize,
        rank: usize,
        a: Vec<f32>,
        b: Vec<f32>,
    },
}

impl LokrFactor {
    pub fn rows(&self) -> usize {
        match self {
            Self::Full { rows, .. } | Self::Decomposed { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Full { cols, .. } | Self::Decomposed { cols, .. } => *cols,
        }
    }

    pub fn decomposed_rank(&self) -> Option<usize> {
        match self {
            Self::Full { .. } => None,
            Self::Decomposed { rank, .. } => Some(*rank),
        }
    }

    /// Materialize this factor as row-major `[rows, cols]` in `f64` for exact Kronecker product.
    pub fn materialize_f64(&self) -> Result<Vec<f64>> {
        match self {
            Self::Full { rows, cols, data } => {
                if *rows == 0 || *cols == 0 {
                    return Err(MinimaxH3Error::Config(format!(
                        "LoKr full factor dims must be positive, got [{rows}, {cols}]"
                    )));
                }
                let expected = rows.checked_mul(*cols).ok_or_else(|| {
                    MinimaxH3Error::Config(format!("LoKr full factor [{rows}, {cols}] overflows usize"))
                })?;
                if data.len() != expected {
                    return Err(MinimaxH3Error::Config(format!(
                        "LoKr full factor len {} != [{rows}, {cols}] ({expected})",
                        data.len()
                    )));
                }
                Ok(data.iter().map(|&v| f64::from(v)).collect())
            }
            Self::Decomposed {
                rows,
                cols,
                rank,
                a,
                b,
            } => {
                if *rows == 0 || *cols == 0 || *rank == 0 {
                    return Err(MinimaxH3Error::Config(format!(
                        "LoKr decomposed factor dims must be positive, got [{rows}, {rank}] @ [{rank}, {cols}]"
                    )));
                }
                let expected_a = rows.checked_mul(*rank).ok_or_else(|| {
                    MinimaxH3Error::Config(format!("LoKr factor a [{rows}, {rank}] overflows usize"))
                })?;
                let expected_b = rank.checked_mul(*cols).ok_or_else(|| {
                    MinimaxH3Error::Config(format!("LoKr factor b [{rank}, {cols}] overflows usize"))
                })?;
                let expected_out = rows.checked_mul(*cols).ok_or_else(|| {
                    MinimaxH3Error::Config(format!("LoKr factor out [{rows}, {cols}] overflows usize"))
                })?;
                if a.len() != expected_a || b.len() != expected_b {
                    return Err(MinimaxH3Error::Config(format!(
                        "LoKr decomposed factor len mismatch: a={} ([{rows},{rank}]), b={} ([{rank},{cols}])",
                        a.len(),
                        b.len()
                    )));
                }
                let mut out = vec![0.0_f64; expected_out];
                for r in 0..*rows {
                    for k in 0..*rank {
                        let av = f64::from(a[r * rank + k]);
                        let b_row = &b[k * cols..(k + 1) * cols];
                        let dst = &mut out[r * cols..(r + 1) * cols];
                        for (d, &bv) in dst.iter_mut().zip(b_row.iter()) {
                            *d += av * f64::from(bv);
                        }
                    }
                }
                Ok(out)
            }
        }
    }
}

/// One parsed LyCORIS LoKr layer (`ΔW = (alpha / r) * kron(W1, W2)[row_indices, :]`).
#[derive(Debug, Clone, PartialEq)]
pub struct H3LokrLayer {
    pub target_module: String,
    pub w1: LokrFactor,
    pub w2: LokrFactor,
    /// Optional explicit alpha (defaults to `rank`, matching `crates/tensord/src/adapter.rs`).
    pub alpha: Option<f32>,
    /// Optional output row index selection (used for QKV 3-way splits, SwiGLU half-swaps, or `lokr_rows`).
    pub row_indices: Option<Vec<usize>>,
}

impl H3LokrLayer {
    /// Effective LoKr rank: decomposed `W2` rank, else decomposed `W1` rank, else `1`.
    pub fn effective_rank(&self) -> usize {
        self.w2
            .decomposed_rank()
            .or_else(|| self.w1.decomposed_rank())
            .unwrap_or(1)
    }

    /// Intrinsic scale `alpha / rank` (defaults to `1.0` when `alpha` is omitted).
    pub fn intrinsic_scale(&self) -> f32 {
        let r = self.effective_rank() as f32;
        self.alpha.unwrap_or(r) / r
    }

    /// Output row count after optional `row_indices` selection (checked against overflow).
    pub fn checked_out_features(&self) -> Result<usize> {
        match &self.row_indices {
            Some(rows) => Ok(rows.len()),
            None => self.w1.rows().checked_mul(self.w2.rows()).ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "LoKr layer {:?}: w1.rows({}) * w2.rows({}) overflows usize",
                    self.target_module,
                    self.w1.rows(),
                    self.w2.rows()
                ))
            }),
        }
    }

    /// Input column count `w1.cols() * w2.cols()` (checked against overflow).
    pub fn checked_in_features(&self) -> Result<usize> {
        self.w1.cols().checked_mul(self.w2.cols()).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "LoKr layer {:?}: w1.cols({}) * w2.cols({}) overflows usize",
                self.target_module,
                self.w1.cols(),
                self.w2.cols()
            ))
        })
    }

    /// Output row count after optional `row_indices` selection.
    pub fn out_features(&self) -> usize {
        self.row_indices
            .as_ref()
            .map_or_else(|| self.w1.rows().saturating_mul(self.w2.rows()), Vec::len)
    }

    /// Input column count `w1.cols() * w2.cols()`.
    pub fn in_features(&self) -> usize {
        self.w1.cols().saturating_mul(self.w2.cols())
    }

    /// Accumulate `strength * (alpha / r) * kron(W1, W2)[row_indices, :]` directly into `acc`
    /// (`[out_features, in_features]` row-major `f64`) in exact `O(out_features * in_features)` time
    /// and `O(a*b + c*d)` memory (never materializing a full dense identity factor!).
    pub fn accumulate_into_f64(
        &self,
        acc: &mut [f64],
        out_features: usize,
        in_features: usize,
        strength: f32,
    ) -> Result<()> {
        if !strength.is_finite() {
            return Err(MinimaxH3Error::Config(format!(
                "LoKr layer {:?} has non-finite strength {strength}",
                self.target_module
            )));
        }
        let (a, b) = (self.w1.rows(), self.w1.cols());
        let (c, d) = (self.w2.rows(), self.w2.cols());
        if a == 0 || b == 0 || c == 0 || d == 0 {
            return Err(MinimaxH3Error::Config(format!(
                "LoKr layer {:?}: factor dimensions must be positive (w1=[{a},{b}], w2=[{c},{d}])",
                self.target_module
            )));
        }
        let full_out = a.checked_mul(c).ok_or_else(|| {
            MinimaxH3Error::Config(format!("LoKr layer {:?}: a({a}) * c({c}) overflows", self.target_module))
        })?;
        let in_f = b.checked_mul(d).ok_or_else(|| {
            MinimaxH3Error::Config(format!("LoKr layer {:?}: b({b}) * d({d}) overflows", self.target_module))
        })?;
        let out_f = self.checked_out_features()?;
        if out_f != out_features || in_f != in_features {
            return Err(MinimaxH3Error::Config(format!(
                "LoKr layer {:?} shape [{out_f}, {in_f}] does not match base weight [{out_features}, {in_features}]",
                self.target_module
            )));
        }
        let expected_acc = out_features.checked_mul(in_features).ok_or_else(|| {
            MinimaxH3Error::Config(format!("LoKr layer {:?}: output size overflow", self.target_module))
        })?;
        if acc.len() != expected_acc {
            return Err(MinimaxH3Error::Config(format!(
                "LoKr layer {:?}: acc len {} != [{out_features}, {in_features}] ({expected_acc})",
                self.target_module,
                acc.len()
            )));
        }
        let m1 = self.w1.materialize_f64()?;
        let m2 = self.w2.materialize_f64()?;
        let scale = f64::from(self.intrinsic_scale()) * f64::from(strength);
        if !scale.is_finite() {
            return Err(MinimaxH3Error::Config(format!(
                "LoKr layer {:?} has non-finite scale {scale}",
                self.target_module
            )));
        }

        if let Some(ref rows) = self.row_indices {
            for &row in rows {
                if row >= full_out {
                    return Err(MinimaxH3Error::Config(format!(
                        "LoKr layer {:?} row index {row} out of bounds for {full_out}",
                        self.target_module
                    )));
                }
            }
            for (dst_r, &src_r) in rows.iter().enumerate() {
                let i = src_r / c;
                let k = src_r % c;
                let out_row = &mut acc[dst_r * in_f..(dst_r + 1) * in_f];
                for j in 0..b {
                    let s_w1 = scale * m1[i * b + j];
                    for l in 0..d {
                        out_row[j * d + l] += s_w1 * m2[k * d + l];
                    }
                }
            }
        } else {
            for src_r in 0..full_out {
                let i = src_r / c;
                let k = src_r % c;
                let out_row = &mut acc[src_r * in_f..(src_r + 1) * in_f];
                for j in 0..b {
                    let s_w1 = scale * m1[i * b + j];
                    for l in 0..d {
                        out_row[j * d + l] += s_w1 * m2[k * d + l];
                    }
                }
            }
        }
        Ok(())
    }

    /// Expand `ΔW = (alpha / r) * kron(W1, W2)` into row-major `[out_features, in_features]` (`f32`),
    /// applying any `row_indices` permutation/slice.
    pub fn expand_dense_delta(&self) -> Result<Vec<f32>> {
        let out_f = self.checked_out_features()?;
        let in_f = self.checked_in_features()?;
        let total = out_f.checked_mul(in_f).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "LoKr layer {:?}: dense delta [{out_f}, {in_f}] overflows usize",
                self.target_module
            ))
        })?;
        let mut acc = vec![0.0_f64; total];
        self.accumulate_into_f64(&mut acc, out_f, in_f, 1.0)?;
        Ok(acc.into_iter().map(|v| v as f32).collect())
    }

    /// Size-guarded conversion of a small LoKr layer (`min(out, in) <= 2048`) into a dense-rank
    /// [`LoraLayerDelta`] for interoperability with [`strassen::v1::adapter::LoraSet`].
    ///
    /// For production H3 weights (e.g. `5376 × 28672`), prefer [`H3AdapterStack::bake_f32_weight`]
    /// / [`H3AdapterStack::bake_bf16_weight`], which bake `kron(W1, W2)` directly in `O(out * in)`
    /// without allocating an `O(min(out, in)^2)` identity matrix.
    pub fn to_lora_layer_delta(&self) -> Result<LoraLayerDelta> {
        const MAX_IDENTITY_RANK: usize = 2048;
        let out_f = self.checked_out_features()?;
        let in_f = self.checked_in_features()?;
        let min_dim = out_f.min(in_f);
        if min_dim > MAX_IDENTITY_RANK {
            return Err(MinimaxH3Error::Config(format!(
                "LoKr layer {:?} [{out_f}, {in_f}] exceeds to_lora_layer_delta identity rank guard ({min_dim} > {MAX_IDENTITY_RANK}); use H3AdapterStack::bake_*_weight for O(out*in) direct baking",
                self.target_module
            )));
        }
        let dense = self.expand_dense_delta()?;
        let eye_elems = min_dim.checked_mul(min_dim).ok_or_else(|| {
            MinimaxH3Error::Config("LoKr identity matrix size overflows usize".into())
        })?;
        let mut eye = vec![0.0_f32; eye_elems];
        for i in 0..min_dim {
            eye[i * min_dim + i] = 1.0;
        }
        if in_f <= out_f {
            Ok(LoraLayerDelta::new(
                self.target_module.clone(),
                in_f,
                out_f,
                in_f,
                in_f as f32,
                eye,
                dense,
                None,
                LoraFormat::LycorisLokr,
            )?)
        } else {
            Ok(LoraLayerDelta::new(
                self.target_module.clone(),
                in_f,
                out_f,
                out_f,
                out_f as f32,
                dense,
                eye,
                None,
                LoraFormat::LycorisLokr,
            )?)
        }
    }
}

// ============================================================================
// AdaLN Curve Delta (`Open-H3-Regenerate-2K` / LMS Sharp `CurveAdapter`)
// ============================================================================

/// Per-block AdaLN curve branch (`transformer_blocks.{block_index}.adaln_curve`):
/// `delta(t) = strength * (lora_b @ (lora_a @ lerp(table, t)))` of shape `[3 * 6 * hidden_size]`.
///
/// Exact port of `packages/minimax-h3/minimax_h3/preparation/kernel.py::CurveAdapter` (`CurveLinear`).
#[derive(Debug, Clone, PartialEq)]
pub struct H3AdalnCurveDelta {
    pub block_index: usize,
    pub hidden_size: usize,
    pub rank: usize,
    pub curve_dim: usize,
    pub points: usize,
    /// `[points, curve_dim]` FP32 lookup table (typically `[1025, 8]`).
    pub table: Vec<f32>,
    /// `[rank, curve_dim]` FP32 down projection (`lora_A` / `curve_A`).
    pub lora_a: Vec<f32>,
    /// `[18 * hidden_size, rank]` FP32 up projection (`lora_B` / `curve_B`).
    pub lora_b: Vec<f32>,
    pub scale: f32,
}

impl H3AdalnCurveDelta {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        block_index: usize,
        hidden_size: usize,
        rank: usize,
        points: usize,
        curve_dim: usize,
        table: Vec<f32>,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
        scale: f32,
    ) -> Result<Self> {
        if points < 2 || curve_dim == 0 || rank == 0 || hidden_size == 0 {
            return Err(MinimaxH3Error::Config(format!(
                "invalid AdaLN curve dims block={block_index} hidden={hidden_size} rank={rank} points={points} curve_dim={curve_dim}"
            )));
        }
        let out_width = 18usize.checked_mul(hidden_size).ok_or_else(|| {
            MinimaxH3Error::Config(format!("AdaLN curve hidden_size {hidden_size} overflows 18*hidden"))
        })?;
        let expected_table = points.checked_mul(curve_dim).ok_or_else(|| {
            MinimaxH3Error::Config("AdaLN curve table size overflows usize".into())
        })?;
        let expected_a = rank.checked_mul(curve_dim).ok_or_else(|| {
            MinimaxH3Error::Config("AdaLN curve lora_A size overflows usize".into())
        })?;
        let expected_b = out_width.checked_mul(rank).ok_or_else(|| {
            MinimaxH3Error::Config("AdaLN curve lora_B size overflows usize".into())
        })?;
        if table.len() != expected_table {
            return Err(MinimaxH3Error::Config(format!(
                "AdaLN curve table len {} != [{points}, {curve_dim}] ({expected_table})",
                table.len()
            )));
        }
        if lora_a.len() != expected_a {
            return Err(MinimaxH3Error::Config(format!(
                "AdaLN curve lora_A len {} != [{rank}, {curve_dim}] ({expected_a})",
                lora_a.len()
            )));
        }
        if lora_b.len() != expected_b {
            return Err(MinimaxH3Error::Config(format!(
                "AdaLN curve lora_B len {} != [{out_width}, {rank}] ({expected_b})",
                lora_b.len()
            )));
        }
        if !scale.is_finite() {
            return Err(MinimaxH3Error::Config(format!(
                "AdaLN curve scale {scale} must be finite"
            )));
        }
        Ok(Self {
            block_index,
            hidden_size,
            rank,
            curve_dim,
            points,
            table,
            lora_a,
            lora_b,
            scale,
        })
    }

    /// Interpolate the curve table at timestep `t in [0, 1]` matching
    /// `kernel.py::precompute_curve_tables` (`clamp(t, 0, 1) * (points - 1)`, linear interp).
    pub fn curve_coordinates(&self, timestep: f32) -> Vec<f32> {
        let t = timestep.clamp(0.0, 1.0);
        let pos = t * ((self.points - 1) as f32);
        let low = (pos.floor() as usize).min(self.points - 2);
        let frac = pos - (low as f32);
        let row0 = &self.table[low * self.curve_dim..(low + 1) * self.curve_dim];
        let row1 = &self.table[(low + 1) * self.curve_dim..(low + 2) * self.curve_dim];
        row0.iter()
            .zip(row1.iter())
            .map(|(&a, &b)| a + frac * (b - a))
            .collect()
    }

    /// Evaluate the full 3-modality modulation delta `[3 * 6 * hidden_size]` at `timestep`
    /// in strict FP32 (matching `CurveLinear` order).
    pub fn eval_block_delta(&self, timestep: f32, strength: f32) -> Vec<f32> {
        let coords = self.curve_coordinates(timestep);
        let mut mid = vec![0.0_f32; self.rank];
        for (r, slot) in mid.iter_mut().enumerate() {
            let a_row = &self.lora_a[r * self.curve_dim..(r + 1) * self.curve_dim];
            let mut acc = 0.0_f32;
            for (&a, &c) in a_row.iter().zip(coords.iter()) {
                acc += a * c;
            }
            *slot = acc;
        }
        let eff = self.scale * strength;
        let out_width = 3 * 6 * self.hidden_size;
        let mut out = vec![0.0_f32; out_width];
        for (o, slot) in out.iter_mut().enumerate() {
            let b_row = &self.lora_b[o * self.rank..(o + 1) * self.rank];
            let mut acc = 0.0_f32;
            for (&b, &m) in b_row.iter().zip(mid.iter()) {
                acc += b * m;
            }
            *slot = acc * eff;
        }
        out
    }

    /// Evaluate the `[6 * hidden_size]` modulation delta for one `(timestep, token_tag)` pair.
    pub fn eval_modality_delta(
        &self,
        timestep: f32,
        token_tag: u8,
        strength: f32,
    ) -> Result<Vec<f32>> {
        if !timestep.is_finite() {
            return Err(MinimaxH3Error::Schedule(format!(
                "AdaLN curve refuses non-finite timestep {timestep}"
            )));
        }
        if !strength.is_finite() {
            return Err(MinimaxH3Error::Config(format!(
                "AdaLN curve refuses non-finite strength {strength}"
            )));
        }
        if u64::from(token_tag) >= H3_MODALITY_NUM {
            return Err(MinimaxH3Error::Config(format!(
                "invalid MiniMax-H3 modality tag {token_tag} (expected 0=video, 1=text, 2=audio)"
            )));
        }
        let full = self.eval_block_delta(timestep, strength);
        let stride = 6 * self.hidden_size;
        let start = usize::from(token_tag) * stride;
        Ok(full[start..start + stride].to_vec())
    }
}

// ============================================================================
// H3 Adapter Loader (LoRA + DoRA + LoKr + QKV Split + SwiGLU Half-Swap + Curves)
// ============================================================================

/// Kind of adapter loaded into an [`H3AdapterStack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3AdapterKind {
    Pdd8Turbo,
    Plate(PlateMode),
    Orb360,
    Regenerate2k,
    User,
}

/// One loaded MiniMax-H3 adapter ready to compose into a [`LoraSet`] + LoKr layers + AdaLN curves.
#[derive(Debug, Clone)]
pub struct H3LoadedAdapter {
    pub name: String,
    pub kind: H3AdapterKind,
    pub strength: f32,
    pub adapter: LoraAdapter,
    /// LyCORIS LoKr layers keyed by canonical target module path (baked directly in `O(out * in)`
    /// without materializing `O(min(out, in)^2)` identity matrices).
    pub lokr_layers: BTreeMap<String, Vec<H3LokrLayer>>,
    pub adaln_curves: BTreeMap<usize, H3AdalnCurveDelta>,
}

/// Ordered stack of MiniMax-H3 adapters (e.g. `PDD-8 Turbo` + `Plate LoRA` + `Orb360` + `User`).
///
/// Preserves deterministic merge order and composes cleanly onto `strassen::v1::adapter::LoraSet`.
#[derive(Debug, Clone, Default)]
pub struct H3AdapterStack {
    entries: Vec<H3LoadedAdapter>,
}

impl H3AdapterStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, entry: H3LoadedAdapter) {
        self.entries.push(entry);
    }

    pub fn with_entry(mut self, entry: H3LoadedAdapter) -> Self {
        self.entries.push(entry);
        self
    }

    pub fn push_lora_adapter(
        &mut self,
        kind: H3AdapterKind,
        adapter: LoraAdapter,
    ) {
        let name = adapter.name.clone();
        let strength = adapter.strength;
        self.entries.push(H3LoadedAdapter {
            name,
            kind,
            strength,
            adapter,
            lokr_layers: BTreeMap::new(),
            adaln_curves: BTreeMap::new(),
        });
    }

    pub fn with_lora_adapter(mut self, kind: H3AdapterKind, adapter: LoraAdapter) -> Self {
        self.push_lora_adapter(kind, adapter);
        self
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[H3LoadedAdapter] {
        &self.entries
    }

    /// Compose every stacked adapter (in exact push order) into a `strassen::v1::adapter::LoraSet`.
    pub fn to_lora_set(&self) -> LoraSet {
        let mut set = LoraSet::empty();
        for entry in &self.entries {
            set.push(entry.adapter.clone());
        }
        set
    }

    /// Sum all active AdaLN curve deltas targeting `(block_index, timestep, token_tag)`.
    /// Returns `Ok(None)` when no adapter in the stack carries an AdaLN curve for `block_index`.
    pub fn adaln_curve_delta(
        &self,
        block_index: usize,
        timestep: f32,
        token_tag: u8,
    ) -> Result<Option<Vec<f32>>> {
        let mut acc: Option<Vec<f32>> = None;
        for entry in &self.entries {
            if entry.strength == 0.0 {
                continue;
            }
            if let Some(curve) = entry.adaln_curves.get(&block_index) {
                let d = curve.eval_modality_delta(timestep, token_tag, entry.strength)?;
                match &mut acc {
                    Some(sum) => {
                        if sum.len() != d.len() {
                            return Err(MinimaxH3Error::Config(format!(
                                "conflicting AdaLN curve hidden widths for block {block_index}: {} vs {}",
                                sum.len(),
                                d.len()
                            )));
                        }
                        for (s, v) in sum.iter_mut().zip(d.iter()) {
                            *s += v;
                        }
                    }
                    None => acc = Some(d),
                }
            }
        }
        Ok(acc)
    }

    /// Returns `true` if any active entry in the stack carries a LoKr layer targeting `module_key`.
    fn has_lokr_for(&self, module_key: &str) -> bool {
        let canon = canonicalize_module_key(module_key);
        self.entries.iter().any(|e| {
            e.strength != 0.0
                && e.lokr_layers
                    .get(&canon)
                    .is_some_and(|list| !list.is_empty())
        })
    }

    fn bake_into_f64(
        &self,
        module_key: &str,
        acc: &mut [f64],
        out_features: usize,
        in_features: usize,
    ) -> Result<()> {
        let canon = canonicalize_module_key(module_key);
        for entry in &self.entries {
            if entry.strength == 0.0 {
                continue;
            }
            if let Some(layer) = entry.adapter.get(&canon) {
                apply_lora_layer_f64(
                    &entry.name,
                    &canon,
                    acc,
                    out_features,
                    in_features,
                    layer,
                    entry.adapter.strength,
                )?;
            }
            if let Some(lokrs) = entry.lokr_layers.get(&canon) {
                for lokr in lokrs {
                    lokr.accumulate_into_f64(acc, out_features, in_features, entry.strength)?;
                }
            }
        }
        Ok(())
    }

    /// Eagerly bake all stacked adapters (LoRA + DoRA + LoKr) into an F32 `[out, in]` weight matrix
    /// in exact deterministic stack order (`O(out * in)` for LoKr layers).
    pub fn bake_f32_weight(
        &self,
        module_key: &str,
        base: &[f32],
        out_features: usize,
        in_features: usize,
    ) -> Result<Vec<f32>> {
        if !self.has_lokr_for(module_key) {
            return Ok(self
                .to_lora_set()
                .bake_f32_weight(module_key, base, out_features, in_features)?);
        }
        let expected = out_features.checked_mul(in_features).ok_or_else(|| {
            MinimaxH3Error::Config("adapter bake weight size overflows usize".into())
        })?;
        if base.len() != expected {
            return Err(MinimaxH3Error::Config(format!(
                "adapter bake {module_key:?}: base f32 len {} != [{out_features}, {in_features}] ({expected})",
                base.len()
            )));
        }
        let mut acc: Vec<f64> = base.iter().map(|&v| f64::from(v)).collect();
        self.bake_into_f64(module_key, &mut acc, out_features, in_features)?;
        Ok(acc.into_iter().map(|v| v as f32).collect())
    }

    /// Eagerly bake all stacked adapters (LoRA + DoRA + LoKr) into a BF16 `[out, in]` weight buffer
    /// in exact deterministic stack order (`O(out * in)` for LoKr layers).
    pub fn bake_bf16_weight(
        &self,
        module_key: &str,
        base_le_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Vec<u8>> {
        if !self.has_lokr_for(module_key) {
            return Ok(self
                .to_lora_set()
                .bake_bf16_weight(module_key, base_le_bytes, out_features, in_features)?);
        }
        let expected_elems = out_features.checked_mul(in_features).ok_or_else(|| {
            MinimaxH3Error::Config("adapter bake weight size overflows usize".into())
        })?;
        let expected_bytes = expected_elems.checked_mul(2).ok_or_else(|| {
            MinimaxH3Error::Config("adapter bake byte size overflows usize".into())
        })?;
        if base_le_bytes.len() != expected_bytes {
            return Err(MinimaxH3Error::Config(format!(
                "adapter bake {module_key:?}: base bf16 byte len {} != [{out_features}, {in_features}] ({expected_bytes} B)",
                base_le_bytes.len()
            )));
        }
        let mut acc = Vec::with_capacity(expected_elems);
        for &[lo, hi] in base_le_bytes.as_chunks::<2>().0 {
            acc.push(f64::from(bf16_bits_to_f32(u16::from_le_bytes([lo, hi]))));
        }
        self.bake_into_f64(module_key, &mut acc, out_features, in_features)?;
        let mut out = Vec::with_capacity(expected_bytes);
        for v in acc {
            out.extend_from_slice(&f32_to_bf16_bits(v as f32).to_le_bytes());
        }
        Ok(out)
    }
}

fn apply_lora_layer_f64(
    adapter_name: &str,
    module_key: &str,
    acc: &mut [f64],
    out_features: usize,
    in_features: usize,
    layer: &LoraLayerDelta,
    strength: f32,
) -> Result<()> {
    if layer.out_features != out_features || layer.in_features != in_features {
        return Err(MinimaxH3Error::Config(format!(
            "LoRA adapter {adapter_name:?} layer {module_key:?} shape [{}, {}] does not match base weight [{out_features}, {in_features}]",
            layer.out_features, layer.in_features
        )));
    }
    if !strength.is_finite() || !layer.alpha.is_finite() {
        return Err(MinimaxH3Error::Config(format!(
            "LoRA adapter {adapter_name:?} layer {module_key:?} has non-finite scale/strength"
        )));
    }
    let rank = layer.rank;
    let lora_scale = f64::from(layer.alpha / (rank as f32));
    if let Some(ref mag) = layer.dora_magnitude {
        let s = f64::from(strength);
        let mut v_row = vec![0.0_f64; in_features];
        for o in 0..out_features {
            let row = &mut acc[o * in_features..(o + 1) * in_features];
            v_row.copy_from_slice(row);
            let b_row = &layer.up[o * rank..(o + 1) * rank];
            for (r, &b_val) in b_row.iter().enumerate() {
                let s_b = lora_scale * f64::from(b_val);
                if s_b == 0.0 {
                    continue;
                }
                let a_row = &layer.down[r * in_features..(r + 1) * in_features];
                for (dst, &a_val) in v_row.iter_mut().zip(a_row.iter()) {
                    *dst += s_b * f64::from(a_val);
                }
            }
            let norm = v_row.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let m = f64::from(mag[o]);
            for (w, &v_val) in row.iter_mut().zip(v_row.iter()) {
                let d_val = if norm > 0.0 { (m / norm) * v_val } else { v_val };
                *w += s * (d_val - *w);
            }
        }
    } else {
        let eff = lora_scale * f64::from(strength);
        for o in 0..out_features {
            let row = &mut acc[o * in_features..(o + 1) * in_features];
            let b_row = &layer.up[o * rank..(o + 1) * rank];
            for (r, &b_val) in b_row.iter().enumerate() {
                let s_b = eff * f64::from(b_val);
                if s_b == 0.0 {
                    continue;
                }
                let a_row = &layer.down[r * in_features..(r + 1) * in_features];
                for (dst, &a_val) in row.iter_mut().zip(a_row.iter()) {
                    *dst += s_b * f64::from(a_val);
                }
            }
        }
    }
    Ok(())
}

/// Load a MiniMax-H3 adapter (PEFT, Diffusers, Kohya, ComfyUI, Plate, `orb360`, DoRA, LoKr, or
/// AdaLN curve) from `.safetensors` bytes into a validated [`H3LoadedAdapter`].
///
/// Automatically applies `h3.lora.json` remapping:
/// - `qkv_proj` -> 3-way split into `to_q`, `to_k`, `to_v` (splitting `lora_B`, DoRA magnitude, and LoKr rows).
/// - `mlp.fc1` -> `ff.net.0.proj` with SwiGLU half-swap (`[gate | up]` -> `[up | gate]`).
/// - `out_proj` -> `to_out.0`, `mlp.fc2` -> `ff.net.2`.
/// - `adaln_curve` / `adaln_proj.linear.curve_{A,B}` -> [`H3AdalnCurveDelta`].
pub fn load_h3_adapter_safetensors(
    name: impl Into<String>,
    kind: H3AdapterKind,
    bytes: &[u8],
    strength: f32,
) -> Result<H3LoadedAdapter> {
    load_h3_adapter_safetensors_prefixed(name, kind, bytes, strength, None)
}

/// Variant of [`load_h3_adapter_safetensors`] that filters tensors to a specific component prefix
/// (e.g. `Some("fl2va_turbo.")` or `Some("ref2va_turbo.")` in dual-trunk PDD-8 checkpoints so the
/// two trunks never collide or overwrite one another).
pub fn load_h3_adapter_safetensors_prefixed(
    name: impl Into<String>,
    kind: H3AdapterKind,
    bytes: &[u8],
    strength: f32,
    component_prefix: Option<&str>,
) -> Result<H3LoadedAdapter> {
    let name = name.into();
    if !strength.is_finite() {
        return Err(MinimaxH3Error::Config(format!(
            "H3 adapter {name:?} strength {strength} must be finite"
        )));
    }
    let parsed = ParsedSafetensors::parse(&name, bytes)?;

    struct PartialEntry {
        mapping: H3ModuleMapping,
        format: LoraFormat,
        adapter_slot: Option<Option<String>>,
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
        dora: Option<(Vec<usize>, Vec<f32>)>,
        lokr_w1: Option<(Vec<usize>, Vec<f32>)>,
        lokr_w2: Option<(Vec<usize>, Vec<f32>)>,
        lokr_w1_a: Option<(Vec<usize>, Vec<f32>)>,
        lokr_w1_b: Option<(Vec<usize>, Vec<f32>)>,
        lokr_w2_a: Option<(Vec<usize>, Vec<f32>)>,
        lokr_w2_b: Option<(Vec<usize>, Vec<f32>)>,
        lokr_rows: Option<Vec<usize>>,
        curve_table: Option<(Vec<usize>, Vec<f32>)>,
    }

    let mut partials: BTreeMap<String, PartialEntry> = BTreeMap::new();
    let mut shared_curve_table: Option<(Vec<usize>, Vec<f32>)> = None;
    let mut overall_format = match kind {
        H3AdapterKind::Plate(_) => LoraFormat::MiniMaxPlate,
        _ => LoraFormat::StandardLora,
    };

    for key in parsed.entries.keys() {
        let effective_key = match component_prefix {
            Some(prefix) if !prefix.is_empty() => {
                if let Some(stripped) = key.strip_prefix(prefix) {
                    stripped
                } else {
                    continue;
                }
            }
            _ => key.as_str(),
        };

        // Shared ComfyUI / LMS Sharp `adaln_t_table` fallback for `adaln_proj.linear.curve_{A,B}`.
        if effective_key == "adaln_t_table"
            || effective_key.ends_with(".adaln_t_table")
        {
            let (shape, vals) = parsed.read_f32(key)?;
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} key {key:?}: contains non-finite value"
                )));
            }
            shared_curve_table = Some((shape.to_vec(), vals));
            continue;
        }

        let Some(info) = parse_h3_adapter_key(effective_key) else {
            continue;
        };
        let entry = partials
            .entry(info.raw_module.clone())
            .or_insert_with(|| PartialEntry {
                mapping: info.mapping.clone(),
                format: info.format,
                adapter_slot: None,
                down: None,
                up: None,
                alpha: None,
                dora: None,
                lokr_w1: None,
                lokr_w2: None,
                lokr_w1_a: None,
                lokr_w1_b: None,
                lokr_w2_a: None,
                lokr_w2_b: None,
                lokr_rows: None,
                curve_table: None,
            });
        // Upgrade mapping to AdalnCurve if a `.curve_A`/`.curve_B`/`.table` tensor arrives
        // after an `.alpha` tensor for the same `adaln_proj.linear` prefix.
        if matches!(info.mapping, H3ModuleMapping::AdalnCurve { .. }) {
            entry.mapping = info.mapping.clone();
        }
        // Refuse multi-slot collisions loudly instead of silently overwriting earlier slots!
        if info.role != H3AdapterRole::Alpha {
            match &entry.adapter_slot {
                None => entry.adapter_slot = Some(info.adapter_slot.clone()),
                Some(prev) if prev != &info.adapter_slot => {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} module {:?} has conflicting PEFT adapter slots {prev:?} vs {:?} (tensor {key:?})",
                        info.raw_module, info.adapter_slot
                    )));
                }
                Some(_) => {}
            }
        }
        if matches!(info.format, LoraFormat::Dora | LoraFormat::LycorisLokr) {
            entry.format = info.format;
        }
        if overall_format == LoraFormat::StandardLora {
            overall_format = info.format;
        }

        match info.role {
            H3AdapterRole::LokrRows => {
                let (shape, rows) = parsed.read_i32(key)?;
                if shape.len() != 1 {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} key {key:?}: lokr_rows must be 1D, got {shape:?}"
                    )));
                }
                let converted: Vec<usize> = rows
                    .into_iter()
                    .map(|r| {
                        usize::try_from(r).map_err(|_| {
                            MinimaxH3Error::Config(format!(
                                "H3 adapter {name:?} key {key:?}: negative lokr row {r}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                entry.lokr_rows = Some(converted);
            }
            role => {
                let (shape, vals) = parsed.read_f32(key)?;
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} key {key:?}: contains non-finite value"
                    )));
                }
                match role {
                    H3AdapterRole::LoraDown => entry.down = Some((shape.to_vec(), vals)),
                    H3AdapterRole::LoraUp => entry.up = Some((shape.to_vec(), vals)),
                    H3AdapterRole::Alpha => {
                        if vals.len() != 1 {
                            return Err(MinimaxH3Error::Config(format!(
                                "H3 adapter {name:?} key {key:?}: expected scalar alpha, got {} elems",
                                vals.len()
                            )));
                        }
                        entry.alpha = Some(vals[0]);
                    }
                    H3AdapterRole::DoraMagnitude => entry.dora = Some((shape.to_vec(), vals)),
                    H3AdapterRole::LokrW1 => entry.lokr_w1 = Some((shape.to_vec(), vals)),
                    H3AdapterRole::LokrW2 => entry.lokr_w2 = Some((shape.to_vec(), vals)),
                    H3AdapterRole::LokrW1A => entry.lokr_w1_a = Some((shape.to_vec(), vals)),
                    H3AdapterRole::LokrW1B => entry.lokr_w1_b = Some((shape.to_vec(), vals)),
                    H3AdapterRole::LokrW2A => entry.lokr_w2_a = Some((shape.to_vec(), vals)),
                    H3AdapterRole::LokrW2B => entry.lokr_w2_b = Some((shape.to_vec(), vals)),
                    H3AdapterRole::AdalnCurveTable => {
                        entry.curve_table = Some((shape.to_vec(), vals))
                    }
                    H3AdapterRole::LokrRows => unreachable!(),
                }
            }
        }
    }

    let mut layers: Vec<LoraLayerDelta> = Vec::new();
    let mut lokr_layers: BTreeMap<String, Vec<H3LokrLayer>> = BTreeMap::new();
    let mut adaln_curves: BTreeMap<usize, H3AdalnCurveDelta> = BTreeMap::new();

    for (raw_mod, p) in partials {
        if let H3ModuleMapping::AdalnCurve { block_index } = p.mapping {
            let (a_shape, a_vals) = p.down.ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} curve {raw_mod:?} missing lora_A / curve_A"
                ))
            })?;
            let (b_shape, b_vals) = p.up.ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} curve {raw_mod:?} missing lora_B / curve_B"
                ))
            })?;
            let (t_shape, t_vals) = p
                .curve_table
                .or_else(|| shared_curve_table.clone())
                .ok_or_else(|| {
                    MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} curve {raw_mod:?} missing .table (or shared adaln_t_table) tensor"
                    ))
                })?;
            if a_shape.len() != 2 || b_shape.len() != 2 || t_shape.len() != 2 {
                return Err(MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} curve {raw_mod:?} expects 2D tensors"
                )));
            }
            let (rank_a, curve_dim) = (a_shape[0], a_shape[1]);
            let (out_width, rank_b) = (b_shape[0], b_shape[1]);
            if rank_a != rank_b || t_shape[1] != curve_dim || !out_width.is_multiple_of(18) {
                return Err(MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} curve {raw_mod:?} shape mismatch: A={a_shape:?} B={b_shape:?} table={t_shape:?}"
                )));
            }
            let hidden_size = out_width / 18;
            let scale = p.alpha.map_or(1.0, |a| a / (rank_a as f32));
            let curve = H3AdalnCurveDelta::new(
                block_index,
                hidden_size,
                rank_a,
                t_shape[0],
                curve_dim,
                t_vals,
                a_vals,
                b_vals,
                scale,
            )?;
            adaln_curves.insert(block_index, curve);
            continue;
        }

        let is_lokr = p.lokr_w1.is_some()
            || p.lokr_w2.is_some()
            || p.lokr_w1_a.is_some()
            || p.lokr_w1_b.is_some()
            || p.lokr_w2_a.is_some()
            || p.lokr_w2_b.is_some()
            || p.lokr_rows.is_some();

        if is_lokr {
            if p.down.is_some() || p.up.is_some() || p.dora.is_some() {
                return Err(MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} module {raw_mod:?} mixes LoRA/DoRA and LoKr tensors"
                )));
            }
            let w1 = assemble_lokr_factor(&name, &raw_mod, "w1", p.lokr_w1, p.lokr_w1_a, p.lokr_w1_b)?;
            let w2 = assemble_lokr_factor(&name, &raw_mod, "w2", p.lokr_w2, p.lokr_w2_a, p.lokr_w2_b)?;
            let full_out = w1.rows().checked_mul(w2.rows()).ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} LoKr {raw_mod:?}: w1.rows * w2.rows overflows usize"
                ))
            })?;
            let _ = w1.cols().checked_mul(w2.cols()).ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} LoKr {raw_mod:?}: w1.cols * w2.cols overflows usize"
                ))
            })?;
            let base_rows: Option<Vec<usize>> = match p.lokr_rows {
                Some(r) => {
                    for &row in &r {
                        if row >= full_out {
                            return Err(MinimaxH3Error::Config(format!(
                                "H3 adapter {name:?} LoKr {raw_mod:?}: lokr_rows index {row} >= {full_out}"
                            )));
                        }
                    }
                    Some(r)
                }
                None => None,
            };
            match p.mapping {
                H3ModuleMapping::Direct(target) => {
                    let canon = canonicalize_module_key(&target);
                    let lokr = H3LokrLayer {
                        target_module: canon.clone(),
                        w1,
                        w2,
                        alpha: p.alpha,
                        row_indices: base_rows,
                    };
                    lokr_layers.entry(canon).or_default().push(lokr);
                }
                H3ModuleMapping::QkvSplit { to_q, to_k, to_v } => {
                    let rows_vec = base_rows.unwrap_or_else(|| (0..full_out).collect());
                    if !rows_vec.len().is_multiple_of(3) {
                        return Err(MinimaxH3Error::Config(format!(
                            "H3 adapter {name:?} qkv LoKr {raw_mod:?} output rows {} not divisible by 3",
                            rows_vec.len()
                        )));
                    }
                    let third = rows_vec.len() / 3;
                    for (idx, target) in [to_q, to_k, to_v].into_iter().enumerate() {
                        let canon = canonicalize_module_key(&target);
                        let slice = rows_vec[idx * third..(idx + 1) * third].to_vec();
                        let lokr = H3LokrLayer {
                            target_module: canon.clone(),
                            w1: w1.clone(),
                            w2: w2.clone(),
                            alpha: p.alpha,
                            row_indices: Some(slice),
                        };
                        lokr_layers.entry(canon).or_default().push(lokr);
                    }
                }
                H3ModuleMapping::SwiGluHalfSwap(target) => {
                    let rows_vec = base_rows.unwrap_or_else(|| (0..full_out).collect());
                    if !rows_vec.len().is_multiple_of(2) {
                        return Err(MinimaxH3Error::Config(format!(
                            "H3 adapter {name:?} fc1 LoKr {raw_mod:?} output rows {} not even",
                            rows_vec.len()
                        )));
                    }
                    let half = rows_vec.len() / 2;
                    let mut swapped = Vec::with_capacity(rows_vec.len());
                    swapped.extend_from_slice(&rows_vec[half..]);
                    swapped.extend_from_slice(&rows_vec[..half]);
                    let canon = canonicalize_module_key(&target);
                    let lokr = H3LokrLayer {
                        target_module: canon.clone(),
                        w1,
                        w2,
                        alpha: p.alpha,
                        row_indices: Some(swapped),
                    };
                    lokr_layers.entry(canon).or_default().push(lokr);
                }
                H3ModuleMapping::AdalnCurve { .. } => unreachable!(),
            }
            continue;
        }

        // Standard LoRA / DoRA layer.
        let (down_shape, down) = p.down.ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} module {raw_mod:?} missing lora_A / lora_down"
            ))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} module {raw_mod:?} missing lora_B / lora_up"
            ))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 {
            return Err(MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} module {raw_mod:?}: expected 2D LoRA weights, got down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank_a, in_f) = (down_shape[0], down_shape[1]);
        let (out_f, rank_b) = (up_shape[0], up_shape[1]);
        if rank_a == 0 || rank_a != rank_b {
            return Err(MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} module {raw_mod:?}: rank mismatch down={rank_a} vs up={rank_b}"
            )));
        }
        let dora_mag = match p.dora {
            Some((m_shape, m_vals)) => {
                let valid = (m_shape.len() == 1 && m_shape[0] == out_f)
                    || (m_shape.len() == 2 && m_shape[0] == out_f && m_shape[1] == 1);
                if !valid {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} module {raw_mod:?}: DoRA magnitude shape {m_shape:?} does not match out_features={out_f}"
                    )));
                }
                Some(m_vals)
            }
            None => None,
        };
        let alpha = p.alpha.unwrap_or(rank_a as f32);

        match p.mapping {
            H3ModuleMapping::Direct(target) => {
                layers.push(LoraLayerDelta::new(
                    target,
                    in_f,
                    out_f,
                    rank_a,
                    alpha,
                    down,
                    up,
                    dora_mag,
                    p.format,
                )?);
            }
            H3ModuleMapping::QkvSplit { to_q, to_k, to_v } => {
                if !out_f.is_multiple_of(3) {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} fused qkv_proj {raw_mod:?} out_features={out_f} not divisible by 3"
                    )));
                }
                let third = out_f / 3;
                let up_chunk = third.checked_mul(rank_a).ok_or_else(|| {
                    MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} qkv {raw_mod:?}: third({third}) * rank({rank_a}) overflows"
                    ))
                })?;
                for (idx, target) in [to_q, to_k, to_v].into_iter().enumerate() {
                    let up_slice = up[idx * up_chunk..(idx + 1) * up_chunk].to_vec();
                    let mag_slice = dora_mag
                        .as_ref()
                        .map(|m| m[idx * third..(idx + 1) * third].to_vec());
                    layers.push(LoraLayerDelta::new(
                        target,
                        in_f,
                        third,
                        rank_a,
                        alpha,
                        down.clone(),
                        up_slice,
                        mag_slice,
                        p.format,
                    )?);
                }
            }
            H3ModuleMapping::SwiGluHalfSwap(target) => {
                if !out_f.is_multiple_of(2) {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} mlp.fc1 {raw_mod:?} out_features={out_f} must be even for SwiGLU half-swap"
                    )));
                }
                let half = out_f / 2;
                let half_up = half.checked_mul(rank_a).ok_or_else(|| {
                    MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} fc1 {raw_mod:?}: half({half}) * rank({rank_a}) overflows"
                    ))
                })?;
                let mut swapped_up = Vec::with_capacity(up.len());
                swapped_up.extend_from_slice(&up[half_up..]);
                swapped_up.extend_from_slice(&up[..half_up]);
                let swapped_mag = dora_mag.map(|m| {
                    let mut sm = Vec::with_capacity(m.len());
                    sm.extend_from_slice(&m[half..]);
                    sm.extend_from_slice(&m[..half]);
                    sm
                });
                layers.push(LoraLayerDelta::new(
                    target,
                    in_f,
                    out_f,
                    rank_a,
                    alpha,
                    down,
                    swapped_up,
                    swapped_mag,
                    p.format,
                )?);
            }
            H3ModuleMapping::AdalnCurve { .. } => unreachable!(),
        }
    }

    let adapter = LoraAdapter::from_layers(name.clone(), overall_format, strength, layers);
    Ok(H3LoadedAdapter {
        name,
        kind,
        strength,
        adapter,
        lokr_layers,
        adaln_curves,
    })
}

fn assemble_lokr_factor(
    adapter_name: &str,
    module: &str,
    label: &str,
    full: Option<(Vec<usize>, Vec<f32>)>,
    a: Option<(Vec<usize>, Vec<f32>)>,
    b: Option<(Vec<usize>, Vec<f32>)>,
) -> Result<LokrFactor> {
    match (full, a, b) {
        (Some((shape, data)), None, None) => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                return Err(MinimaxH3Error::Config(format!(
                    "H3 adapter {adapter_name:?} LoKr {module:?}.{label}: expected non-empty 2D factor, got {shape:?}"
                )));
            }
            Ok(LokrFactor::Full {
                rows: shape[0],
                cols: shape[1],
                data,
            })
        }
        (None, Some((sa, da)), Some((sb, db))) => {
            if sa.len() != 2
                || sb.len() != 2
                || sa[0] == 0
                || sa[1] == 0
                || sb[0] == 0
                || sb[1] == 0
                || sa[1] != sb[0]
            {
                return Err(MinimaxH3Error::Config(format!(
                    "H3 adapter {adapter_name:?} LoKr {module:?}.{label}_a/b shape mismatch or zero dim: {sa:?} vs {sb:?}"
                )));
            }
            Ok(LokrFactor::Decomposed {
                rows: sa[0],
                cols: sb[1],
                rank: sa[1],
                a: da,
                b: db,
            })
        }
        _ => Err(MinimaxH3Error::Config(format!(
            "H3 adapter {adapter_name:?} LoKr {module:?}.{label}: must supply either full tensor or ({label}_a, {label}_b) pair"
        ))),
    }
}

#[cfg(test)]
pub(crate) fn build_test_safetensors(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn all_five_plate_modes_and_orb360_defaults_match_authoritative_spec() {
        let reg = plate_mode_registry();
        assert_eq!(reg.len(), 5);
        let expected = [
            (
                PlateMode::CharacterSwap,
                "character_swap",
                "alissonerdx/minimax-h3-character-swap@0.1.0",
                "body_swap:",
            ),
            (
                PlateMode::HeadSwap,
                "head_swap",
                "alissonerdx/minimax-h3-head-swap@0.1.0",
                "head_swap:",
            ),
            (
                PlateMode::StyleTransfer,
                "style_transfer",
                "alissonerdx/minimax-h3-style-transfer@0.1.0",
                "style_transfer:",
            ),
            (
                PlateMode::VfxEdit,
                "vfx_edit",
                "alissonerdx/minimax-h3-vfx-edit@0.1.0",
                "vfx_edit:",
            ),
            (
                PlateMode::MotionTransfer,
                "motion_transfer",
                "alissonerdx/minimax-h3-motion-transfer@0.1.0",
                "motion_transfer:",
            ),
        ];
        for (spec, (mode, id, mref, trigger)) in reg.iter().zip(expected.iter()) {
            assert_eq!(spec.mode, *mode);
            assert_eq!(mode.as_str(), *id);
            assert_eq!(PlateMode::parse(id).unwrap(), *mode);
            assert_eq!(spec.model_ref, *mref);
            assert_eq!(spec.trigger, *trigger);
            assert_eq!(spec.trunk, MinimaxH3Variant::Ref2va);
            assert_eq!(spec.trunk_component, "transformer_ref");
            assert_eq!(spec.extra_input_channels, 0);
            assert!(spec.uses_guide_rows);
            assert!(!spec.qwen_sees_plate);
            assert_eq!(spec.default_strength, 1.0);
        }

        let orb = Orb360Spec::default();
        assert_eq!(orb.model_ref, "matlowai/orb360@0.1.1");
        assert_eq!(orb.trunk, MinimaxH3Variant::Ref2va);
        assert_eq!(orb.trunk_component, "transformer_ref");
        assert_eq!(orb.trigger, "ORB360_CW");
        assert_eq!(orb.default_strength, 1.0);
        assert_eq!(orb.duration_s, 15);
        assert_eq!(orb.aligned_frames, 362);
        assert!(orb.silent_output);
        assert_eq!(orb.keyframe_interval, 1);
    }

    #[test]
    fn prompt_trigger_injection_is_exact_case_and_idempotent() {
        // Basic injection + idempotency across all 5 modes + ORB360.
        for mode in PlateMode::ALL {
            let p1 = inject_plate_trigger("a fox crosses snow", mode);
            assert_eq!(p1, format!("{} a fox crosses snow", mode.prompt_trigger()));
            let p2 = inject_plate_trigger(&p1, mode);
            assert_eq!(p2, p1, "trigger injection must be idempotent");
        }

        // Exact-case check (`se-124`): capitalized `Vfx_edit:` must NOT satisfy `vfx_edit:`.
        let wrong_case = inject_plate_trigger("Vfx_edit: a glowing sword", PlateMode::VfxEdit);
        assert_eq!(wrong_case, "vfx_edit: Vfx_edit: a glowing sword");

        // Trigger already present mid-prompt at token boundary must NOT duplicate.
        let mid = inject_plate_trigger("[Shot 1] vfx_edit: red fox runs", PlateMode::VfxEdit);
        assert_eq!(mid, "[Shot 1] vfx_edit: red fox runs");

        // ORB360 exact-case check.
        let orb_ok = inject_prompt_trigger("ORB360_CW. A frozen-moment orbit", H3_ORB360_TRIGGER);
        assert_eq!(orb_ok, "ORB360_CW. A frozen-moment orbit");
        let orb_wrong = inject_prompt_trigger("orb360_cw frozen orbit", H3_ORB360_TRIGGER);
        assert_eq!(orb_wrong, "ORB360_CW orb360_cw frozen orbit");
    }

    #[test]
    fn h3_qkv_three_way_split_and_swiglu_half_swap_are_exact() {
        let in_f = 4usize;
        let qkv_part = 3usize;
        let qkv_out = 3 * qkv_part; // 9 -> 3 + 3 + 3
        let fc1_half = 4usize;
        let fc1_out = 2 * fc1_half; // 8 -> swap [4..8] and [0..4]
        let rank = 2usize;

        let a_qkv: Vec<f32> = (0..(rank * in_f)).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let b_qkv: Vec<f32> = (0..(qkv_out * rank)).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let a_fc1: Vec<f32> = (0..(rank * in_f)).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let b_fc1: Vec<f32> = (0..(fc1_out * rank)).map(|i| (i as f32 + 1.0) * 0.5).collect();

        let st = build_test_safetensors(&[
            (
                "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
                "F32",
                vec![rank, in_f],
                f32_bytes(&a_qkv),
            ),
            (
                "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
                "F32",
                vec![qkv_out, rank],
                f32_bytes(&b_qkv),
            ),
            (
                "lora_unet_blocks_0_mlp_fc1.lora_down.weight",
                "F32",
                vec![rank, in_f],
                f32_bytes(&a_fc1),
            ),
            (
                "lora_unet_blocks_0_mlp_fc1.lora_up.weight",
                "F32",
                vec![fc1_out, rank],
                f32_bytes(&b_fc1),
            ),
        ]);

        let loaded =
            load_h3_adapter_safetensors("comfy_plate", H3AdapterKind::Plate(PlateMode::VfxEdit), &st, 1.0)
                .unwrap();
        let q = loaded.adapter.get("transformer_blocks.0.attn.to_q").unwrap();
        let k = loaded.adapter.get("transformer_blocks.0.attn.to_k").unwrap();
        let v = loaded.adapter.get("transformer_blocks.0.attn.to_v").unwrap();
        assert_eq!(q.down, a_qkv);
        assert_eq!(k.down, a_qkv);
        assert_eq!(v.down, a_qkv);
        assert_eq!(q.up, b_qkv[0..qkv_part * rank]);
        assert_eq!(k.up, b_qkv[qkv_part * rank..2 * qkv_part * rank]);
        assert_eq!(v.up, b_qkv[2 * qkv_part * rank..3 * qkv_part * rank]);

        // Verify SwiGLU half-swap: first half of canonical `ff.net.0.proj` is second half of `mlp.fc1`!
        let fc1 = loaded
            .adapter
            .get("transformer_blocks.0.ff.net.0.proj")
            .unwrap();
        assert_eq!(fc1.down, a_fc1);
        assert_eq!(&fc1.up[..fc1_half * rank], &b_fc1[fc1_half * rank..]);
        assert_eq!(&fc1.up[fc1_half * rank..], &b_fc1[..fc1_half * rank]);
    }

    #[test]
    fn dora_formula_and_lokr_kronecker_expansion_match_exact_math() {
        // 1. DoRA: W' = W + s * (D - W), D_row = m_row * V_row / ||V_row||_2, V = W + (alpha/r) * B @ A
        let (out_f, in_f, rank) = (4usize, 6usize, 2usize);
        let base: Vec<f32> = (0..(out_f * in_f))
            .map(|i| ((i as f32) - 10.0) * 0.125)
            .collect();
        let a: Vec<f32> = (0..(rank * in_f))
            .map(|i| ((i as f32) + 1.0) * 0.05)
            .collect();
        let b: Vec<f32> = (0..(out_f * rank))
            .map(|i| ((i as f32) - 3.0) * 0.07)
            .collect();
        let mag: Vec<f32> = vec![1.2, 0.8, 2.5, 1.7];
        let alpha = 4.0_f32;
        let strength = 0.6_f32;

        let st_dora = build_test_safetensors(&[
            (
                "diffusion_model.blocks.1.attn.out_proj.lora_A.weight",
                "F32",
                vec![rank, in_f],
                f32_bytes(&a),
            ),
            (
                "diffusion_model.blocks.1.attn.out_proj.lora_B.weight",
                "F32",
                vec![out_f, rank],
                f32_bytes(&b),
            ),
            (
                "diffusion_model.blocks.1.attn.out_proj.alpha",
                "F32",
                vec![1],
                f32_bytes(&[alpha]),
            ),
            (
                "diffusion_model.blocks.1.attn.out_proj.dora_scale",
                "F32",
                vec![out_f, 1],
                f32_bytes(&mag),
            ),
        ]);
        let dora =
            load_h3_adapter_safetensors("dora_test", H3AdapterKind::User, &st_dora, strength)
                .unwrap();
        let stack = H3AdapterStack::new().with_entry(dora);
        let baked = stack
            .bake_f32_weight("transformer_blocks.1.attn.to_out.0", &base, out_f, in_f)
            .unwrap();

        // Exact f64 reference for W + s * (D - W)
        let lora_scale = f64::from(alpha / rank as f32);
        let s = f64::from(strength);
        for o in 0..out_f {
            let mut v_row = vec![0.0_f64; in_f];
            for i in 0..in_f {
                let mut ba = 0.0_f64;
                for r in 0..rank {
                    ba += f64::from(b[o * rank + r]) * f64::from(a[r * in_f + i]);
                }
                v_row[i] = f64::from(base[o * in_f + i]) + lora_scale * ba;
            }
            let norm = v_row.iter().map(|v| v * v).sum::<f64>().sqrt();
            for i in 0..in_f {
                let w = f64::from(base[o * in_f + i]);
                let d = f64::from(mag[o]) * v_row[i] / norm;
                let expected = (w + s * (d - w)) as f32;
                let got = baked[o * in_f + i];
                assert!(
                    (got - expected).abs() < 1e-6,
                    "DoRA mismatch at ({o},{i}): got {got} != expected {expected}"
                );
            }
        }

        // 2. LoKr Kronecker expansion with decomposed W2 = w2_a @ w2_b + stacked on base weight!
        // W1: [2, 2], W2 = w2_a [2, 2] @ w2_b [2, 3] -> kron(W1, W2) is [4, 6]
        let w1 = vec![1.0_f32, -2.0, 0.5, 3.0];
        let w2_a = vec![0.25_f32, 0.5, -0.75, 1.0];
        let w2_b = vec![1.0_f32, 2.0, -1.0, 0.5, -0.5, 1.5];
        let lokr_alpha = 1.0_f32; // rank=2 => intrinsic scale = 0.5
        let lokr_strength = 0.8_f32;
        let st_lokr = build_test_safetensors(&[
            (
                "diffusion_model.blocks.2.mlp.fc2.lokr_w1",
                "F32",
                vec![2, 2],
                f32_bytes(&w1),
            ),
            (
                "diffusion_model.blocks.2.mlp.fc2.lokr_w2_a",
                "F32",
                vec![2, 2],
                f32_bytes(&w2_a),
            ),
            (
                "diffusion_model.blocks.2.mlp.fc2.lokr_w2_b",
                "F32",
                vec![2, 3],
                f32_bytes(&w2_b),
            ),
            (
                "diffusion_model.blocks.2.mlp.fc2.alpha",
                "F32",
                vec![1],
                f32_bytes(&[lokr_alpha]),
            ),
        ]);
        let lokr = load_h3_adapter_safetensors(
            "lokr_orb",
            H3AdapterKind::Orb360,
            &st_lokr,
            lokr_strength,
        )
        .unwrap();
        let lokr_stack = H3AdapterStack::new().with_entry(lokr);
        let baked_lokr = lokr_stack
            .bake_f32_weight("transformer_blocks.2.ff.net.2", &base, out_f, in_f)
            .unwrap();

        // Compute exact reference W + strength * (alpha / rank) * kron(W1, w2_a @ w2_b)
        let mut w2 = [0.0_f64; 2 * 3];
        for r in 0..2 {
            for c in 0..3 {
                w2[r * 3 + c] = f64::from(w2_a[r * 2]) * f64::from(w2_b[c])
                    + f64::from(w2_a[r * 2 + 1]) * f64::from(w2_b[3 + c]);
            }
        }
        let scale = f64::from(lokr_strength) * f64::from(lokr_alpha / 2.0);
        for i in 0..2 {
            for k in 0..2 {
                for j in 0..2 {
                    for l in 0..3 {
                        let row = i * 2 + k;
                        let col = j * 3 + l;
                        let expected = (f64::from(base[row * in_f + col])
                            + scale * f64::from(w1[i * 2 + j]) * w2[k * 3 + l])
                            as f32;
                        let got = baked_lokr[row * in_f + col];
                        assert!(
                            (got - expected).abs() < 1e-5,
                            "LoKr mismatch at ({row},{col}): got {got} != expected {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn adaln_curve_delta_interpolates_and_evaluates_per_modality() {
        let hidden = 4usize;
        let rank = 2usize;
        let points = 5usize;
        let curve_dim = 8usize;
        // Table row p has value (p as f32) in slot 0 and 1.0 in slot 1, zeros elsewhere.
        let mut table = vec![0.0_f32; points * curve_dim];
        for p in 0..points {
            table[p * curve_dim] = p as f32;
            table[p * curve_dim + 1] = 1.0;
        }
        let mut lora_a = vec![0.0_f32; rank * curve_dim];
        lora_a[0] = 1.0; // rank 0 reads coord[0]
        lora_a[curve_dim + 1] = 2.0; // rank 1 reads 2 * coord[1]
        let mut lora_b = vec![0.0_f32; 18 * hidden * rank];
        // Modality 2 (audio) starts at offset 2 * 6 * hidden = 48.
        lora_b[(2 * 6 * hidden) * rank] = 3.0;
        lora_b[(2 * 6 * hidden) * rank + 1] = 0.5;

        let st = build_test_safetensors(&[
            (
                "transformer_blocks.3.adaln_curve.table",
                "F32",
                vec![points, curve_dim],
                f32_bytes(&table),
            ),
            (
                "transformer_blocks.3.adaln_curve.curve_A.weight",
                "F32",
                vec![rank, curve_dim],
                f32_bytes(&lora_a),
            ),
            (
                "transformer_blocks.3.adaln_curve.curve_B.weight",
                "F32",
                vec![18 * hidden, rank],
                f32_bytes(&lora_b),
            ),
        ]);

        let loaded = load_h3_adapter_safetensors(
            "regen_curve",
            H3AdapterKind::Regenerate2k,
            &st,
            0.5,
        )
        .unwrap();
        let stack = H3AdapterStack::new().with_entry(loaded);
        // t = 0.375 with 5 points => pos = 0.375 * 4 = 1.5 => coord[0] = 1.5, coord[1] = 1.0
        // mid = [1.5, 2.0], out[audio, 0] = (3.0 * 1.5 + 0.5 * 2.0) * 0.5 = 5.5 * 0.5 = 2.75
        let audio_delta = stack.adaln_curve_delta(3, 0.375, 2).unwrap().unwrap();
        assert_eq!(audio_delta.len(), 6 * hidden);
        assert!((audio_delta[0] - 2.75).abs() < 1e-6);
        assert!(stack.adaln_curve_delta(99, 0.375, 2).unwrap().is_none());
        // Non-finite timestep must refuse loudly!
        assert!(stack.adaln_curve_delta(3, f32::NAN, 2).is_err());
        assert!(stack.adaln_curve_delta(3, f32::INFINITY, 2).is_err());

        // Raw `adaln_proj.linear.curve_{A,B}.weight` + shared `adaln_t_table` (`h3.lora.json`)!
        let st_raw = build_test_safetensors(&[
            (
                "adaln_t_table",
                "F32",
                vec![points, curve_dim],
                f32_bytes(&table),
            ),
            (
                "diffusion_model.blocks.5.adaln_proj.linear.curve_A.weight",
                "F32",
                vec![rank, curve_dim],
                f32_bytes(&lora_a),
            ),
            (
                "diffusion_model.blocks.5.adaln_proj.linear.curve_B.weight",
                "F32",
                vec![18 * hidden, rank],
                f32_bytes(&lora_b),
            ),
        ]);
        let loaded_raw = load_h3_adapter_safetensors(
            "raw_curve",
            H3AdapterKind::Regenerate2k,
            &st_raw,
            0.5,
        )
        .unwrap();
        let stack_raw = H3AdapterStack::new().with_entry(loaded_raw);
        let raw_delta = stack_raw.adaln_curve_delta(5, 0.375, 2).unwrap().unwrap();
        assert!((raw_delta[0] - 2.75).abs() < 1e-6);
    }

    #[test]
    fn multi_slot_collision_zero_dim_lokr_and_lokr_rank_guard_refuse_loudly() {
        // 1. Multi-slot PEFT collision on the same module refuses loudly!
        let st_conflict = build_test_safetensors(&[
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.slot_a.weight",
                "F32",
                vec![2, 4],
                f32_bytes(&[0.1; 8]),
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_B.slot_b.weight",
                "F32",
                vec![4, 2],
                f32_bytes(&[0.2; 8]),
            ),
        ]);
        assert!(
            load_h3_adapter_safetensors("conflict", H3AdapterKind::User, &st_conflict, 1.0)
                .is_err()
        );

        // 2. Decomposed LoKr with zero dim (`sa[0] == 0`) refuses cleanly instead of div-by-zero!
        let st_zero_lokr = build_test_safetensors(&[
            (
                "diffusion_model.blocks.0.mlp.fc2.lokr_w1",
                "F32",
                vec![2, 2],
                f32_bytes(&[1.0; 4]),
            ),
            (
                "diffusion_model.blocks.0.mlp.fc2.lokr_w2_a",
                "F32",
                vec![0, 2],
                vec![],
            ),
            (
                "diffusion_model.blocks.0.mlp.fc2.lokr_w2_b",
                "F32",
                vec![2, 3],
                f32_bytes(&[1.0; 6]),
            ),
        ]);
        assert!(
            load_h3_adapter_safetensors("zero_lokr", H3AdapterKind::User, &st_zero_lokr, 1.0)
                .is_err()
        );

        // 3. `to_lora_layer_delta` rejects huge LoKr layers (> 2048 min dim) instead of OOMing!
        let huge_lokr = H3LokrLayer {
            target_module: "transformer_blocks.0.ff.net.0.proj".into(),
            w1: LokrFactor::Full {
                rows: 64,
                cols: 64,
                data: vec![0.0; 64 * 64],
            },
            w2: LokrFactor::Full {
                rows: 64,
                cols: 64,
                data: vec![0.0; 64 * 64],
            },
            alpha: None,
            row_indices: None,
        };
        assert!(huge_lokr.to_lora_layer_delta().is_err());

        // 4. UTF-8 multi-byte prompt near partial trigger overlap never panics!
        let utf8_prompt = "vfx_edit:é a scene";
        let injected = inject_plate_trigger(utf8_prompt, PlateMode::VfxEdit);
        assert_eq!(injected, "vfx_edit: vfx_edit:é a scene");
    }
}
