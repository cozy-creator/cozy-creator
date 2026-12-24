//! Video-Edit Plate LoRAs (all 5 modes), Orbit `orb360`, and MiniMax-H3
//! LoRA / DoRA / LoKr / AdaLN-Curve remapping & stacking (`xs-238` Track B).
//!
//! Uses [`strassen::adapter::SafetensorsArchive`], [`strassen::adapter::LokrLayer`], and
//! [`strassen_model::adapters`] directly — zero raw safetensors `serde_json` header parsing or
//! duplicated LoKr/DoRA baking math.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, SafetensorsArchive, canonicalize_module_key,
};
use strassen_model::{
    assemble_lokr_factor, decode_checkpoint_tensor_f32, decode_checkpoint_tensor_i32,
    inject_exact_trigger_token, safetensors_read_i32,
};

pub use strassen::adapter::{LokrFactor, LokrLayer as H3LokrLayer};

use crate::{H3_MODALITY_NUM, MinimaxH3Error, MinimaxH3Variant, Result};

// ============================================================================
// Built-In Plate Edit Modes & Orbit `orb360` Registry
// ============================================================================

pub const H3_PLATE_CHARACTER_SWAP_REF: &str = "alissonerdx/minimax-h3-character-swap@0.1.0";
pub const H3_PLATE_HEAD_SWAP_REF: &str = "alissonerdx/minimax-h3-head-swap@0.1.0";
pub const H3_PLATE_STYLE_TRANSFER_REF: &str = "alissonerdx/minimax-h3-style-transfer@0.1.0";
pub const H3_PLATE_VFX_EDIT_REF: &str = "alissonerdx/minimax-h3-vfx-edit@0.1.0";
pub const H3_PLATE_MOTION_TRANSFER_REF: &str = "alissonerdx/minimax-h3-motion-transfer@0.1.0";

pub const H3_ORB360_DEFAULT_REF: &str = "matlowai/orb360@0.1.1";
pub const H3_ORB360_TRIGGER: &str = "ORB360_CW";
pub const H3_ORB360_DEFAULT_STRENGTH: f32 = 1.0;
pub const H3_ORB360_DURATION_S: u32 = 15;
pub const H3_ORB360_ALIGNED_FRAMES: u32 = 362;

pub const H3_ADALN_CURVE_POINTS: usize = 1025;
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
    pub const ALL: [Self; 5] = [
        Self::CharacterSwap,
        Self::HeadSwap,
        Self::StyleTransfer,
        Self::VfxEdit,
        Self::MotionTransfer,
    ];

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

    #[inline]
    pub const fn trunk(self) -> MinimaxH3Variant {
        MinimaxH3Variant::Ref2va
    }

    #[inline]
    pub const fn default_strength(self) -> f32 {
        1.0
    }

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
pub fn inject_prompt_trigger(prompt: &str, trigger: &str) -> String {
    inject_exact_trigger_token(prompt, trigger)
}

/// Inject the exact-case trigger for a [`PlateMode`] cleanly into `prompt`.
pub fn inject_plate_trigger(prompt: &str, mode: PlateMode) -> String {
    inject_exact_trigger_token(prompt, mode.prompt_trigger())
}

// ============================================================================
// Thin `SafetensorsArchive` Key-Index Shim for `pdd.rs` Compatibility
// ============================================================================

/// Key-set view over a validated [`SafetensorsArchive`] (kept strictly for `pdd.rs` trunk-prefix
/// probing with zero raw JSON header parsing).
pub(crate) struct ParsedSafetensors {
    pub(crate) entries: BTreeMap<String, ()>,
}

impl ParsedSafetensors {
    pub(crate) fn parse(name: &str, bytes: &[u8]) -> Result<Self> {
        let archive = SafetensorsArchive::from_bytes(bytes)
            .map_err(|e| MinimaxH3Error::Config(format!("invalid safetensors {name:?}: {e}")))?;
        Ok(Self {
            entries: archive.names().map(|k| (k.to_owned(), ())).collect(),
        })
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
/// matching `crates/tensorfs-tools/converters/h3.lora.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum H3ModuleMapping {
    Direct(String),
    QkvSplit {
        to_q: String,
        to_k: String,
        to_v: String,
    },
    SwiGluHalfSwap(String),
    AdalnCurve {
        block_index: usize,
    },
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

const WRAPPER_PREFIXES: &[(&str, bool)] = &[
    ("base_model.model.", false),
    ("plates.minimax_h3.", true),
    ("plates.minimax-h3.", true),
    ("minimax_plate.", true),
    ("h3_plate.", true),
    ("plate.", true),
    ("orb360.", false),
    ("fl2va_turbo.", false),
    ("ref2va_turbo.", false),
    ("fl2va_regenerate.", false),
    ("transformer_ref.", false),
    ("transformer.", false),
    ("diffusion_model.", false),
    ("unet.", false),
    ("model.", false),
];

/// Strip H3 / PEFT / ComfyUI / Kohya wrapper prefixes from a module path.
pub fn strip_h3_wrapper_prefixes(raw: &str) -> (&str, bool) {
    let mut s = raw.trim();
    if let Some(r) = s.strip_suffix(".weight") {
        s = r;
    }
    let mut is_plate = false;
    while let Some((rest, plate_flag)) = WRAPPER_PREFIXES
        .iter()
        .find_map(|&(pfx, flag)| s.strip_prefix(pfx).map(|r| (r, flag)))
    {
        is_plate |= plate_flag;
        s = rest;
    }
    (s, is_plate)
}

fn split_indexed<'a>(s: &'a str, prefix: &str, sep: char) -> Option<(usize, &'a str)> {
    let rem = s.strip_prefix(prefix)?;
    let (idx_s, leaf) = rem.split_once(sep)?;
    Some((idx_s.parse::<usize>().ok()?, leaf))
}

/// Map a stripped H3 module path (PEFT, Diffusers, ComfyUI `diffusion_model.`, or Kohya `lora_unet_`)
/// to its canonical MiniMax-H3 target module(s) and row-transform semantics (`h3.lora.json`).
pub fn remap_h3_module_path(raw_module: &str) -> H3ModuleMapping {
    let (stripped, _) = strip_h3_wrapper_prefixes(raw_module);

    if let Some(rest) = stripped
        .strip_prefix("lora_unet_")
        .or_else(|| stripped.strip_prefix("lora_transformer_"))
    {
        if rest == "video_patch_proj" {
            return H3ModuleMapping::Direct("proj_in".into());
        }
        if rest == "final_layer_video_out" {
            return H3ModuleMapping::Direct("proj_out".into());
        }
        if rest == "audio_patch_proj" {
            return H3ModuleMapping::Direct("audio_proj_in".into());
        }
        if rest == "final_layer_audio_out" {
            return H3ModuleMapping::Direct("audio_proj_out".into());
        }
        if let Some((idx, leaf)) = split_indexed(rest, "blocks_", '_') {
            return map_foreign_block_leaf("transformer_blocks", idx, leaf);
        }
        if let Some((idx, leaf)) = split_indexed(rest, "token_refiner_blocks_", '_') {
            return map_foreign_block_leaf("token_refiner.refiner_blocks", idx, leaf);
        }
        if let Some((idx, leaf)) = split_indexed(rest, "transformer_blocks_", '_') {
            return map_canonical_underscored_leaf("transformer_blocks", idx, leaf);
        }
        return H3ModuleMapping::Direct(rest.to_owned());
    }

    if stripped == "video_patch_proj" {
        return H3ModuleMapping::Direct("proj_in".into());
    }
    if stripped == "final_layer.video_out" {
        return H3ModuleMapping::Direct("proj_out".into());
    }
    if stripped == "audio_patch_proj" {
        return H3ModuleMapping::Direct("audio_proj_in".into());
    }
    if stripped == "final_layer.audio_out" {
        return H3ModuleMapping::Direct("audio_proj_out".into());
    }
    if let Some((idx, leaf)) = split_indexed(stripped, "token_refiner.blocks.", '.') {
        return map_foreign_block_leaf("token_refiner.refiner_blocks", idx, leaf);
    }
    if let Some((idx, leaf)) = split_indexed(stripped, "blocks.", '.') {
        return map_foreign_block_leaf("transformer_blocks", idx, leaf);
    }
    if let Some((idx, "adaln_curve")) = split_indexed(stripped, "transformer_blocks.", '.') {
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

fn remap_h3_curve_path(raw_module: &str) -> Option<H3ModuleMapping> {
    let (stripped, _) = strip_h3_wrapper_prefixes(raw_module);
    if let Some(rest) = stripped
        .strip_prefix("lora_unet_")
        .or_else(|| stripped.strip_prefix("lora_transformer_"))
        && let Some((idx, leaf)) = split_indexed(rest, "blocks_", '_')
            .or_else(|| split_indexed(rest, "transformer_blocks_", '_'))
        && matches!(leaf, "adaln_curve" | "adaln_proj_linear" | "adaln_proj")
    {
        return Some(H3ModuleMapping::AdalnCurve { block_index: idx });
    }
    if let Some((idx, leaf)) = split_indexed(stripped, "transformer_blocks.", '.')
        .or_else(|| split_indexed(stripped, "blocks.", '.'))
        && matches!(leaf, "adaln_curve" | "adaln_proj.linear" | "adaln_proj")
    {
        return Some(H3ModuleMapping::AdalnCurve { block_index: idx });
    }
    None
}

const SLOTTED_ROLE_MARKERS: &[(&str, H3AdapterRole, LoraFormat, bool)] = &[
    (".lora_A.", H3AdapterRole::LoraDown, LoraFormat::StandardLora, false),
    (".lora_B.", H3AdapterRole::LoraUp, LoraFormat::StandardLora, false),
    (".lora_down.", H3AdapterRole::LoraDown, LoraFormat::StandardLora, false),
    (".lora_up.", H3AdapterRole::LoraUp, LoraFormat::StandardLora, false),
    (".curve_A.", H3AdapterRole::LoraDown, LoraFormat::StandardLora, true),
    (".curve_B.", H3AdapterRole::LoraUp, LoraFormat::StandardLora, true),
    (".lora_magnitude_vector.", H3AdapterRole::DoraMagnitude, LoraFormat::Dora, false),
];

const DIRECT_ROLE_SUFFIXES: &[(&str, H3AdapterRole, LoraFormat, bool)] = &[
    (".lora.down.weight", H3AdapterRole::LoraDown, LoraFormat::DiffusersLora, false),
    (".lora.up.weight", H3AdapterRole::LoraUp, LoraFormat::DiffusersLora, false),
    (".lora_down", H3AdapterRole::LoraDown, LoraFormat::StandardLora, false),
    (".lora_up", H3AdapterRole::LoraUp, LoraFormat::StandardLora, false),
    (".curve_A", H3AdapterRole::LoraDown, LoraFormat::StandardLora, true),
    (".curve_B", H3AdapterRole::LoraUp, LoraFormat::StandardLora, true),
    (".lora_alpha", H3AdapterRole::Alpha, LoraFormat::StandardLora, false),
    (".alpha", H3AdapterRole::Alpha, LoraFormat::StandardLora, false),
    (".lora_magnitude_vector", H3AdapterRole::DoraMagnitude, LoraFormat::Dora, false),
    (".dora_scale", H3AdapterRole::DoraMagnitude, LoraFormat::Dora, false),
    (".lokr_w1_a.weight", H3AdapterRole::LokrW1A, LoraFormat::LycorisLokr, false),
    (".lokr_w1_b.weight", H3AdapterRole::LokrW1B, LoraFormat::LycorisLokr, false),
    (".lokr_w2_a.weight", H3AdapterRole::LokrW2A, LoraFormat::LycorisLokr, false),
    (".lokr_w2_b.weight", H3AdapterRole::LokrW2B, LoraFormat::LycorisLokr, false),
    (".lokr_w1.weight", H3AdapterRole::LokrW1, LoraFormat::LycorisLokr, false),
    (".lokr_w2.weight", H3AdapterRole::LokrW2, LoraFormat::LycorisLokr, false),
    (".lokr_w1_a", H3AdapterRole::LokrW1A, LoraFormat::LycorisLokr, false),
    (".lokr_w1_b", H3AdapterRole::LokrW1B, LoraFormat::LycorisLokr, false),
    (".lokr_w2_a", H3AdapterRole::LokrW2A, LoraFormat::LycorisLokr, false),
    (".lokr_w2_b", H3AdapterRole::LokrW2B, LoraFormat::LycorisLokr, false),
    (".lokr_w1", H3AdapterRole::LokrW1, LoraFormat::LycorisLokr, false),
    (".lokr_w2", H3AdapterRole::LokrW2, LoraFormat::LycorisLokr, false),
    (".lokr_rows", H3AdapterRole::LokrRows, LoraFormat::LycorisLokr, false),
];

fn parse_h3_role_suffix(
    key: &str,
) -> Option<(&str, H3AdapterRole, Option<String>, LoraFormat, bool)> {
    for &(marker, role, fmt, is_curve) in SLOTTED_ROLE_MARKERS {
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
    for &(suffix, role, fmt, is_curve) in DIRECT_ROLE_SUFFIXES {
        if let Some(prefix) = key.strip_suffix(suffix) {
            return Some((prefix, role, None, fmt, is_curve));
        }
    }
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
// AdaLN Curve Delta (`Open-H3-Regenerate-2K` / LMS Sharp `CurveAdapter`)
// ============================================================================

/// Per-block AdaLN curve branch (`transformer_blocks.{block_index}.adaln_curve`):
/// `delta(t) = strength * (lora_b @ (lora_a @ lerp(table, t)))` of shape `[3 * 6 * hidden_size]`.
#[derive(Debug, Clone, PartialEq)]
pub struct H3AdalnCurveDelta {
    pub block_index: usize,
    pub hidden_size: usize,
    pub rank: usize,
    pub curve_dim: usize,
    pub points: usize,
    pub table: Vec<f32>,
    pub lora_a: Vec<f32>,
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
        let out_width = 18usize.checked_mul(hidden_size).ok_or_else(|| {
            MinimaxH3Error::Config(format!("AdaLN curve hidden_size {hidden_size} overflows"))
        })?;
        let exp_table = points
            .checked_mul(curve_dim)
            .ok_or_else(|| MinimaxH3Error::Config("AdaLN curve table size overflow".into()))?;
        let exp_a = rank
            .checked_mul(curve_dim)
            .ok_or_else(|| MinimaxH3Error::Config("AdaLN curve lora_A size overflow".into()))?;
        let exp_b = out_width
            .checked_mul(rank)
            .ok_or_else(|| MinimaxH3Error::Config("AdaLN curve lora_B size overflow".into()))?;
        if points < 2
            || curve_dim == 0
            || rank == 0
            || hidden_size == 0
            || !scale.is_finite()
            || table.len() != exp_table
            || lora_a.len() != exp_a
            || lora_b.len() != exp_b
        {
            return Err(MinimaxH3Error::Config(format!(
                "invalid AdaLN curve block={block_index} hidden={hidden_size} rank={rank} points={points} curve_dim={curve_dim}"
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

    pub fn curve_coordinates(&self, timestep: f32) -> Vec<f32> {
        let pos = timestep.clamp(0.0, 1.0) * ((self.points - 1) as f32);
        let low = (pos.floor() as usize).min(self.points - 2);
        let frac = pos - (low as f32);
        let row0 = &self.table[low * self.curve_dim..(low + 1) * self.curve_dim];
        let row1 = &self.table[(low + 1) * self.curve_dim..(low + 2) * self.curve_dim];
        row0.iter()
            .zip(row1.iter())
            .map(|(&a, &b)| a + frac * (b - a))
            .collect()
    }

    pub fn eval_block_delta(&self, timestep: f32, strength: f32) -> Vec<f32> {
        let coords = self.curve_coordinates(timestep);
        let mid: Vec<f32> = self
            .lora_a
            .chunks_exact(self.curve_dim)
            .map(|a_row| a_row.iter().zip(&coords).map(|(&a, &c)| a * c).sum())
            .collect();
        let eff = self.scale * strength;
        self.lora_b
            .chunks_exact(self.rank)
            .map(|b_row| b_row.iter().zip(&mid).map(|(&b, &m)| b * m).sum::<f32>() * eff)
            .collect()
    }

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
        if !strength.is_finite() || u64::from(token_tag) >= H3_MODALITY_NUM {
            return Err(MinimaxH3Error::Config(format!(
                "invalid AdaLN curve strength={strength} or modality tag={token_tag}"
            )));
        }
        let full = self.eval_block_delta(timestep, strength);
        let stride = 6 * self.hidden_size;
        let start = usize::from(token_tag) * stride;
        Ok(full[start..start + stride].to_vec())
    }
}

// ============================================================================
// H3 Adapter Stack & Unified Loader (`SafetensorsArchive` + TensorFS Streaming)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3AdapterKind {
    Pdd8Turbo,
    Plate(PlateMode),
    Orb360,
    Regenerate2k,
    User,
}

#[derive(Debug, Clone)]
pub struct H3LoadedAdapter {
    pub name: String,
    pub kind: H3AdapterKind,
    pub strength: f32,
    pub adapter: LoraAdapter,
    pub lokr_layers: BTreeMap<String, Vec<H3LokrLayer>>,
    pub adaln_curves: BTreeMap<usize, H3AdalnCurveDelta>,
}

/// Ordered stack of MiniMax-H3 adapters composing deterministically onto [`LoraSet`].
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

    pub fn push_lora_adapter(&mut self, kind: H3AdapterKind, adapter: LoraAdapter) {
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

    pub fn to_lora_set(&self) -> LoraSet {
        let mut set = LoraSet::empty();
        for entry in &self.entries {
            set.push(entry.adapter.clone());
        }
        set
    }

    /// Consume the stack without cloning multi-GiB F32 adapter tensors.
    pub fn into_lora_set(self) -> LoraSet {
        let mut set = LoraSet::empty();
        for entry in self.entries {
            set.push(entry.adapter);
        }
        set
    }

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
                    Some(sum) if sum.len() != d.len() => {
                        return Err(MinimaxH3Error::Config(format!(
                            "conflicting AdaLN curve hidden widths for block {block_index}: {} vs {}",
                            sum.len(),
                            d.len()
                        )));
                    }
                    Some(sum) => {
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
}

/// Load a MiniMax-H3 adapter (PEFT, Diffusers, Kohya, ComfyUI, Plate, `orb360`, DoRA, LoKr, or
/// AdaLN curve) from `.safetensors` bytes via [`SafetensorsArchive`].
pub fn load_h3_adapter_safetensors(
    name: impl Into<String>,
    kind: H3AdapterKind,
    bytes: &[u8],
    strength: f32,
) -> Result<H3LoadedAdapter> {
    load_h3_adapter_safetensors_prefixed(name, kind, bytes, strength, None)
}

/// Prefix-filtered variant of [`load_h3_adapter_safetensors`] (e.g. `Some("fl2va_turbo.")`).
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
    let archive = SafetensorsArchive::from_bytes(bytes)
        .map_err(|e| MinimaxH3Error::Config(format!("invalid safetensors {name:?}: {e}")))?;
    let keys: Vec<String> = archive.names().map(str::to_owned).collect();
    load_h3_adapter_from_source(
        name,
        kind,
        strength,
        component_prefix,
        &keys,
        &|key| Ok(archive.read_f32(key).map(|(s, v)| (s.to_vec(), v))?),
        &|key| Ok(safetensors_read_i32(&archive, key)?),
    )
}

/// Stream-decode an H3 adapter directly from a TensorFS `Checkpoint` component without materializing
/// an intermediate safetensors buffer.
pub fn load_h3_adapter_from_checkpoint(
    name: impl Into<String>,
    kind: H3AdapterKind,
    checkpoint: &tensorfs::store::Checkpoint,
    comp_name: &str,
    strength: f32,
    component_prefix: Option<&str>,
) -> Result<H3LoadedAdapter> {
    let name = name.into();
    if !strength.is_finite() {
        return Err(MinimaxH3Error::Config(format!(
            "H3 adapter {name:?} strength {strength} must be finite"
        )));
    }
    let comp = checkpoint
        .component(comp_name)
        .map_err(|e| MinimaxH3Error::Config(format!("missing `{comp_name}` component: {e}")))?;
    let keys: Vec<String> = comp.tensors.iter().map(|t| t.key.clone()).collect();
    let meta: BTreeMap<&str, &tensorfs::format::Tensor> =
        comp.tensors.iter().map(|t| (t.key.as_str(), t)).collect();
    let read_f32 = |key: &str| -> Result<(Vec<usize>, Vec<f32>)> {
        let t = meta
            .get(key)
            .copied()
            .ok_or_else(|| MinimaxH3Error::Config(format!("missing tensor {comp_name}.{key}")))?;
        let raw = checkpoint
            .read(comp_name, key)
            .map_err(|e| MinimaxH3Error::Config(format!("read {comp_name}.{key}: {e}")))?;
        Ok(decode_checkpoint_tensor_f32(key, &t.dtype, &t.shape, &raw)?)
    };
    let read_i32 = |key: &str| -> Result<(Vec<usize>, Vec<i32>)> {
        let t = meta
            .get(key)
            .copied()
            .ok_or_else(|| MinimaxH3Error::Config(format!("missing tensor {comp_name}.{key}")))?;
        let raw = checkpoint
            .read(comp_name, key)
            .map_err(|e| MinimaxH3Error::Config(format!("read {comp_name}.{key}: {e}")))?;
        Ok(decode_checkpoint_tensor_i32(key, &t.dtype, &t.shape, &raw)?)
    };
    load_h3_adapter_from_source(
        name,
        kind,
        strength,
        component_prefix,
        &keys,
        &read_f32,
        &read_i32,
    )
}

fn swap_halves<T: Clone>(slice: &[T]) -> Vec<T> {
    let half = slice.len() / 2;
    let mut out = Vec::with_capacity(slice.len());
    out.extend_from_slice(&slice[half..]);
    out.extend_from_slice(&slice[..half]);
    out
}

fn load_h3_adapter_from_source(
    name: String,
    kind: H3AdapterKind,
    strength: f32,
    component_prefix: Option<&str>,
    keys: &[String],
    read_f32: &(dyn Fn(&str) -> Result<(Vec<usize>, Vec<f32>)> + Sync),
    read_i32: &(dyn Fn(&str) -> Result<(Vec<usize>, Vec<i32>)> + Sync),
) -> Result<H3LoadedAdapter> {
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
    enum DecodeJob<'a> {
        SharedCurveTable(&'a str),
        LokrRows { key: &'a str, raw_module: String },
        FloatRole { key: &'a str, raw_module: String, role: H3AdapterRole },
    }
    enum DecodedPayload {
        SharedCurveTable(Vec<usize>, Vec<f32>),
        LokrRows { raw_module: String, rows: Vec<usize> },
        FloatRole { raw_module: String, role: H3AdapterRole, shape: Vec<usize>, vals: Vec<f32> },
    }

    let mut partials: BTreeMap<String, PartialEntry> = BTreeMap::new();
    let mut shared_curve_table: Option<(Vec<usize>, Vec<f32>)> = None;
    let mut overall_format = match kind {
        H3AdapterKind::Plate(_) => LoraFormat::MiniMaxPlate,
        _ => LoraFormat::StandardLora,
    };
    let mut jobs: Vec<DecodeJob<'_>> = Vec::new();

    for key in keys {
        let effective_key = match component_prefix {
            Some(prefix) if !prefix.is_empty() => match key.strip_prefix(prefix) {
                Some(stripped) => stripped,
                None => continue,
            },
            _ => key.as_str(),
        };
        if effective_key == "adaln_t_table" || effective_key.ends_with(".adaln_t_table") {
            jobs.push(DecodeJob::SharedCurveTable(key.as_str()));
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
        if matches!(info.mapping, H3ModuleMapping::AdalnCurve { .. }) {
            entry.mapping = info.mapping.clone();
        }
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
            H3AdapterRole::LokrRows => jobs.push(DecodeJob::LokrRows {
                key: key.as_str(),
                raw_module: info.raw_module,
            }),
            role => jobs.push(DecodeJob::FloatRole {
                key: key.as_str(),
                raw_module: info.raw_module,
                role,
            }),
        }
    }

    let decode_one = |job: &DecodeJob<'_>| -> Result<DecodedPayload> {
        match job {
            DecodeJob::SharedCurveTable(key) => {
                let (shape, vals) = read_f32(key)?;
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} key {key:?}: contains non-finite value"
                    )));
                }
                Ok(DecodedPayload::SharedCurveTable(shape, vals))
            }
            DecodeJob::LokrRows { key, raw_module } => {
                let (shape, rows) = read_i32(key)?;
                if shape.len() != 1 {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} key {key:?}: lokr_rows must be 1D, got {shape:?}"
                    )));
                }
                let converted = rows
                    .into_iter()
                    .map(|r| {
                        usize::try_from(r).map_err(|_| {
                            MinimaxH3Error::Config(format!(
                                "H3 adapter {name:?} key {key:?}: negative lokr row {r}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(DecodedPayload::LokrRows {
                    raw_module: raw_module.clone(),
                    rows: converted,
                })
            }
            DecodeJob::FloatRole {
                key,
                raw_module,
                role,
            } => {
                let (shape, vals) = read_f32(key)?;
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} key {key:?}: contains non-finite value"
                    )));
                }
                if *role == H3AdapterRole::Alpha && vals.len() != 1 {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} key {key:?}: expected scalar alpha, got {} elems",
                        vals.len()
                    )));
                }
                Ok(DecodedPayload::FloatRole {
                    raw_module: raw_module.clone(),
                    role: *role,
                    shape,
                    vals,
                })
            }
        }
    };

    let decoded: Vec<DecodedPayload> = if jobs.len() >= 16 {
        let workers = jobs.len().min(8);
        let chunk_len = jobs.len().div_ceil(workers);
        std::thread::scope(|scope| -> Result<Vec<DecodedPayload>> {
            let handles: Vec<_> = jobs
                .chunks(chunk_len)
                .map(|sub| scope.spawn(move || sub.iter().map(decode_one).collect::<Result<Vec<_>>>()))
                .collect();
            let mut out = Vec::with_capacity(jobs.len());
            for h in handles {
                out.extend(h.join().map_err(|_| {
                    MinimaxH3Error::Config(format!("H3 adapter {name:?}: parallel decode panicked"))
                })??);
            }
            Ok(out)
        })?
    } else {
        jobs.iter().map(decode_one).collect::<Result<Vec<_>>>()?
    };

    for payload in decoded {
        match payload {
            DecodedPayload::SharedCurveTable(shape, vals) => shared_curve_table = Some((shape, vals)),
            DecodedPayload::LokrRows { raw_module, rows } => {
                partials.get_mut(&raw_module).expect("partial present").lokr_rows = Some(rows);
            }
            DecodedPayload::FloatRole {
                raw_module,
                role,
                shape,
                vals,
            } => {
                let entry = partials.get_mut(&raw_module).expect("partial present");
                match role {
                    H3AdapterRole::LoraDown => entry.down = Some((shape, vals)),
                    H3AdapterRole::LoraUp => entry.up = Some((shape, vals)),
                    H3AdapterRole::Alpha => entry.alpha = Some(vals[0]),
                    H3AdapterRole::DoraMagnitude => entry.dora = Some((shape, vals)),
                    H3AdapterRole::LokrW1 => entry.lokr_w1 = Some((shape, vals)),
                    H3AdapterRole::LokrW2 => entry.lokr_w2 = Some((shape, vals)),
                    H3AdapterRole::LokrW1A => entry.lokr_w1_a = Some((shape, vals)),
                    H3AdapterRole::LokrW1B => entry.lokr_w1_b = Some((shape, vals)),
                    H3AdapterRole::LokrW2A => entry.lokr_w2_a = Some((shape, vals)),
                    H3AdapterRole::LokrW2B => entry.lokr_w2_b = Some((shape, vals)),
                    H3AdapterRole::AdalnCurveTable => entry.curve_table = Some((shape, vals)),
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
                MinimaxH3Error::Config(format!("H3 adapter {name:?} curve {raw_mod:?} missing lora_A / curve_A"))
            })?;
            let (b_shape, b_vals) = p.up.ok_or_else(|| {
                MinimaxH3Error::Config(format!("H3 adapter {name:?} curve {raw_mod:?} missing lora_B / curve_B"))
            })?;
            let (t_shape, t_vals) = p
                .curve_table
                .or_else(|| shared_curve_table.clone())
                .ok_or_else(|| {
                    MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} curve {raw_mod:?} missing .table (or shared adaln_t_table)"
                    ))
                })?;
            if a_shape.len() != 2
                || b_shape.len() != 2
                || t_shape.len() != 2
                || a_shape[0] != b_shape[1]
                || t_shape[1] != a_shape[1]
                || !b_shape[0].is_multiple_of(18)
            {
                return Err(MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} curve {raw_mod:?} shape mismatch: A={a_shape:?} B={b_shape:?} table={t_shape:?}"
                )));
            }
            let (rank, curve_dim, hidden_size) = (a_shape[0], a_shape[1], b_shape[0] / 18);
            let scale = p.alpha.map_or(1.0, |a| a / (rank as f32));
            adaln_curves.insert(
                block_index,
                H3AdalnCurveDelta::new(
                    block_index,
                    hidden_size,
                    rank,
                    t_shape[0],
                    curve_dim,
                    t_vals,
                    a_vals,
                    b_vals,
                    scale,
                )?,
            );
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
                MinimaxH3Error::Config(format!("H3 adapter {name:?} LoKr {raw_mod:?} rows overflow"))
            })?;
            let alpha = p.alpha;
            let push_lokr = |map: &mut BTreeMap<String, Vec<H3LokrLayer>>,
                             target: String,
                             w1: LokrFactor,
                             w2: LokrFactor,
                             rows: Option<Vec<usize>>|
             -> Result<()> {
                let canon = canonicalize_module_key(&target);
                let layer = H3LokrLayer::new(canon.clone(), w1, w2, alpha, rows)?;
                map.entry(canon).or_default().push(layer);
                Ok(())
            };
            match p.mapping {
                H3ModuleMapping::Direct(target) => {
                    push_lokr(&mut lokr_layers, target, w1, w2, p.lokr_rows)?;
                }
                H3ModuleMapping::QkvSplit { to_q, to_k, to_v } => {
                    let rows_vec = p.lokr_rows.unwrap_or_else(|| (0..full_out).collect());
                    if !rows_vec.len().is_multiple_of(3) {
                        return Err(MinimaxH3Error::Config(format!(
                            "H3 adapter {name:?} qkv LoKr {raw_mod:?} output rows {} not divisible by 3",
                            rows_vec.len()
                        )));
                    }
                    let third = rows_vec.len() / 3;
                    for (idx, target) in [to_q, to_k, to_v].into_iter().enumerate() {
                        let slice = rows_vec[idx * third..(idx + 1) * third].to_vec();
                        push_lokr(&mut lokr_layers, target, w1.clone(), w2.clone(), Some(slice))?;
                    }
                }
                H3ModuleMapping::SwiGluHalfSwap(target) => {
                    let rows_vec = p.lokr_rows.unwrap_or_else(|| (0..full_out).collect());
                    if !rows_vec.len().is_multiple_of(2) {
                        return Err(MinimaxH3Error::Config(format!(
                            "H3 adapter {name:?} fc1 LoKr {raw_mod:?} output rows {} not even",
                            rows_vec.len()
                        )));
                    }
                    push_lokr(&mut lokr_layers, target, w1, w2, Some(swap_halves(&rows_vec)))?;
                }
                H3ModuleMapping::AdalnCurve { .. } => unreachable!(),
            }
            continue;
        }

        let (down_shape, down) = p.down.ok_or_else(|| {
            MinimaxH3Error::Config(format!("H3 adapter {name:?} module {raw_mod:?} missing lora_A / lora_down"))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            MinimaxH3Error::Config(format!("H3 adapter {name:?} module {raw_mod:?} missing lora_B / lora_up"))
        })?;
        if down_shape.len() != 2
            || up_shape.len() != 2
            || down_shape[0] == 0
            || down_shape[0] != up_shape[1]
        {
            return Err(MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} module {raw_mod:?}: invalid 2D LoRA shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_f, out_f) = (down_shape[0], down_shape[1], up_shape[0]);
        let dora_mag = match p.dora {
            Some((m_shape, m_vals)) => {
                let valid = (m_shape.len() == 1 && m_shape[0] == out_f)
                    || (m_shape.len() == 2 && m_shape[0] == out_f && m_shape[1] == 1);
                if !valid {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} module {raw_mod:?}: DoRA magnitude shape {m_shape:?} != out_features={out_f}"
                    )));
                }
                Some(m_vals)
            }
            None => None,
        };
        let alpha = p.alpha.unwrap_or(rank as f32);

        match p.mapping {
            H3ModuleMapping::Direct(target) => {
                layers.push(LoraLayerDelta::new(
                    target, in_f, out_f, rank, alpha, down, up, dora_mag, p.format,
                )?);
            }
            H3ModuleMapping::QkvSplit { to_q, to_k, to_v } => {
                if !out_f.is_multiple_of(3) {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} fused qkv_proj {raw_mod:?} out_features={out_f} not divisible by 3"
                    )));
                }
                let third = out_f / 3;
                let up_chunk = third.checked_mul(rank).ok_or_else(|| {
                    MinimaxH3Error::Config(format!("H3 adapter {name:?} qkv {raw_mod:?} size overflow"))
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
                        rank,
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
                        "H3 adapter {name:?} mlp.fc1 {raw_mod:?} out_features={out_f} must be even"
                    )));
                }
                let swapped_up = swap_halves(&up);
                let swapped_mag = dora_mag.map(|m| swap_halves(&m));
                layers.push(LoraLayerDelta::new(
                    target,
                    in_f,
                    out_f,
                    rank,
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

#[cfg(test)]
mod tests {
    use super::*;
    use strassen_model::encode_f32_safetensors;

    #[test]
    fn safetensors_archive_loader_remaps_qkv_swiglu_lokr_and_curve() {
        let down_qkv = [1.0f32, 2.0, 3.0, 4.0]; // [rank=2, in=2]
        let up_qkv = [
            1.0f32, 0.0, 2.0, 0.0, // Q rows
            3.0, 0.0, 4.0, 0.0, // K rows
            5.0, 0.0, 6.0, 0.0, // V rows
        ]; // [out=6, rank=2]
        let down_fc1 = [1.0f32, 1.0]; // [rank=1, in=2]
        let up_fc1 = [10.0f32, 20.0, 30.0, 40.0]; // [out=4, rank=1] -> swapped [30, 40, 10, 20]
        let w1 = [1.0f32, 2.0, 3.0, 4.0];
        let w2 = [0.5f32, 1.0, 1.5, 2.0];
        let bytes = encode_f32_safetensors(
            &BTreeMap::new(),
            &[
                ("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", &[2, 2][..], &down_qkv[..]),
                ("diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight", &[6, 2][..], &up_qkv[..]),
                ("diffusion_model.blocks.0.mlp.fc1.lora_A.weight", &[1, 2][..], &down_fc1[..]),
                ("diffusion_model.blocks.0.mlp.fc1.lora_B.weight", &[4, 1][..], &up_fc1[..]),
                ("diffusion_model.blocks.1.mlp.fc2.lokr_w1.weight", &[2, 2][..], &w1[..]),
                ("diffusion_model.blocks.1.mlp.fc2.lokr_w2.weight", &[2, 2][..], &w2[..]),
            ],
            1 << 20,
        )
        .unwrap();

        let parsed = ParsedSafetensors::parse("test", &bytes).unwrap();
        assert!(parsed.entries.contains_key("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"));

        let loaded = load_h3_adapter_safetensors("test", H3AdapterKind::User, &bytes, 1.0).unwrap();
        assert_eq!(loaded.adapter.get("transformer_blocks.0.attn.to_q").unwrap().up, vec![1.0, 0.0, 2.0, 0.0]);
        assert_eq!(loaded.adapter.get("transformer_blocks.0.attn.to_k").unwrap().up, vec![3.0, 0.0, 4.0, 0.0]);
        assert_eq!(loaded.adapter.get("transformer_blocks.0.attn.to_v").unwrap().up, vec![5.0, 0.0, 6.0, 0.0]);
        assert_eq!(
            loaded.adapter.get("transformer_blocks.0.ff.net.0.proj").unwrap().up,
            vec![30.0, 40.0, 10.0, 20.0]
        );
        let lokr = &loaded.lokr_layers["transformer_blocks.1.ff.net.2"][0];
        assert_eq!((lokr.out_features().unwrap(), lokr.in_features().unwrap()), (4, 4));
    }

    #[test]
    fn plate_modes_and_exact_case_triggers() {
        assert_eq!(plate_mode_registry().len(), 5);
        assert_eq!(PlateMode::parse("body-swap").unwrap(), PlateMode::CharacterSwap);
        assert_eq!(inject_plate_trigger("snow falls", PlateMode::VfxEdit), "vfx_edit: snow falls");
        assert_eq!(
            inject_plate_trigger("vfx_edit: snow falls", PlateMode::VfxEdit),
            "vfx_edit: snow falls"
        );
        assert_eq!(
            inject_plate_trigger("Vfx_edit: snow falls", PlateMode::VfxEdit),
            "vfx_edit: Vfx_edit: snow falls"
        );
    }
}
