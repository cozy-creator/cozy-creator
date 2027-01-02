//! Video-Edit Plate LoRAs (all 6 modes), Orbit `orb360`, and MiniMax-H3 `h3.lora.json`
//! key-remapping over shared [`strassen_model::adapters`].

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraSet, LoraTensorRole, ParsedLoraKey, SafetensorsArchive,
    canonicalize_module_key_with_prefixes, parse_lora_key_with_prefixes,
};
use strassen_model::{
    LoraRowTransform, PeftParseOptions, decode_checkpoint_tensor_f32, inject_exact_trigger_token,
    parse_checkpoint_peft_lora_with_transforms, parse_safetensors_peft_lora,
    read_checkpoint_component_alphas,
};

use crate::{H3_MODALITY_NUM, MinimaxH3Error, MinimaxH3Variant, Result};

// ============================================================================
// Built-In Plate Edit Modes & Orbit `orb360` Registry
// ============================================================================

pub const H3_PLATE_CHARACTER_SWAP_REF: &str = "alissonerdx/minimax-h3-character-swap@0.1.0";
pub const H3_PLATE_HEAD_SWAP_REF: &str = "alissonerdx/minimax-h3-head-swap@0.1.0";
pub const H3_PLATE_STYLE_TRANSFER_REF: &str = "alissonerdx/minimax-h3-style-transfer@0.1.0";
pub const H3_PLATE_VFX_EDIT_REF: &str = "alissonerdx/minimax-h3-vfx-edit@0.1.0";
pub const H3_PLATE_MOTION_TRANSFER_REF: &str = "alissonerdx/minimax-h3-motion-transfer@0.2.0";
/// The same maker's first version: it takes only ways, moments and the camera from the clip, and the place from the words (cl-1954).
pub const H3_PLATE_PREVIS_REF: &str = "alissonerdx/minimax-h3-motion-transfer@0.1.0";

pub const H3_ORB360_DEFAULT_REF: &str = "matlowai/orb360@0.1.1";
pub const H3_ORB360_TRIGGER: &str = "ORB360_CW";
pub const H3_ORB360_DEFAULT_STRENGTH: f32 = 1.0;
pub const H3_ORB360_DURATION_S: u32 = 15;
pub const H3_ORB360_ALIGNED_FRAMES: u32 = 362;

/// Built-in MiniMax-H3 video-edit plate modes (`packages/minimax-h3/h3.py::EDITS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlateMode {
    CharacterSwap,
    HeadSwap,
    StyleTransfer,
    VfxEdit,
    MotionTransfer,
    Previs,
}

impl PlateMode {
    pub const ALL: [Self; 6] = [
        Self::CharacterSwap,
        Self::HeadSwap,
        Self::StyleTransfer,
        Self::VfxEdit,
        Self::MotionTransfer,
        Self::Previs,
    ];

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "character_swap" | "body_swap" => Ok(Self::CharacterSwap),
            "head_swap" => Ok(Self::HeadSwap),
            "style_transfer" => Ok(Self::StyleTransfer),
            "vfx_edit" => Ok(Self::VfxEdit),
            "motion_transfer" => Ok(Self::MotionTransfer),
            "previs" => Ok(Self::Previs),
            other => Err(MinimaxH3Error::Config(format!(
                "unknown MiniMax-H3 plate mode {other:?}; expected character_swap|head_swap|style_transfer|vfx_edit|motion_transfer|previs"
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
            Self::Previs => "previs",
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
            Self::Previs => H3_PLATE_PREVIS_REF,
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
            Self::MotionTransfer | Self::Previs => "motion_transfer:",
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
                "Makes the movement of a person in the guide video with the character in the reference: a dance, a gesture, also for a creature or a toy"
            }
            Self::Previs => "A rough 3D clip becomes a real film",
        }
    }

    /// Whether H3 gets the clip as an ordinary reference, `<Video 1>`, and not frame by frame on the result's clock (cr-804).
    #[inline]
    pub const fn clip_is_a_reference(self) -> bool {
        matches!(self, Self::MotionTransfer)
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
            uses_guide_rows: !self.clip_is_a_reference(),
            qwen_sees_plate: self.clip_is_a_reference(),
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
// MiniMax-H3 Key Remapping (`h3.lora.json` parity)
// ============================================================================

/// Model-specific wrapper prefixes stripped from MiniMax-H3 plate and Orbit LoRA keys.
pub const H3_PLATE_STRIP_PREFIXES: &[&str] = &[
    "plates.minimax_h3.",
    "plates.minimax-h3.",
    "minimax_plate.",
    "h3_plate.",
    "plate.",
    "orb360.",
];

const H3_ADAPTER_STRIP_PREFIXES: &[&str] = &[
    "plates.minimax_h3.",
    "plates.minimax-h3.",
    "minimax_plate.",
    "h3_plate.",
    "plate.",
    "orb360.",
    "fl2va_turbo.",
    "ref2va_turbo.",
    "fl2va_regenerate.",
    "transformer_ref.",
];

fn split_indexed<'a>(s: &'a str, prefix: &str, sep: char) -> Option<(usize, &'a str)> {
    let rem = s.strip_prefix(prefix)?;
    let (idx_s, leaf) = rem.split_once(sep)?;
    Some((idx_s.parse::<usize>().ok()?, leaf))
}

fn map_foreign_block_leaf(prefix: &str, idx: usize, leaf: &str) -> LoraRowTransform {
    match leaf {
        "attn.qkv_proj" | "attn_qkv_proj" => LoraRowTransform::SplitChunks(vec![
            format!("{prefix}.{idx}.attn.to_q"),
            format!("{prefix}.{idx}.attn.to_k"),
            format!("{prefix}.{idx}.attn.to_v"),
        ]),
        "attn.out_proj" | "attn_out_proj" => {
            LoraRowTransform::Direct(format!("{prefix}.{idx}.attn.to_out.0"))
        }
        "mlp.fc1" | "mlp_fc1" => {
            LoraRowTransform::SwapHalves(format!("{prefix}.{idx}.ff.net.0.proj"))
        }
        "mlp.fc2" | "mlp_fc2" => LoraRowTransform::Direct(format!("{prefix}.{idx}.ff.net.2")),
        "adaln_proj_linear" if prefix == "transformer_blocks" => {
            LoraRowTransform::Direct(format!("{prefix}.{idx}.adaln_proj.linear"))
        }
        other => LoraRowTransform::Direct(format!("{prefix}.{idx}.{other}")),
    }
}

fn map_canonical_underscored_leaf(prefix: &str, idx: usize, leaf: &str) -> LoraRowTransform {
    match leaf {
        "attn_to_q" => LoraRowTransform::Direct(format!("{prefix}.{idx}.attn.to_q")),
        "attn_to_k" => LoraRowTransform::Direct(format!("{prefix}.{idx}.attn.to_k")),
        "attn_to_v" => LoraRowTransform::Direct(format!("{prefix}.{idx}.attn.to_v")),
        "attn_to_out_0" => LoraRowTransform::Direct(format!("{prefix}.{idx}.attn.to_out.0")),
        "ff_net_0_proj" => LoraRowTransform::Direct(format!("{prefix}.{idx}.ff.net.0.proj")),
        "ff_net_2" => LoraRowTransform::Direct(format!("{prefix}.{idx}.ff.net.2")),
        _ => map_foreign_block_leaf(prefix, idx, leaf),
    }
}

/// Map a stripped H3 module path (PEFT, Diffusers, ComfyUI `diffusion_model.`, or Kohya
/// `lora_unet_`) to its canonical MiniMax-H3 target module(s) and [`LoraRowTransform`] rules
/// matching `crates/tensorfs-tools/converters/h3.lora.json`.
pub fn remap_h3_module_path(raw_module: &str) -> LoraRowTransform {
    let stripped = canonicalize_module_key_with_prefixes(raw_module, H3_ADAPTER_STRIP_PREFIXES);
    let s = stripped
        .strip_prefix("lora_unet_")
        .or_else(|| stripped.strip_prefix("lora_transformer_"))
        .unwrap_or(stripped.as_str());

    match s {
        "video_patch_proj" => LoraRowTransform::Direct("proj_in".into()),
        "final_layer.video_out" | "final_layer_video_out" => LoraRowTransform::Direct("proj_out".into()),
        "audio_patch_proj" => LoraRowTransform::Direct("audio_proj_in".into()),
        "final_layer.audio_out" | "final_layer_audio_out" => {
            LoraRowTransform::Direct("audio_proj_out".into())
        }
        _ => {
            if let Some((idx, leaf)) = split_indexed(s, "token_refiner.blocks.", '.')
                .or_else(|| split_indexed(s, "token_refiner_blocks_", '_'))
            {
                map_foreign_block_leaf("token_refiner.refiner_blocks", idx, leaf)
            } else if let Some((idx, leaf)) = split_indexed(s, "blocks.", '.')
                .or_else(|| split_indexed(s, "blocks_", '_'))
            {
                map_foreign_block_leaf("transformer_blocks", idx, leaf)
            } else if let Some((idx, leaf)) = split_indexed(s, "transformer_blocks_", '_') {
                map_canonical_underscored_leaf("transformer_blocks", idx, leaf)
            } else {
                LoraRowTransform::Direct(s.to_owned())
            }
        }
    }
}

/// Parse one raw H3 adapter tensor key (LoRA, DoRA, LoKr, LoHa) via [`parse_lora_key_with_prefixes`].
///
/// Retains LyCORIS roles (`Lokr*`/`Hada*`) so pre-scans never silently skip unsupported runtime
/// adapters before [`parse_checkpoint_peft_lora_with_transforms`] / [`parse_safetensors_peft_lora`]
/// can fail loudly.
pub fn parse_h3_adapter_key(raw_key: &str) -> Option<ParsedLoraKey> {
    parse_lora_key_with_prefixes(raw_key, H3_ADAPTER_STRIP_PREFIXES)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CurveRole {
    Down,
    Up,
    Alpha,
    Table,
}

fn remap_h3_curve_block(raw_module: &str) -> Option<(usize, bool)> {
    let stripped = canonicalize_module_key_with_prefixes(raw_module, H3_ADAPTER_STRIP_PREFIXES);
    let s = stripped
        .strip_prefix("lora_unet_")
        .or_else(|| stripped.strip_prefix("lora_transformer_"))
        .unwrap_or(stripped.as_str());
    let (idx, leaf) = split_indexed(s, "transformer_blocks.", '.')
        .or_else(|| split_indexed(s, "blocks.", '.'))
        .or_else(|| split_indexed(s, "transformer_blocks_", '_'))
        .or_else(|| split_indexed(s, "blocks_", '_'))?;
    match leaf {
        "adaln_curve" => Some((idx, true)),
        "adaln_proj.linear" | "adaln_proj_linear" | "adaln_proj" => Some((idx, false)),
        _ => None,
    }
}

fn is_shared_curve_table_key(eff_key: &str) -> bool {
    eff_key == "adaln_t_table" || eff_key.ends_with(".adaln_t_table")
}

/// Parse a per-module AdaLN curve `.table` key (explicitly ignoring baked `adaln_proj.table`).
fn parse_curve_table_block(eff_key: &str) -> Option<usize> {
    let prefix = eff_key.strip_suffix(".table")?;
    let is_curve_stem = prefix.ends_with(".adaln_curve")
        || prefix.ends_with(".adaln_proj.linear")
        || prefix.ends_with("_adaln_curve")
        || prefix.ends_with("_adaln_proj_linear");
    is_curve_stem
        .then(|| remap_h3_curve_block(prefix).map(|(idx, _)| idx))
        .flatten()
}

fn parse_explicit_curve_factor(eff_key: &str) -> Option<(&str, CurveRole, Option<String>)> {
    for (marker, role) in [(".curve_A.", CurveRole::Down), (".curve_B.", CurveRole::Up)] {
        if let Some((prefix, rest)) = eff_key.rsplit_once(marker) {
            if rest == "weight" {
                return Some((prefix, role, None));
            }
            if let Some(slot) = rest.strip_suffix(".weight")
                && !slot.is_empty()
                && !slot.contains('.')
            {
                return Some((prefix, role, Some(slot.to_owned())));
            }
        }
    }
    [(".curve_A", CurveRole::Down), (".curve_B", CurveRole::Up)]
        .into_iter()
        .find_map(|(sfx, role)| eff_key.strip_suffix(sfx).map(|p| (p, role, None)))
}

/// Returns `true` when `raw_key` is a MiniMax-H3 AdaLN curve tensor (shared `adaln_t_table`,
/// per-module curve `.table`, or `.curve_A`/`.curve_B`), excluding baked `adaln_proj.table` tables.
pub fn is_h3_curve_tensor_key(raw_key: &str) -> bool {
    let k = raw_key.trim();
    is_shared_curve_table_key(k)
        || parse_curve_table_block(k).is_some()
        || parse_explicit_curve_factor(k).is_some()
}

/// Select the checkpoint component carrying MiniMax-H3 adapter tensors (PEFT, Diffusers,
/// ComfyUI, Kohya, Plate, ORB360, LoKr, or AdaLN curve).
pub fn select_h3_adapter_component(checkpoint: &tensorfs::store::Checkpoint) -> Option<&str> {
    const PREFERRED: &[&str] = &[
        "lora",
        "plate",
        "orb360",
        "adapter",
        "transformer_ref",
        "transformer",
        "model",
    ];
    let has_adapter = |c: &tensorfs::format::Component| {
        c.tensors
            .iter()
            .any(|t| parse_h3_adapter_key(&t.key).is_some() || is_h3_curve_tensor_key(&t.key))
    };
    PREFERRED
        .iter()
        .find_map(|name| checkpoint.component(name).ok().filter(|c| has_adapter(c)))
        .or_else(|| checkpoint.components().iter().find(|c| has_adapter(c)))
        .map(|c| c.name.as_str())
}

fn strip_h3_key_prefix<'a>(key: &'a str, prefix: Option<&str>) -> Option<&'a str> {
    match prefix {
        Some(p) if !p.is_empty() => key.strip_prefix(p),
        _ => Some(key),
    }
}

fn is_h3_curve_target(
    raw_mod: &str,
    has_shared_table: bool,
    per_block_tables: &BTreeSet<usize>,
) -> Option<usize> {
    let (idx, always) = remap_h3_curve_block(raw_mod)?;
    (always || has_shared_table || per_block_tables.contains(&idx)).then_some(idx)
}

fn scan_h3_curve_presence<'a>(
    keys: impl IntoIterator<Item = &'a str>,
    component_prefix: Option<&str>,
) -> (bool, BTreeSet<usize>, bool) {
    let (mut has_shared, mut per_block, mut any_curve) = (false, BTreeSet::new(), false);
    for raw_key in keys {
        let Some(eff) = strip_h3_key_prefix(raw_key.trim(), component_prefix) else {
            continue;
        };
        if is_shared_curve_table_key(eff) {
            has_shared = true;
            any_curve = true;
        } else if let Some(idx) = parse_curve_table_block(eff) {
            per_block.insert(idx);
            any_curve = true;
        } else if parse_explicit_curve_factor(eff).is_some()
            || parse_lora_key_with_prefixes(eff, H3_ADAPTER_STRIP_PREFIXES)
                .is_some_and(|p| remap_h3_curve_block(&p.target_module).is_some_and(|(_, a)| a))
        {
            any_curve = true;
        }
    }
    (has_shared, per_block, any_curve)
}

// ============================================================================
// AdaLN Curve Delta (`Open-H3-Regenerate-2K` / `h3.lora.json` `adaln_curve`)
// ============================================================================

/// Per-block AdaLN curve branch (`transformer_blocks.{block_index}.adaln_curve`):
/// `delta(t) = strength * scale * (lora_b @ (lora_a @ lerp(table, t)))` of shape `[3 * 6 * hidden_size]`.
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
        let valid = points >= 2
            && curve_dim > 0
            && rank > 0
            && hidden_size > 0
            && scale.is_finite()
            && points.checked_mul(curve_dim) == Some(table.len())
            && rank.checked_mul(curve_dim) == Some(lora_a.len())
            && 18usize
                .checked_mul(hidden_size)
                .and_then(|w| w.checked_mul(rank))
                == Some(lora_b.len());
        if !valid {
            return Err(MinimaxH3Error::Config(format!(
                "invalid AdaLN curve block={block_index} hidden={hidden_size} rank={rank} points={points} curve_dim={curve_dim}"
            )));
        }
        Ok(Self { block_index, hidden_size, rank, curve_dim, points, table, lora_a, lora_b, scale })
    }

    pub fn eval_modality_delta(&self, timestep: f32, token_tag: u8, strength: f32) -> Result<Vec<f32>> {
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
        let pos = timestep.clamp(0.0, 1.0) * ((self.points - 1) as f32);
        let low = (pos.floor() as usize).min(self.points - 2);
        let frac = pos - (low as f32);
        let r0 = &self.table[low * self.curve_dim..(low + 1) * self.curve_dim];
        let r1 = &self.table[(low + 1) * self.curve_dim..(low + 2) * self.curve_dim];
        let coords: Vec<f32> = r0.iter().zip(r1).map(|(&a, &b)| a + frac * (b - a)).collect();
        let mid: Vec<f32> = self
            .lora_a
            .chunks_exact(self.curve_dim)
            .map(|row| row.iter().zip(&coords).map(|(&a, &c)| a * c).sum())
            .collect();
        let eff = self.scale * strength;
        let stride = 6 * self.hidden_size;
        let start = usize::from(token_tag) * stride;
        Ok(self.lora_b[start * self.rank..(start + stride) * self.rank]
            .chunks_exact(self.rank)
            .map(|row| row.iter().zip(&mid).map(|(&b, &m)| b * m).sum::<f32>() * eff)
            .collect())
    }
}

/// Composed per-block AdaLN curve deltas extracted from an [`H3AdapterStack`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H3AdalnCurveStack {
    entries: Vec<(String, f32, BTreeMap<usize, H3AdalnCurveDelta>)>,
}

impl H3AdalnCurveStack {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn block_indices(&self) -> BTreeSet<usize> {
        self.entries.iter().flat_map(|(_, _, c)| c.keys().copied()).collect()
    }

    /// Count distinct AdaLN curve blocks contributed by `adapter_name` and return its strength.
    pub fn targets_for(&self, adapter_name: &str) -> (usize, Option<f32>) {
        let mut blocks = BTreeSet::new();
        let mut strength = None;
        for (name, s, curves) in &self.entries {
            if name == adapter_name {
                strength = Some(*s);
                blocks.extend(curves.keys().copied());
            }
        }
        (blocks.len(), strength)
    }

    pub fn validate_against_model(&self, num_layers: usize, hidden_size: usize) -> Result<()> {
        for (_, _, curves) in &self.entries {
            for (&block_index, curve) in curves {
                if block_index >= num_layers {
                    return Err(MinimaxH3Error::Config(format!(
                        "AdaLN curve targets block {block_index}, out of bounds for {num_layers}-layer MiniMax-H3"
                    )));
                }
                if curve.hidden_size != hidden_size {
                    return Err(MinimaxH3Error::Config(format!(
                        "AdaLN curve block {block_index} hidden_size {} != model hidden_size {hidden_size}",
                        curve.hidden_size
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn eval_delta(&self, block_index: usize, timestep: f32, token_tag: u8) -> Result<Option<Vec<f32>>> {
        let mut acc: Option<Vec<f32>> = None;
        for (_, strength, curves) in &self.entries {
            if *strength == 0.0 {
                continue;
            }
            if let Some(curve) = curves.get(&block_index) {
                let d = curve.eval_modality_delta(timestep, token_tag, *strength)?;
                match &mut acc {
                    Some(sum) if sum.len() != d.len() => {
                        return Err(MinimaxH3Error::Config(format!(
                            "conflicting AdaLN curve hidden widths for block {block_index}: {} vs {}",
                            sum.len(),
                            d.len()
                        )));
                    }
                    Some(sum) => sum.iter_mut().zip(&d).for_each(|(s, v)| *s += *v),
                    None => acc = Some(d),
                }
            }
        }
        Ok(acc)
    }
}

/// Complete runtime decomposition of an [`H3AdapterStack`], preserving low-rank [`LoraSet`] and
/// active per-block AdaLN curve deltas without silent drops.
#[derive(Debug, Clone, Default)]
pub struct H3ResolvedAdapterStack {
    pub lora_set: LoraSet,
    pub adaln_curves: H3AdalnCurveStack,
}

impl H3ResolvedAdapterStack {
    pub fn has_adaln_curves(&self) -> bool {
        !self.adaln_curves.is_empty()
    }

    pub fn is_empty(&self) -> bool {
        self.lora_set.is_empty() && self.adaln_curves.is_empty()
    }
}

// ============================================================================
// H3 Adapter Stack & Thin Loaders over `strassen_model::adapters`
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3AdapterKind {
    Pdd8Turbo,
    Plate(PlateMode),
    Orb360,
    Upscale2k,
    User,
}

#[derive(Debug, Clone)]
pub struct H3LoadedAdapter {
    pub name: String,
    pub kind: H3AdapterKind,
    pub strength: f32,
    pub adapter: LoraAdapter,
    pub adaln_curves: BTreeMap<usize, H3AdalnCurveDelta>,
}

/// Ordered stack of MiniMax-H3 adapters composing deterministically onto [`H3ResolvedAdapterStack`]
/// / [`LoraSet`].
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

    /// Returns `true` if any active (non-zero strength) entry carries per-block AdaLN curves.
    pub fn has_adaln_curves(&self) -> bool {
        self.entries
            .iter()
            .any(|e| e.strength != 0.0 && !e.adaln_curves.is_empty())
    }

    /// Consumes the stack into its complete [`H3ResolvedAdapterStack`], retaining linear
    /// [`LoraSet`] and active `adaln_curves` without silent drops (`cr-712`).
    pub fn into_parts(self) -> H3ResolvedAdapterStack {
        let mut lora_set = LoraSet::empty();
        let mut curve_entries = Vec::new();
        for entry in self.entries {
            if entry.strength != 0.0 && !entry.adaln_curves.is_empty() {
                curve_entries.push((entry.name.clone(), entry.strength, entry.adaln_curves));
            }
            if !entry.adapter.is_empty() {
                lora_set.push(entry.adapter);
            }
        }
        H3ResolvedAdapterStack {
            lora_set,
            adaln_curves: H3AdalnCurveStack {
                entries: curve_entries,
            },
        }
    }

    /// Consumes a purely linear LoRA/DoRA stack into [`LoraSet`].
    ///
    /// Refuses to silently drop active `adaln_curves`; callers that support or explicitly
    /// inspect curve overlays must use [`Self::into_parts`] (`cr-712`).
    pub fn into_lora_set(self) -> Result<LoraSet> {
        let parts = self.into_parts();
        if parts.has_adaln_curves() {
            return Err(MinimaxH3Error::Config(format!(
                "H3AdapterStack::into_lora_set() refuses to drop active {} AdaLN curve block(s); use into_parts()",
                parts.adaln_curves.block_indices().len()
            )));
        }
        Ok(parts.lora_set)
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_h3_adaln_curves<K>(
    name: &str,
    component_prefix: Option<&str>,
    comp_alpha: Option<f32>,
    module_alphas: &BTreeMap<String, f32>,
    items: &[(K, &str)],
    has_shared_table: bool,
    per_block_tables: &BTreeSet<usize>,
    read_f32: &dyn Fn(&K) -> Result<(Vec<usize>, Vec<f32>)>,
) -> Result<BTreeMap<usize, H3AdalnCurveDelta>> {
    #[derive(Default)]
    struct PartialCurve {
        adapter_slot: Option<Option<String>>,
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
        table: Option<(Vec<usize>, Vec<f32>)>,
    }

    let mut partials: BTreeMap<usize, PartialCurve> = BTreeMap::new();
    let mut seen_roles: BTreeMap<(usize, u8), ()> = BTreeMap::new();
    let mut shared_table: Option<(Vec<usize>, Vec<f32>)> = None;

    for (handle, raw_key) in items {
        let Some(eff) = strip_h3_key_prefix(raw_key.trim(), component_prefix) else {
            continue;
        };
        if is_shared_curve_table_key(eff) {
            let (shape, vals) = read_f32(handle)?;
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} key {raw_key:?}: contains non-finite value"
                )));
            }
            shared_table = Some((shape, vals));
            continue;
        }
        let (block_idx, role, slot) = if let Some(block_idx) = parse_curve_table_block(eff) {
            (block_idx, CurveRole::Table, None)
        } else if let Some((prefix, role, slot)) = parse_explicit_curve_factor(eff) {
            let (block_idx, _) = remap_h3_curve_block(prefix).ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} curve key {raw_key:?} does not target an AdaLN block"
                ))
            })?;
            (block_idx, role, slot)
        } else if let Some(parsed) = parse_lora_key_with_prefixes(eff, H3_ADAPTER_STRIP_PREFIXES) {
            let Some(block_idx) =
                is_h3_curve_target(&parsed.target_module, has_shared_table, per_block_tables)
            else {
                continue;
            };
            match parsed.role {
                LoraTensorRole::Down => (block_idx, CurveRole::Down, parsed.adapter_slot),
                LoraTensorRole::Up => (block_idx, CurveRole::Up, parsed.adapter_slot),
                LoraTensorRole::Alpha => (block_idx, CurveRole::Alpha, None),
                LoraTensorRole::DoraMagnitude => {
                    return Err(MinimaxH3Error::Strassen(strassen::Error::Unsupported(
                        format!(
                            "H3 adapter {name:?} curve {raw_key:?}: DoRA magnitude is unsupported on AdaLN curves"
                        ),
                    )));
                }
                _ => continue,
            }
        } else {
            continue;
        };

        let role_tag = match role {
            CurveRole::Down => 0u8,
            CurveRole::Up => 1,
            CurveRole::Alpha => 2,
            CurveRole::Table => 3,
        };
        if seen_roles.insert((block_idx, role_tag), ()).is_some() {
            return Err(MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} AdaLN curve block {block_idx} has duplicate {role:?} tensor {raw_key:?}"
            )));
        }
        let entry = partials.entry(block_idx).or_default();
        // Module-level `Alpha` and `Table` metadata tensors are unslotted and exempt from PEFT
        // `adapter_slot` conflict checks (`cr-712`).
        if matches!(role, CurveRole::Down | CurveRole::Up) {
            match &entry.adapter_slot {
                None => entry.adapter_slot = Some(slot),
                Some(prev) if prev != &slot => {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} AdaLN curve block {block_idx} has conflicting PEFT adapter slots {prev:?} vs {slot:?} (tensor {raw_key:?})"
                    )));
                }
                Some(_) => {}
            }
        }
        let (shape, vals) = read_f32(handle)?;
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} key {raw_key:?}: contains non-finite value"
            )));
        }
        match role {
            CurveRole::Down => entry.down = Some((shape, vals)),
            CurveRole::Up => entry.up = Some((shape, vals)),
            CurveRole::Alpha => {
                if vals.len() != 1 {
                    return Err(MinimaxH3Error::Config(format!(
                        "H3 adapter {name:?} key {raw_key:?}: expected scalar alpha, got {} elems",
                        vals.len()
                    )));
                }
                entry.alpha = Some(vals[0]);
            }
            CurveRole::Table => entry.table = Some((shape, vals)),
        }
    }

    let mut out = BTreeMap::new();
    for (block_idx, p) in partials {
        let (a_shape, a_vals) = p.down.ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} AdaLN curve block {block_idx} missing lora_A / curve_A"
            ))
        })?;
        let (b_shape, b_vals) = p.up.ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} AdaLN curve block {block_idx} missing lora_B / curve_B"
            ))
        })?;
        let (t_shape, t_vals) = p
            .table
            .or_else(|| shared_table.clone())
            .ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "H3 adapter {name:?} AdaLN curve block {block_idx} missing .table (or shared adaln_t_table)"
                ))
            })?;
        if a_shape.len() != 2
            || b_shape.len() != 2
            || t_shape.len() != 2
            || a_shape[0] == 0
            || a_shape[1] == 0
            || a_shape[0] != b_shape[1]
            || t_shape[1] != a_shape[1]
            || b_shape[0] == 0
            || !b_shape[0].is_multiple_of(18)
        {
            return Err(MinimaxH3Error::Config(format!(
                "H3 adapter {name:?} AdaLN curve block {block_idx} shape mismatch: A={a_shape:?} B={b_shape:?} table={t_shape:?}"
            )));
        }
        let (rank, curve_dim, hidden_size) = (a_shape[0], a_shape[1], b_shape[0] / 18);
        let cfg_alpha = module_alphas
            .get(&format!("transformer_blocks.{block_idx}.adaln_curve"))
            .copied()
            .or(comp_alpha);
        let scale = p.alpha.or(cfg_alpha).map_or(1.0, |a| a / (rank as f32));
        out.insert(
            block_idx,
            H3AdalnCurveDelta::new(
                block_idx,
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
    }
    Ok(out)
}

fn h3_parse_opts<'a>(
    component: Option<&'a str>,
    key_prefix: Option<&'a str>,
    label: &'a str,
) -> PeftParseOptions<'a> {
    PeftParseOptions {
        component,
        key_prefix,
        strip_prefixes: H3_ADAPTER_STRIP_PREFIXES,
        label,
        ..Default::default()
    }
}

/// Load a MiniMax-H3 adapter (PEFT, Diffusers, Kohya, ComfyUI, Plate, `orb360`, DoRA, or AdaLN
/// curve) from `.safetensors` bytes via [`parse_safetensors_peft_lora`].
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
    let archive = SafetensorsArchive::from_bytes(bytes)
        .map_err(|e| MinimaxH3Error::Config(format!("invalid safetensors {name:?}: {e}")))?;
    let (has_shared, per_block, has_any_curve) =
        scan_h3_curve_presence(archive.names(), component_prefix);
    let opts = h3_parse_opts(None, component_prefix, "H3 adapter");
    let adapter = parse_safetensors_peft_lora(&name, bytes, strength, &opts, |raw_mod| {
        if is_h3_curve_target(raw_mod, has_shared, &per_block).is_some() {
            LoraRowTransform::Skip
        } else {
            remap_h3_module_path(raw_mod)
        }
    })?
    .unwrap_or_else(|| {
        LoraAdapter::from_layers(name.clone(), LoraFormat::StandardLora, strength, Vec::new())
    });
    let adaln_curves = if has_any_curve {
        let items: Vec<(&str, &str)> = archive.names().map(|k| (k, k)).collect();
        let empty_alphas = BTreeMap::new();
        extract_h3_adaln_curves(
            &name,
            component_prefix,
            None,
            &empty_alphas,
            &items,
            has_shared,
            &per_block,
            &|&key| Ok(archive.read_f32(key).map(|(s, v)| (s.to_vec(), v))?),
        )?
    } else {
        BTreeMap::new()
    };
    Ok(H3LoadedAdapter {
        name,
        kind,
        strength,
        adapter,
        adaln_curves,
    })
}

fn load_h3_adapter_from_checkpoint_inner(
    name: String,
    kind: H3AdapterKind,
    checkpoint: &tensorfs::store::Checkpoint,
    comp_name: Option<&str>,
    strength: f32,
    component_prefix: Option<&str>,
    label: &str,
) -> Result<H3LoadedAdapter> {
    let components: Vec<&tensorfs::format::Component> = match comp_name {
        Some(c) => vec![
            checkpoint
                .component(c)
                .map_err(|e| MinimaxH3Error::Config(format!("missing `{c}` component: {e}")))?,
        ],
        None => checkpoint.components().iter().collect(),
    };
    let items: Vec<((&str, &tensorfs::format::Tensor), &str)> = components
        .iter()
        .flat_map(|c| c.tensors.iter().map(move |t| ((c.name.as_str(), t), t.key.as_str())))
        .collect();
    let (has_shared, per_block, has_any_curve) =
        scan_h3_curve_presence(items.iter().map(|(_, k)| *k), component_prefix);
    let opts = h3_parse_opts(comp_name, component_prefix, label);
    let adapter = parse_checkpoint_peft_lora_with_transforms(
        &name,
        checkpoint,
        strength,
        &opts,
        |raw_mod| {
            if is_h3_curve_target(raw_mod, has_shared, &per_block).is_some() {
                LoraRowTransform::Skip
            } else {
                remap_h3_module_path(raw_mod)
            }
        },
    )?
    .unwrap_or_else(|| {
        LoraAdapter::from_layers(name.clone(), LoraFormat::StandardLora, strength, Vec::new())
    });
    let adaln_curves = if has_any_curve {
        let (comp_alpha, module_alphas) = read_checkpoint_component_alphas(
            checkpoint,
            comp_name,
            H3_ADAPTER_STRIP_PREFIXES,
            |_comp, raw_mod| {
                remap_h3_curve_block(raw_mod)
                    .map(|(idx, _)| format!("transformer_blocks.{idx}.adaln_curve"))
                    .unwrap_or_default()
            },
        )?;
        extract_h3_adaln_curves(
            &name,
            component_prefix,
            comp_alpha,
            &module_alphas,
            &items,
            has_shared,
            &per_block,
            &|&(cname, t)| {
                let raw = checkpoint
                    .read(cname, &t.key)
                    .map_err(|e| MinimaxH3Error::Config(format!("read {cname}.{}: {e}", t.key)))?;
                Ok(decode_checkpoint_tensor_f32(&t.key, &t.dtype, &t.shape, &raw)?)
            },
        )?
    } else {
        BTreeMap::new()
    };
    Ok(H3LoadedAdapter {
        name,
        kind,
        strength,
        adapter,
        adaln_curves,
    })
}

/// Stream-decode an H3 adapter directly from a TensorFS `Checkpoint` component via
/// [`parse_checkpoint_peft_lora_with_transforms`] without materializing a safetensors buffer.
pub fn load_h3_adapter_from_checkpoint(
    name: impl Into<String>,
    kind: H3AdapterKind,
    checkpoint: &tensorfs::store::Checkpoint,
    comp_name: &str,
    strength: f32,
    component_prefix: Option<&str>,
) -> Result<H3LoadedAdapter> {
    load_h3_adapter_from_checkpoint_inner(
        name.into(),
        kind,
        checkpoint,
        Some(comp_name),
        strength,
        component_prefix,
        "H3 adapter",
    )
}

/// Stream-decode an H3 adapter across all components of a TensorFS `Checkpoint` (used by
/// `BoundH3Plate::push`).
pub(crate) fn load_h3_adapter_from_checkpoint_all(
    name: impl Into<String>,
    kind: H3AdapterKind,
    checkpoint: &tensorfs::store::Checkpoint,
    strength: f32,
    label: &str,
) -> Result<H3LoadedAdapter> {
    load_h3_adapter_from_checkpoint_inner(name.into(), kind, checkpoint, None, strength, None, label)
}

#[cfg(test)]
mod tests {
    use strassen_model::encode_f32_safetensors;

    use super::*;

    #[test]
    fn safetensors_loader_remaps_qkv_swiglu_kohya_and_audio_keys() {
        let down_qkv = [1.0f32, 2.0, 3.0, 4.0]; // [rank=2, in=2]
        let up_qkv = [
            1.0f32, 0.0, 2.0, 0.0, // Q rows
            3.0, 0.0, 4.0, 0.0, // K rows
            5.0, 0.0, 6.0, 0.0, // V rows
        ]; // [out=6, rank=2]
        let down_fc1 = [1.0f32, 1.0]; // [rank=1, in=2]
        let up_fc1 = [10.0f32, 20.0, 30.0, 40.0]; // [out=4, rank=1] -> swapped [30, 40, 10, 20]
        let bytes = encode_f32_safetensors(
            &BTreeMap::new(),
            &[
                ("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", &[2, 2][..], &down_qkv[..]),
                ("diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight", &[6, 2][..], &up_qkv[..]),
                ("diffusion_model.blocks.0.mlp.fc1.lora_A.weight", &[1, 2][..], &down_fc1[..]),
                ("diffusion_model.blocks.0.mlp.fc1.lora_B.weight", &[4, 1][..], &up_fc1[..]),
                ("lora_unet_blocks_1_mlp_fc2.lora_down.weight", &[1, 2][..], &down_fc1[..]),
                ("lora_unet_blocks_1_mlp_fc2.lora_up.weight", &[2, 1][..], &[7.0f32, 8.0][..]),
                ("lora_unet_audio_patch_proj.lora_down.weight", &[1, 2][..], &down_fc1[..]),
                ("lora_unet_audio_patch_proj.lora_up.weight", &[2, 1][..], &[9.0f32, 10.0][..]),
                ("diffusion_model.video_patch_proj.lora_A.weight", &[1, 2][..], &down_fc1[..]),
                ("diffusion_model.video_patch_proj.lora_B.weight", &[2, 1][..], &[11.0f32, 12.0][..]),
                ("lora_unet_final_layer_video_out.lora_down.weight", &[1, 2][..], &down_fc1[..]),
                ("lora_unet_final_layer_video_out.lora_up.weight", &[2, 1][..], &[13.0f32, 14.0][..]),
            ],
            1 << 20,
        )
        .unwrap();

        let loaded = load_h3_adapter_safetensors("test", H3AdapterKind::User, &bytes, 1.0).unwrap();
        assert_eq!(loaded.adapter.get("transformer_blocks.0.attn.to_q").unwrap().up, vec![1.0, 0.0, 2.0, 0.0]);
        assert_eq!(loaded.adapter.get("transformer_blocks.0.attn.to_k").unwrap().up, vec![3.0, 0.0, 4.0, 0.0]);
        assert_eq!(loaded.adapter.get("transformer_blocks.0.attn.to_v").unwrap().up, vec![5.0, 0.0, 6.0, 0.0]);
        assert_eq!(
            loaded.adapter.get("transformer_blocks.0.ff.net.0.proj").unwrap().up,
            vec![30.0, 40.0, 10.0, 20.0]
        );
        assert_eq!(loaded.adapter.get("transformer_blocks.1.ff.net.2").unwrap().up, vec![7.0, 8.0]);
        assert_eq!(loaded.adapter.get("audio_proj_in").unwrap().up, vec![9.0, 10.0]);
        assert_eq!(loaded.adapter.get("proj_in").unwrap().up, vec![11.0, 12.0]);
        assert_eq!(loaded.adapter.get("proj_out").unwrap().up, vec![13.0, 14.0]);
        assert_eq!(
            remap_h3_module_path("token_refiner.blocks.0.attn.out_proj"),
            LoraRowTransform::Direct("token_refiner.refiner_blocks.0.attn.to_out.0".into())
        );
        assert_eq!(
            remap_h3_module_path("final_layer.audio_out"),
            LoraRowTransform::Direct("audio_proj_out".into())
        );
    }

    #[test]
    fn adaln_proj_linear_maps_to_curve_with_shared_or_underscored_table_and_lokr_fails_loudly() {
        let table = [1.0f32, 0.0, 0.0, 1.0]; // [points=2, curve_dim=2]
        let curve_a = [1.0f32, 2.0]; // [rank=1, curve_dim=2]
        let curve_b: Vec<f32> = (1..=36).map(|i| i as f32 * 0.5).collect(); // [18*hidden(2)=36, rank=1]
        let bytes = encode_f32_safetensors(
            &BTreeMap::new(),
            &[
                ("adaln_t_table", &[2, 2][..], &table[..]),
                (
                    "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight",
                    &[1, 2][..],
                    &curve_a[..],
                ),
                (
                    "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight",
                    &[36, 1][..],
                    &curve_b[..],
                ),
                // Kohya underscored `adaln_proj_linear` + per-module `.table`
                ("lora_unet_blocks_1_adaln_proj_linear.table", &[2, 2][..], &table[..]),
                (
                    "lora_unet_blocks_1_adaln_proj_linear.lora_down.weight",
                    &[1, 2][..],
                    &curve_a[..],
                ),
                (
                    "lora_unet_blocks_1_adaln_proj_linear.lora_up.weight",
                    &[36, 1][..],
                    &curve_b[..],
                ),
                // Slotted PEFT curve adapter + unslotted per-module `.table` (must not conflict on `adapter_slot`)
                ("diffusion_model.blocks.3.adaln_proj.linear.table", &[2, 2][..], &table[..]),
                (
                    "diffusion_model.blocks.3.adaln_proj.linear.lora_A.default.weight",
                    &[1, 2][..],
                    &curve_a[..],
                ),
                (
                    "diffusion_model.blocks.3.adaln_proj.linear.lora_B.default.weight",
                    &[36, 1][..],
                    &curve_b[..],
                ),
                // Canonical `h3.lora.json` `.adaln_curve` + explicit `.curve_A`/`.curve_B`
                ("transformer_blocks.4.adaln_curve.table", &[2, 2][..], &table[..]),
                ("transformer_blocks.4.adaln_curve.curve_A.weight", &[1, 2][..], &curve_a[..]),
                ("transformer_blocks.4.adaln_curve.curve_B.weight", &[36, 1][..], &curve_b[..]),
            ],
            1 << 20,
        )
        .unwrap();

        // Baked pruned AdaLN table keys must NOT match as adapter or curve keys!
        assert!(parse_h3_adapter_key("transformer_blocks.0.adaln_proj.table").is_none());
        assert!(!is_h3_curve_tensor_key("transformer_blocks.0.adaln_proj.table"));
        assert!(is_h3_curve_tensor_key("lora_unet_blocks_1_adaln_proj_linear.table"));

        let loaded = load_h3_adapter_safetensors("curves", H3AdapterKind::User, &bytes, 0.5).unwrap();
        assert!(
            loaded.adapter.is_empty(),
            "curve targets must not be routed as dead linear LoRA layers"
        );
        assert_eq!(
            loaded.adaln_curves.keys().copied().collect::<BTreeSet<_>>(),
            BTreeSet::from([0, 1, 3, 4])
        );

        // `into_lora_set()` must refuse to silently drop active AdaLN curves.
        let mut stack_drop = H3AdapterStack::new();
        stack_drop.push(loaded.clone());
        assert!(stack_drop.has_adaln_curves());
        let err = stack_drop.into_lora_set().unwrap_err();
        assert!(err.to_string().contains("refuses to drop"), "got {err}");

        // `into_parts()` retains AdaLN curve deltas without polluting `LoraSet` with an empty shell.
        let mut stack_keep = H3AdapterStack::new();
        stack_keep.push(loaded.clone());
        let parts = stack_keep.into_parts();
        assert!(parts.lora_set.is_empty());
        assert!(parts.has_adaln_curves());
        assert_eq!(parts.adaln_curves.block_indices(), BTreeSet::from([0, 1, 3, 4]));
        assert_eq!(parts.adaln_curves.targets_for("curves"), (4, Some(0.5)));
        let d0 = parts.adaln_curves.eval_delta(0, 0.0, 0).unwrap().unwrap();
        assert_eq!(d0.len(), 12);
        assert!((d0[0] - 0.25).abs() < 1e-6);
        assert!((d0[11] - 3.0).abs() < 1e-6);

        // Zero-strength entries are inactive and do not trip `into_lora_set()`.
        let mut zero_loaded = loaded;
        zero_loaded.strength = 0.0;
        zero_loaded.adapter.strength = 0.0;
        let mut stack_zero = H3AdapterStack::new();
        stack_zero.push(zero_loaded);
        assert!(!stack_zero.has_adaln_curves());
        assert!(stack_zero.into_lora_set().is_ok());

        // LoKr adapters must fail loudly with `Error::Unsupported` (never silently dropped).
        let lokr_bytes = encode_f32_safetensors(
            &BTreeMap::new(),
            &[
                (
                    "diffusion_model.blocks.2.mlp.fc2.lokr_w1.weight",
                    &[2, 2][..],
                    &[1.0f32, 0.0, 0.0, 1.0][..],
                ),
                (
                    "diffusion_model.blocks.2.mlp.fc2.lokr_w2.weight",
                    &[2, 2][..],
                    &[2.0f32, 0.0, 0.0, 2.0][..],
                ),
            ],
            1 << 20,
        )
        .unwrap();
        assert!(parse_h3_adapter_key("diffusion_model.blocks.2.mlp.fc2.lokr_w1.weight").is_some());
        let lokr_err =
            load_h3_adapter_safetensors("lokr_bad", H3AdapterKind::User, &lokr_bytes, 1.0)
                .unwrap_err();
        assert!(
            matches!(lokr_err, MinimaxH3Error::Strassen(strassen::Error::Unsupported(_)))
                && lokr_err.to_string().contains("LoKr"),
            "expected Unsupported LoKr error, got {lokr_err:?}"
        );
    }

    #[test]
    fn plate_modes_and_exact_case_triggers() {
        assert_eq!(plate_mode_registry().len(), PlateMode::ALL.len());
        assert_eq!(PlateMode::parse("body-swap").unwrap(), PlateMode::CharacterSwap);
        assert_eq!(Orb360Spec::default().trigger, H3_ORB360_TRIGGER);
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
