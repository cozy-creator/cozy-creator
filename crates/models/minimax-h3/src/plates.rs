//! Video-Edit Plate LoRAs (all 5 modes), Orbit `orb360`, and MiniMax-H3 `h3.lora.json`
//! key-remapping over shared [`strassen_model::adapters`].

use serde::{Deserialize, Serialize};
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraSet, LoraTensorRole, ParsedLoraKey,
    canonicalize_module_key_with_prefixes, parse_lora_key_with_prefixes,
};
use strassen_model::{
    LoraRowTransform, PeftParseOptions, inject_exact_trigger_token,
    parse_checkpoint_peft_lora_with_transforms, parse_safetensors_peft_lora,
};

use crate::{MinimaxH3Error, MinimaxH3Variant, Result};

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

/// Parse one raw H3 LoRA/DoRA tensor key via [`parse_lora_key_with_prefixes`].
pub fn parse_h3_adapter_key(raw_key: &str) -> Option<ParsedLoraKey> {
    parse_lora_key_with_prefixes(raw_key, H3_ADAPTER_STRIP_PREFIXES).filter(|p| {
        matches!(
            p.role,
            LoraTensorRole::Down
                | LoraTensorRole::Up
                | LoraTensorRole::Alpha
                | LoraTensorRole::DoraMagnitude
        )
    })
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

    /// Consumes the stack: its adapters are too large to copy.
    pub fn into_lora_set(self) -> LoraSet {
        let mut set = LoraSet::empty();
        for entry in self.entries {
            set.push(entry.adapter);
        }
        set
    }
}

fn h3_parse_opts<'a>(component: Option<&'a str>, key_prefix: Option<&'a str>) -> PeftParseOptions<'a> {
    PeftParseOptions {
        component,
        key_prefix,
        strip_prefixes: H3_ADAPTER_STRIP_PREFIXES,
        label: "H3 adapter",
        ..Default::default()
    }
}

/// Load a MiniMax-H3 adapter (PEFT, Diffusers, Kohya, ComfyUI, Plate, `orb360`, or DoRA) from
/// `.safetensors` bytes via [`parse_safetensors_peft_lora`].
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
    let opts = h3_parse_opts(None, component_prefix);
    let adapter =
        parse_safetensors_peft_lora(&name, bytes, strength, &opts, remap_h3_module_path)?
            .unwrap_or_else(|| {
                LoraAdapter::from_layers(name.clone(), LoraFormat::StandardLora, strength, Vec::new())
            });
    Ok(H3LoadedAdapter {
        name,
        kind,
        strength,
        adapter,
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
    let name = name.into();
    let opts = h3_parse_opts(Some(comp_name), component_prefix);
    let adapter = parse_checkpoint_peft_lora_with_transforms(
        &name,
        checkpoint,
        strength,
        &opts,
        remap_h3_module_path,
    )?
    .unwrap_or_else(|| {
        LoraAdapter::from_layers(name.clone(), LoraFormat::StandardLora, strength, Vec::new())
    });
    Ok(H3LoadedAdapter {
        name,
        kind,
        strength,
        adapter,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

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
    fn plate_modes_and_exact_case_triggers() {
        assert_eq!(plate_mode_registry().len(), 5);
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
