//! Slim MiniMax-H3 PDD-8 Turbo overlay constants and H3-specific schedule/overlay wrappers.
//!
//! Generic IEEE-754 hex timestep parsing ([`format_f32_hex`], [`parse_f32_hex`]),
//! [`AdalnTableLayout`], [`AdalnPrunedHostTables`], [`PddOutputHeadBank`], and [`PddOutputHeads`]
//! live in [`strassen_model::pdd`].

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::adapter::{LoraAdapter, LoraSet};

pub use strassen_model::pdd::{
    AdalnPrunedHostTables, AdalnTableLayout, PDD_AUDIO_HEAD_PREFIX as H3_PDD_AUDIO_HEAD_PREFIX,
    PDD_VIDEO_HEAD_PREFIX as H3_PDD_VIDEO_HEAD_PREFIX, PddOutputHeadBank, PddOutputHeads,
    format_f32_hex, parse_f32_hex,
};

use crate::plates::{
    H3AdapterKind, H3AdapterStack, ParsedSafetensors, load_h3_adapter_safetensors_prefixed,
};
use crate::{
    H3_AUDIO_FLOW_SHIFT, H3_KEYFRAME_NOISE_AUG, H3_PDD_BLOCK_SIZE, H3_PDD_NUM_STEPS,
    H3_VIDEO_FLOW_SHIFT, H3DualSchedule, MinimaxH3Config, MinimaxH3Error, MinimaxH3Variant,
    Result, pdd_head_plan,
};

pub const H3_PDD8_DEFAULT_REF: &str = "alibaba-pai/minimax-h3-turbo-lora@1.0.1";
pub const H3_PDD8_LORA_RANK: usize = 64;
pub const H3_PDD8_LORA_ALPHA: f32 = 64.0;
pub const H3_PDD8_LORA_ROW_CHUNK: usize = 4096;
pub const H3_PDD8_HEAD_ROW_CHUNK: usize = 1024;
pub const H3_OVERLAY_LORA_FAMILIES: [&str; 6] = [
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2",
];
pub const H3_OVERLAY_TABLED_FAMILY: &str = "adaln_proj.linear";
pub const H3_PDD8_CANONICAL_SITE_COUNT: usize = 312;

impl From<strassen_model::ModelError> for MinimaxH3Error {
    fn from(err: strassen_model::ModelError) -> Self {
        match err {
            strassen_model::ModelError::Cancelled => Self::Strassen(strassen::Error::Cancelled),
            strassen_model::ModelError::Strassen(s) => Self::Strassen(s),
            strassen_model::ModelError::InvalidInput(msg) => Self::Config(msg),
            other => Self::Runtime(other.to_string()),
        }
    }
}

/// Exact PDD-8 Turbo schedule (`32`-interval grid grouped by `block_size = 4` -> `8` evaluations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pdd8Schedule {
    pub num_intervals: usize,
    pub block_size: usize,
    pub dual: H3DualSchedule,
}

impl Pdd8Schedule {
    pub fn canonical() -> Result<Self> {
        Ok(Self {
            num_intervals: H3_PDD_NUM_STEPS,
            block_size: H3_PDD_BLOCK_SIZE,
            dual: H3DualSchedule::pdd8_turbo()?,
        })
    }

    #[inline]
    pub fn evaluations(&self) -> usize { self.dual.num_evaluations() }
    #[inline]
    pub fn video_timesteps(&self) -> &[f32] { &self.dual.video.timesteps }
    #[inline]
    pub fn audio_timesteps(&self) -> &[f32] { &self.dual.audio.timesteps }

    pub fn video_head_plan(&self) -> Result<Vec<Vec<f64>>> {
        pdd_head_plan(f64::from(H3_VIDEO_FLOW_SHIFT), self.num_intervals, self.block_size)
    }

    pub fn audio_head_plan(&self) -> Result<Vec<Vec<f64>>> {
        pdd_head_plan(f64::from(H3_AUDIO_FLOW_SHIFT), self.num_intervals, self.block_size)
    }

    pub fn default_table_layout(
        &self,
        include_condition_video: bool,
        include_condition_audio: bool,
    ) -> Result<AdalnTableLayout> {
        Ok(AdalnTableLayout::from_dual_schedule(
            &self.dual.video.timesteps,
            &self.dual.audio.timesteps,
            include_condition_video.then_some(H3_KEYFRAME_NOISE_AUG),
            include_condition_audio.then_some(1.0_f32),
        )?)
    }
}

/// Complete PDD-8 Turbo overlay for one MiniMax-H3 trunk (`transformer` or `transformer_ref`).
#[derive(Debug, Clone)]
pub struct Pdd8TurboOverlay {
    pub trunk: MinimaxH3Variant,
    pub model_ref: String,
    pub schedule: Pdd8Schedule,
    pub lora: LoraAdapter,
    pub heads: PddOutputHeads,
    pub adaln_layout: AdalnTableLayout,
}

impl Pdd8TurboOverlay {
    pub fn new(
        trunk: MinimaxH3Variant,
        model_ref: impl Into<String>,
        schedule: Pdd8Schedule,
        lora: LoraAdapter,
        heads: PddOutputHeads,
        adaln_layout: AdalnTableLayout,
    ) -> Result<Self> {
        if heads.evaluations() != schedule.evaluations() {
            return Err(MinimaxH3Error::Config(format!(
                "PDD-8 heads evaluations ({}) != schedule evaluations ({})",
                heads.evaluations(), schedule.evaluations()
            )));
        }
        for target in lora.target_modules() {
            if target.contains(H3_OVERLAY_TABLED_FAMILY) {
                return Err(MinimaxH3Error::Config(format!(
                    "PDD-8 linear overlay refuses {H3_OVERLAY_TABLED_FAMILY:?} site {target:?}"
                )));
            }
        }
        adaln_layout.require_schedule(schedule.video_timesteps(), schedule.audio_timesteps())?;
        Ok(Self { trunk, model_ref: model_ref.into(), schedule, lora, heads, adaln_layout })
    }

    pub fn from_safetensors_bytes(
        trunk: MinimaxH3Variant,
        bytes: &[u8],
        adaln_layout: AdalnTableLayout,
        strength: f32,
    ) -> Result<Self> {
        let name = format!("{}_turbo", trunk.component_name());
        let parsed = ParsedSafetensors::parse(&name, bytes)?;
        let trunk_prefix = match trunk {
            MinimaxH3Variant::Ref2va => "ref2va_turbo",
            MinimaxH3Variant::Fl2va | MinimaxH3Variant::Custom => "fl2va_turbo",
        };
        let dotted = format!("{trunk_prefix}.");
        let (head_prefix, lora_prefix) = if parsed.entries.keys().any(|k| k.starts_with(&dotted)) {
            (Some(trunk_prefix), Some(dotted.as_str()))
        } else {
            (None, None)
        };
        let loaded = load_h3_adapter_safetensors_prefixed(
            &name, H3AdapterKind::Pdd8Turbo, bytes, strength, lora_prefix,
        )?;
        let heads = PddOutputHeads::from_safetensors_bytes(&name, bytes, head_prefix)?;
        Self::new(trunk, H3_PDD8_DEFAULT_REF, Pdd8Schedule::canonical()?, loaded.adapter, heads, adaln_layout)
    }

    pub fn compose_with_stack(&self, stack: &H3AdapterStack) -> H3AdapterStack {
        let mut out = H3AdapterStack::new();
        out.push_lora_adapter(H3AdapterKind::Pdd8Turbo, self.lora.clone());
        for ad in stack.entries() {
            out.push(ad.clone());
        }
        out
    }

    pub fn to_lora_set(&self) -> LoraSet {
        LoraSet::empty().with_adapter(self.lora.clone())
    }
}

/// Canonical PDD-8 312-site target module list for `config`.
pub fn pdd8_site_paths(config: &MinimaxH3Config) -> Vec<String> {
    let mut sites = Vec::with_capacity((config.num_refiner_layers + config.num_layers) * H3_OVERLAY_LORA_FAMILIES.len());
    for (prefix, count) in [
        ("token_refiner.refiner_blocks", config.num_refiner_layers),
        ("transformer_blocks", config.num_layers),
    ] {
        for idx in 0..count {
            for fam in H3_OVERLAY_LORA_FAMILIES {
                sites.push(format!("{prefix}.{idx}.{fam}"));
            }
        }
    }
    sites
}
